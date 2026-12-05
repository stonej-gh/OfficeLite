// Training the tagger and writing its model file. This runs in
// cmd/proofdata, never in the apps.

package tag

import (
	"encoding/binary"
	"io"
	"math"
	"math/rand"
	"sort"
)

// Tagged is one word of a training sentence with its tag's name.
type Tagged struct{ Word, Tag string }

// Training settings. They were set with cmd/proofeval's tagger score on
// the treebank's development part; change them only with it in hand.
const (
	trainPasses = 8 // times through the training sentences

	// A word seen at least knownMinCount times, with one tag at least
	// knownMinShare of the time, is given that tag without a vote.
	knownMinCount = 20
	knownMinShare = 0.97

	// Weights smaller than pruneBelow are left out of the model file,
	// which makes it several times smaller and costs almost nothing.
	pruneBelow = 1.0

	weightScale = 100 // weights are stored as round(w*weightScale)
)

// trainer is a model being trained: weights by feature and tag, with the
// sums an averaged perceptron keeps so that the final weights are the
// average over every update.
type trainer struct {
	weights map[uint64][]float64
	totals  map[uint64][]float64
	stamps  map[uint64][]int
	n       int // updates so far
	tags    int
	done    map[uint64][]weight // the averaged weights kept
}

func (t *trainer) update(key uint64, tag Tag, delta float64) {
	w := t.weights[key]
	if w == nil {
		w = make([]float64, t.tags)
		t.weights[key] = w
		t.totals[key] = make([]float64, t.tags)
		t.stamps[key] = make([]int, t.tags)
	}
	t.totals[key][tag] += float64(t.n-t.stamps[key][tag]) * w[tag]
	t.stamps[key][tag] = t.n
	w[tag] += delta
}

// Train trains a model on tagged sentences, with a lexicon (see
// Model.Lexicon; nil for none) that the model must be given again when it
// is read back. The same sentences, lexicon and seed give the same model.
func Train(sentences [][]Tagged, lexicon func(string) string, seed int64) *Model {
	m := &Model{Tags: []string{""}, byName: map[string]Tag{}, known: map[string]Tag{}, Lexicon: lexicon}
	counts := map[string]map[Tag]int{}
	for _, s := range sentences {
		for _, w := range s {
			t, ok := m.byName[w.Tag]
			if !ok {
				t = Tag(len(m.Tags))
				m.Tags = append(m.Tags, w.Tag)
				m.byName[w.Tag] = t
			}
			n := normalize(w.Word)
			if counts[n] == nil {
				counts[n] = map[Tag]int{}
			}
			counts[n][t]++
		}
	}
	for w, byTag := range counts {
		total, best, bestN := 0, Tag(0), 0
		for t, n := range byTag {
			total += n
			if n > bestN || n == bestN && t < best {
				best, bestN = t, n
			}
		}
		if total >= knownMinCount && float64(bestN)/float64(total) >= knownMinShare {
			m.known[w] = best
		}
	}

	tr := &trainer{weights: map[uint64][]float64{}, totals: map[uint64][]float64{}, stamps: map[uint64][]int{},
		tags: len(m.Tags), done: map[uint64][]weight{}}
	order := make([]int, len(sentences))
	for i := range order {
		order[i] = i
	}
	rng := rand.New(rand.NewSource(seed))
	scores := make([]float64, len(m.Tags))
	var keys []uint64
	for pass := 0; pass < trainPasses; pass++ {
		rng.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
		for _, si := range order {
			s := sentences[si]
			toks := make([]Token, len(s))
			for i, w := range s {
				toks[i].Text = w.Word
			}
			ctx := newContext(toks, lexicon)
			prev, prev2 := Tag(0), Tag(0)
			for i, w := range s {
				truth := m.byName[w.Tag]
				guess, ok := m.known[ctx.norm[i+2]]
				if !ok {
					keys = keys[:0]
					clear(scores)
					features(ctx, i, prev, prev2, func(k uint64) {
						keys = append(keys, k)
						for t, v := range tr.weights[k] {
							scores[t] += v
						}
					})
					guess = 1
					for k := 2; k < len(scores); k++ {
						if scores[k] > scores[guess] {
							guess = Tag(k)
						}
					}
					tr.n++
					if guess != truth {
						for _, k := range keys {
							tr.update(k, truth, 1)
							tr.update(k, guess, -1)
						}
					}
				}
				// The history is the tagger's own guesses, as it will
				// be when tagging.
				prev2, prev = prev, guess
			}
		}
	}

	// Average, prune and sort.
	for k, w := range tr.weights {
		var votes []weight
		for t := range w {
			total := tr.totals[k][t] + float64(tr.n-tr.stamps[k][t])*w[t]
			avg := total / float64(tr.n)
			if math.Abs(avg) >= pruneBelow {
				votes = append(votes, weight{Tag(t), float32(math.Round(avg*weightScale) / weightScale)})
			}
		}
		if len(votes) > 0 {
			m.keys = append(m.keys, k)
			tr.done[k] = votes
		}
	}
	sort.Slice(m.keys, func(i, j int) bool { return m.keys[i] < m.keys[j] })
	for _, k := range m.keys {
		m.first = append(m.first, uint32(len(m.votes)))
		m.votes = append(m.votes, tr.done[k]...)
	}
	m.first = append(m.first, uint32(len(m.votes)))
	return m
}

// WriteTo writes the model file (see modelMagic).
func (m *Model) WriteTo(w io.Writer) (int64, error) {
	var b []byte
	u32 := func(n int) { b = binary.LittleEndian.AppendUint32(b, uint32(n)) }
	b = append(b, modelMagic...)
	u32(len(m.Tags))
	for _, t := range m.Tags {
		b = append(append(b, byte(len(t))), t...)
	}
	words := make([]string, 0, len(m.known))
	for w := range m.known {
		if len(w) < 256 {
			words = append(words, w)
		}
	}
	sort.Strings(words)
	u32(len(words))
	for _, w := range words {
		b = append(append(append(b, byte(len(w))), w...), byte(m.known[w]))
	}
	u32(weightScale)
	u32(len(m.keys))
	for i, k := range m.keys {
		votes := m.votes[m.first[i]:m.first[i+1]]
		b = binary.LittleEndian.AppendUint64(b, k)
		b = append(b, byte(len(votes)))
		for _, v := range votes {
			q := int(math.Round(float64(v.w) * weightScale))
			q = max(min(q, math.MaxInt16), math.MinInt16)
			b = append(b, byte(v.tag))
			b = binary.LittleEndian.AppendUint16(b, uint16(int16(q)))
		}
	}
	n, err := w.Write(b)
	return int64(n), err
}
