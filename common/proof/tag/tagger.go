// The part-of-speech tagger: an averaged perceptron that goes through a
// sentence from left to right and, for each token, adds up the weights
// of the features it sees (the word, its ending and shape, the words
// around it, the two tags just given) for every tag and takes the best.
// It is the tagger Matthew Honnibal described in "A Good Part-of-Speech
// Tagger in about 200 Lines of Python" (2013), written again in Go.
//
// The model is embedded (data/en.tagger.gz, trained by cmd/proofdata on
// Universal Dependencies English-EWT; see data/README.md for its licence,
// which is not OfficeLite's). Tags are the Penn Treebank's, as that
// treebank uses them: NN, NNS, VB, VBZ, JJ and so on.

package tag

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/binary"
	"errors"
	"io"
	"strings"
	"sync"
	"unicode"

	"officelite/common/limits"
	"officelite/common/proof/spell"
)

// Tag is a part of speech: an index into Model.Tags. The zero Tag is no
// tag.
type Tag uint8

// feature kinds: the first byte hashed into a feature's key.
const (
	fBias = iota + 1
	fWord
	fSuffix3
	fSuffix2
	fPrefix1
	fShape
	fPrevTag
	fPrev2Tag
	fPrevTags
	fPrevTagWord
	fPrevWord
	fPrevSuffix
	fPrev2Word
	fNextWord
	fNextSuffix
	fNext2Word
	fSuffix4
	fPrefix3
	fShapeFirst
	fNextShape
	fForms
	fFormsPrevTag
	fNextForms
)

// weight is one feature's vote for one tag.
type weight struct {
	tag Tag
	w   float32
}

// Model is a trained tagger. It is read-only after loading, so any number
// of goroutines may use it.
type Model struct {
	// Tags are the tags' names; Tags[0] is "" (no tag).
	Tags []string
	// known gives the tag of words that had one tag nearly always in the
	// training text: they are not put to the vote.
	known map[string]Tag
	// The features, by the hash of their kind and text: feature keys[i]
	// has the weights votes[first[i]:first[i+1]]. keys is sorted.
	keys  []uint64
	first []uint32
	votes []weight

	byName map[string]Tag

	// Lexicon says what a word can be (spell.Dict.Forms): a hint the
	// model was trained with, and must be given again to tag as well. It
	// returns a short string, the same for words of the same kind, or ""
	// for a word it does not have. Nil is a lexicon with no words.
	Lexicon func(word string) string
}

// DictLexicon is the Lexicon of the embedded English dictionary: a
// word's spell.Forms as two hexadecimal digits.
func DictLexicon() (func(string) string, error) {
	d, err := spell.English()
	if err != nil {
		return nil, err
	}
	return func(w string) string {
		f, ok := d.Forms(w)
		if !ok {
			return ""
		}
		const hex = "0123456789abcdef"
		return string([]byte{hex[f>>4], hex[f&15]})
	}, nil
}

//go:embed data/en.tagger.gz
var englishData []byte

var english struct {
	once  sync.Once
	model *Model
	err   error
}

// English returns the embedded English tagger, decoding it on the first
// call.
func English() (*Model, error) {
	english.once.Do(func() {
		zr, err := gzip.NewReader(bytes.NewReader(englishData))
		if err != nil {
			english.err = err
			return
		}
		english.model, english.err = ReadModel(io.LimitReader(zr, limits.ProofTaggerMaxBytes))
		if english.err == nil {
			english.model.Lexicon, english.err = DictLexicon()
		}
	})
	return english.model, english.err
}

// TagOf returns the Tag named name (NN, VBZ), or 0 if the model has none.
func (m *Model) TagOf(name string) Tag { return m.byName[name] }

// Name returns a Tag's name.
func (m *Model) Name(t Tag) string {
	if int(t) < len(m.Tags) {
		return m.Tags[t]
	}
	return ""
}

// Tag sets the Tag of every token of one sentence.
func (m *Model) Tag(sentence []Token) {
	ctx := newContext(sentence, m.Lexicon)
	prev, prev2 := Tag(0), Tag(0)
	scores := make([]float32, len(m.Tags))
	for i := range sentence {
		t, ok := m.known[ctx.norm[i+2]]
		if !ok {
			clear(scores)
			features(ctx, i, prev, prev2, func(key uint64) {
				for _, v := range m.find(key) {
					scores[v.tag] += v.w
				}
			})
			t = 1
			for k := 2; k < len(scores); k++ {
				if scores[k] > scores[t] {
					t = Tag(k)
				}
			}
		}
		sentence[i].Tag = t
		prev2, prev = prev, t
	}
}

// find returns the weights of the feature with this key.
func (m *Model) find(key uint64) []weight {
	lo, hi := 0, len(m.keys)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if m.keys[mid] < key {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo < len(m.keys) && m.keys[lo] == key {
		return m.votes[m.first[lo]:m.first[lo+1]]
	}
	return nil
}

// context is a sentence as the features see it: each word normalised,
// with two start marks before and two end marks after, so that the
// features of the first and last words need no special cases.
type context struct {
	norm  []string // norm[i+2] is token i
	raw   []string
	forms []string // forms[i+1] is what the lexicon says of token i
}

func newContext(sentence []Token, lexicon func(string) string) *context {
	c := &context{norm: make([]string, 0, len(sentence)+4), raw: make([]string, len(sentence)),
		forms: make([]string, len(sentence)+2)}
	c.norm = append(c.norm, "-START-", "-START2-")
	for i, t := range sentence {
		c.raw[i] = t.Text
		c.norm = append(c.norm, normalize(t.Text))
		if lexicon != nil {
			c.forms[i+1] = lexicon(strings.ReplaceAll(t.Text, "’", "'"))
		}
	}
	c.norm = append(c.norm, "-END-", "-END2-")
	return c
}

// normalize is the form of a word the features use: lower case, with a
// typographic apostrophe or quotation mark as the plain one, and all
// numbers alike (years apart, since they behave differently).
func normalize(w string) string {
	digits, other := 0, 0
	for _, r := range w {
		switch {
		case unicode.IsDigit(r):
			digits++
		case r != '.' && r != ',' && r != '-' && r != '/' && r != ':':
			other++
		}
	}
	switch {
	case digits > 0 && other == 0 && digits == 4 && len(w) == 4:
		return "!YEAR"
	case digits > 0 && other == 0:
		return "!DIGITS"
	}
	w = strings.ToLower(w)
	if strings.ContainsAny(w, "’‘“”") {
		w = strings.NewReplacer("’", "'", "‘", "'", "“", `"`, "”", `"`).Replace(w)
	}
	return w
}

// shape describes a word's capitals, digits and marks in one letter each.
func shape(w string) string {
	var upper, lower, digit, hyphen, first bool
	for i, r := range w {
		switch {
		case unicode.IsUpper(r):
			upper = true
			first = first || i == 0
		case unicode.IsLower(r):
			lower = true
		case unicode.IsDigit(r):
			digit = true
		case r == '-':
			hyphen = true
		}
	}
	var b [5]byte
	n := 0
	for _, f := range []struct {
		on bool
		c  byte
	}{{first && lower, 'C'}, {upper && !lower, 'U'}, {upper && lower && !first, 'M'}, {digit, 'd'}, {hyphen, '-'}} {
		if f.on {
			b[n] = f.c
			n++
		}
	}
	return string(b[:n])
}

// suffix is the last n bytes of w (all of a shorter word).
func suffix(w string, n int) string {
	if len(w) <= n {
		return w
	}
	return w[len(w)-n:]
}

// features calls add with the key of every feature of token i, given the
// tags of the two tokens before it.
func features(c *context, i int, prev, prev2 Tag, add func(uint64)) {
	n := c.norm
	k := i + 2
	w := n[k]
	p, p2 := string(rune('A'+prev)), string(rune('A'+prev2))
	add(key(fBias, "", ""))
	add(key(fWord, w, ""))
	add(key(fSuffix3, suffix(w, 3), ""))
	add(key(fSuffix2, suffix(w, 2), ""))
	add(key(fPrefix1, w[:min(len(w), 1)], ""))
	add(key(fShape, shape(c.raw[i]), ""))
	add(key(fPrevTag, p, ""))
	add(key(fPrev2Tag, p2, ""))
	add(key(fPrevTags, p, p2))
	add(key(fPrevTagWord, p, w))
	add(key(fPrevWord, n[k-1], ""))
	add(key(fPrevSuffix, suffix(n[k-1], 3), ""))
	add(key(fPrev2Word, n[k-2], ""))
	add(key(fNextWord, n[k+1], ""))
	add(key(fNextSuffix, suffix(n[k+1], 3), ""))
	add(key(fNext2Word, n[k+2], ""))
	add(key(fSuffix4, suffix(w, 4), ""))
	add(key(fPrefix3, w[:min(len(w), 3)], ""))
	if i == 0 {
		add(key(fShapeFirst, shape(c.raw[i]), ""))
	}
	if i+1 < len(c.raw) {
		add(key(fNextShape, shape(c.raw[i+1]), ""))
	}
	add(key(fForms, c.forms[i+1], ""))
	add(key(fFormsPrevTag, c.forms[i+1], p))
	add(key(fNextForms, c.forms[i+2], ""))
}

// key hashes a feature's kind and its one or two strings (FNV-1a, 64
// bits: with a few hundred thousand features a clash is very unlikely,
// and would only blur two features into one).
func key(kind byte, a, b string) uint64 {
	const prime = 1099511628211
	h := uint64(14695981039346656037)
	h = (h ^ uint64(kind)) * prime
	for i := 0; i < len(a); i++ {
		h = (h ^ uint64(a[i])) * prime
	}
	h = (h ^ 0xff) * prime
	for i := 0; i < len(b); i++ {
		h = (h ^ uint64(b[i])) * prime
	}
	return h
}

// modelMagic starts a model file. After it come, little-endian: the
// number of tags and each tag (a length byte and the name); the number
// of known words and each (length byte, word, tag byte); the scale the
// weights were multiplied by to make them 16-bit integers; the number of
// features; then for each feature, in key order, its key (8 bytes), its
// number of weights (a byte) and each weight (tag byte, 2 bytes).
const modelMagic = "OLTAG1\n"

// ReadModel reads a model file.
func ReadModel(r io.Reader) (*Model, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	bad := errors.New("tag: damaged model file")
	if !bytes.HasPrefix(data, []byte(modelMagic)) {
		return nil, errors.New("tag: not a model file")
	}
	p := data[len(modelMagic):]
	take := func(n int) []byte {
		if n < 0 || n > len(p) {
			p = nil
			return make([]byte, max(n, 0))
		}
		b := p[:n]
		p = p[n:]
		return b
	}
	u32 := func() int { return int(binary.LittleEndian.Uint32(take(4))) }
	m := &Model{byName: map[string]Tag{}}
	nTags := u32()
	if nTags < 2 || nTags > 255 {
		return nil, bad
	}
	for i := 0; i < nTags; i++ {
		name := string(take(int(take(1)[0])))
		m.Tags = append(m.Tags, name)
		m.byName[name] = Tag(i)
	}
	nKnown := u32()
	if nKnown < 0 || nKnown > len(p) {
		return nil, bad
	}
	m.known = make(map[string]Tag, nKnown)
	for i := 0; i < nKnown; i++ {
		w := string(take(int(take(1)[0])))
		t := int(take(1)[0])
		if t == 0 || t >= nTags {
			return nil, bad
		}
		m.known[w] = Tag(t)
	}
	scale := float32(u32())
	nFeatures := u32()
	if scale <= 0 || nFeatures < 0 || nFeatures > len(p)/9 {
		return nil, bad
	}
	m.keys = make([]uint64, 0, nFeatures)
	m.first = make([]uint32, 0, nFeatures+1)
	for i := 0; i < nFeatures; i++ {
		k := binary.LittleEndian.Uint64(take(8))
		if i > 0 && k <= m.keys[i-1] {
			return nil, bad
		}
		m.keys = append(m.keys, k)
		m.first = append(m.first, uint32(len(m.votes)))
		for n := int(take(1)[0]); n > 0; n-- {
			b := take(3)
			if b[0] == 0 || int(b[0]) >= nTags {
				return nil, bad
			}
			m.votes = append(m.votes, weight{Tag(b[0]), float32(int16(binary.LittleEndian.Uint16(b[1:]))) / scale})
		}
	}
	m.first = append(m.first, uint32(len(m.votes)))
	if p == nil || len(p) != 0 {
		return nil, bad // cut short, or something after the end
	}
	return m, nil
}
