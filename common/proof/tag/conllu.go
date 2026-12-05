// Reading a treebank in CoNLL-U format, for training and scoring the
// tagger (cmd/proofdata, cmd/proofeval).

package tag

import (
	"bufio"
	"io"
	"strings"
)

// Sentence is one sentence of a treebank: its text as written and its
// words with their Penn Treebank tags.
type Sentence struct {
	Text  string
	Words []Tagged
}

// ReadCoNLLU reads the sentences of a CoNLL-U file: the "# text =" line
// and, for every word line, the form (column 2) and the
// language-specific tag (column 5). Lines for multiword tokens (1-2
// don't) and empty nodes (1.1) are passed over: their parts follow as
// words of their own.
func ReadCoNLLU(r io.Reader) ([]Sentence, error) {
	var out []Sentence
	var cur Sentence
	flush := func() {
		if len(cur.Words) > 0 {
			out = append(out, cur)
		}
		cur = Sentence{}
	}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		switch {
		case line == "":
			flush()
		case strings.HasPrefix(line, "# text = "):
			cur.Text = strings.TrimPrefix(line, "# text = ")
		case line[0] == '#':
		default:
			f := strings.Split(line, "\t")
			if len(f) < 5 || strings.ContainsAny(f[0], "-.") {
				continue
			}
			cur.Words = append(cur.Words, Tagged{Word: f[1], Tag: f[4]})
		}
	}
	flush()
	return out, sc.Err()
}
