package tag

import (
	"bytes"
	"reflect"
	"strings"
	"testing"
)

func texts(tokens []Token) []string {
	out := make([]string, len(tokens))
	for i, t := range tokens {
		out[i] = t.Text
	}
	return out
}

func TestTokens(t *testing.T) {
	tests := []struct {
		in   string
		want string // the tokens, separated by spaces
	}{
		{"", ""},
		{"  \t\n", ""},
		{"Hello, world!", "Hello , world !"},
		{"I don't think it's John's.", "I do n't think it 's John 's ."},
		{"We’re sure they’ll say I’m right; you’ve seen it, he’d know.", "We ’re sure they ’ll say I ’m right ; you ’ve seen it , he ’d know ."},
		{"I cannot and can't and won't.", "I can not and ca n't and wo n't ."},
		{"DON'T SHOUT", "DO N'T SHOUT"},
		{"a well-known, state-of-the-art thing", "a well - known , state - of - the - art thing"},
		{"Wait... what?! No -- really!!!", "Wait ... what ?! No -- really !!!"},
		{`He said "yes" (twice).`, `He said " yes " ( twice ) .`},
		{"It costs $3.50, or 1,000 yen, at 10:30 on 1/2.", "It costs $ 3.50 , or 1,000 yen , at 10:30 on 1/2 ."},
		{"The U.S. and the U.K. agreed, e.g. on trade.", "The U.S. and the U.K. agreed , e.g. on trade ."},
		{"Dr. Smith of Acme Inc. met Mr. Jones.", "Dr. Smith of Acme Inc. met Mr. Jones ."},
		{"See https://example.com/a?b=1, jo@example.org or www.example.com.", "See https://example.com/a?b=1 , jo@example.org or www.example.com ."},
		{"Open report.docx and notes_v2.txt, then example.com.", "Open report.docx and notes_v2.txt , then example.com ."},
		{"The end.Start again", "The end . Start again"},
		{"o'clock rock 'n' roll", "o'clock rock ' n ' roll"},
		{"café naïve \u2014 fin", "café naïve \u2014 fin"},
		{"a ￼ picture", "a picture"},
		{"\ufeffStart\u200bhere", "Start here"},
		{"Ph.D., e.g. this; at 5 p.m.", "Ph.D. , e.g. this ; at 5 p.m."},
		{"Gen. Lee saw the gen and a fig.", "Gen. Lee saw the gen and a fig ."},
	}
	for _, tc := range tests {
		tokens := Tokens(tc.in)
		if got := strings.Join(texts(tokens), " "); got != tc.want {
			t.Errorf("Tokens(%q)\n got %s\nwant %s", tc.in, got, tc.want)
		}
		// Every token's range gives back its text, in order.
		runes, last := []rune(tc.in), 0
		for _, tok := range tokens {
			if tok.Start < last || string(runes[tok.Start:tok.End]) != tok.Text {
				t.Errorf("Tokens(%q): token %q has range [%d,%d)", tc.in, tok.Text, tok.Start, tok.End)
			}
			last = tok.End
		}
	}
}

func TestSentences(t *testing.T) {
	tests := []struct {
		in   string
		want []string
	}{
		{"", nil},
		{"One sentence", []string{"One sentence"}},
		{"First one. Second one! Third? Yes.", []string{"First one .", "Second one !", "Third ?", "Yes ."}},
		{"Dr. Smith arrived. He sat.", []string{"Dr. Smith arrived .", "He sat ."}},
		{"The U.S. Army came. It left.", []string{"The U.S. Army came .", "It left ."}},
		{`She said "Go." Then left.`, []string{`She said " Go . "`, "Then left ."}},
		{"It cost 3.5 dollars. 20 people paid.", []string{"It cost 3.5 dollars .", "20 people paid ."}},
		{"wait... what is this. no capitals here", []string{"wait ... what is this . no capitals here"}},
		{"Really?! Yes.", []string{"Really ?!", "Yes ."}},
		// Initials and names with periods are not sentence ends.
		{"George W. Bush spoke.", []string{"George W . Bush spoke ."}},
		{"J. K. Rowling wrote it.", []string{"J . K . Rowling wrote it ."}},
		{"He has a Ph.D. in physics.", []string{"He has a Ph.D. in physics ."}},
		{"See p. 5 and No. 7 today.", []string{"See p . 5 and No . 7 today ."}},
		{"I... I don't know.", []string{"I ... I do n't know ."}},
		{"We chose plan B. Then we left.", []string{"We chose plan B .", "Then we left ."}},
		// Ordinary words that are also abbreviations, and abbreviations
		// that end sentences.
		{"I ate a fig. It was good.", []string{"I ate a fig .", "It was good ."}},
		{"Ask the rep. He knows.", []string{"Ask the rep .", "He knows ."}},
		{"Rep. Smith and Gen. Jones met on Mar. 3.", []string{"Rep. Smith and Gen. Jones met on Mar. 3 ."}},
		{"We sell nuts, etc. The shop is small.", []string{"We sell nuts , etc.", "The shop is small ."}},
		{"He lives in the U.S. She does not.", []string{"He lives in the U.S.", "She does not ."}},
		{"The U.S. Army and Acme Inc. Europe agreed.", []string{"The U.S. Army and Acme Inc. Europe agreed ."}},
	}
	for _, tc := range tests {
		var got []string
		for _, s := range Sentences(Tokens(tc.in)) {
			got = append(got, strings.Join(texts(s), " "))
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("Sentences(%q)\n got %q\nwant %q", tc.in, got, tc.want)
		}
	}
}

// tagged returns "word/TAG ..." for a text, with the embedded model.
func tagged(t *testing.T, s string) string {
	t.Helper()
	m, err := English()
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, sent := range Sentences(Tokens(s)) {
		m.Tag(sent)
		for _, tok := range sent {
			out = append(out, tok.Text+"/"+m.Name(tok.Tag))
		}
	}
	return strings.Join(out, " ")
}

// TestEnglishTagger checks the embedded model on plain sentences it gets
// right. It is not right everywhere: about one token in seventeen is
// mistagged (cmd/proofeval -tagger measures that on a treebank), and a
// model trained anew may fail a sentence here without being worse.
func TestEnglishTagger(t *testing.T) {
	for in, want := range map[string]string{
		"The children play in the garden.":         "The/DT children/NNS play/VBP in/IN the/DT garden/NN ./.",
		"She writes long letters.":                 "She/PRP writes/VBZ long/JJ letters/NNS ./.",
		"This is a very good idea.":                "This/DT is/VBZ a/DT very/RB good/JJ idea/NN ./.",
		"They have been waiting for an hour.":      "They/PRP have/VBP been/VBN waiting/VBG for/IN an/DT hour/NN ./.",
		"The report was written by the manager.":   "The/DT report/NN was/VBD written/VBN by/IN the/DT manager/NN ./.",
		"Can you send me the file?":                "Can/MD you/PRP send/VB me/PRP the/DT file/NN ?/.",
		"The results are better than we expected.": "The/DT results/NNS are/VBP better/JJR than/IN we/PRP expected/VBD ./.",
		"I don't want to go to London.":            "I/PRP do/VBP n't/RB want/VB to/TO go/VB to/IN London/NNP ./.",
	} {
		if got := tagged(t, in); got != want {
			t.Errorf("%q\n got %s\nwant %s", in, got, want)
		}
	}
	m, _ := English()
	if len(m.Tags) < 40 || m.Tags[0] != "" {
		t.Errorf("tags: %q", m.Tags)
	}
	for _, name := range []string{"NN", "NNS", "VB", "VBZ", "VBP", "VBD", "VBN", "VBG", "JJ", "RB", "DT", "IN", "PRP", "PRP$", "MD", "CC", "TO"} {
		if tg := m.TagOf(name); tg == 0 || m.Name(tg) != name {
			t.Errorf("TagOf(%q) = %d, Name back %q", name, tg, m.Name(tg))
		}
	}
	if m.TagOf("XYZ") != 0 || m.Name(250) != "" {
		t.Error("an unknown tag has a number, or an unknown number a name")
	}
	// Nothing to tag, and odd input, do no harm.
	m.Tag(nil)
	odd := Tokens("\x00 \xff ☃ 你好 ́ 😀 a")
	m.Tag(odd)
	for _, tok := range odd {
		if tok.Tag == 0 {
			t.Errorf("token %q got no tag", tok.Text)
		}
	}
}

const sampleCoNLLU = `# sent_id = 1
# text = The dogs don't bark.
1	The	the	DET	DT	_	2	det	_	_
2	dogs	dog	NOUN	NNS	_	5	nsubj	_	_
3-4	don't	_	_	_	_	_	_	_	_
3	do	do	AUX	VBP	_	5	aux	_	_
4	n't	not	PART	RB	_	5	advmod	_	SpaceAfter=No
5	bark	bark	VERB	VB	_	0	root	_	SpaceAfter=No
5.1	bark	bark	VERB	VB	_	_	_	_	_
6	.	.	PUNCT	.	_	5	punct	_	_

# text = A cat sleeps.
1	A	a	DET	DT	_	2	det	_	_
2	cat	cat	NOUN	NN	_	3	nsubj	_	_
3	sleeps	sleep	VERB	VBZ	_	0	root	_	SpaceAfter=No
4	.	.	PUNCT	.	_	3	punct	_	_
`

func TestReadCoNLLU(t *testing.T) {
	got, err := ReadCoNLLU(strings.NewReader(sampleCoNLLU))
	if err != nil {
		t.Fatal(err)
	}
	want := []Sentence{
		{"The dogs don't bark.", []Tagged{{"The", "DT"}, {"dogs", "NNS"}, {"do", "VBP"}, {"n't", "RB"}, {"bark", "VB"}, {".", "."}}},
		{"A cat sleeps.", []Tagged{{"A", "DT"}, {"cat", "NN"}, {"sleeps", "VBZ"}, {".", "."}}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %+v", got)
	}
}

// TestTrainAndModelFile trains a small model, checks that it learned its
// training sentences and that training twice gives the same file, and
// that the file reads back to a model that tags the same.
func TestTrainAndModelFile(t *testing.T) {
	sentences, _ := ReadCoNLLU(strings.NewReader(sampleCoNLLU))
	// "run" and "runs" are noun and verb by turns, so that the model has
	// to learn from the words around them, and no word is seen often
	// enough to be given its tag without a vote.
	more, _ := ReadCoNLLU(strings.NewReader(`
1	They	_	_	PRP	_
2	run	_	_	VBP	_
3	.	_	_	.	_

1	The	_	_	DT	_
2	run	_	_	NN	_
3	ends	_	_	VBZ	_
4	.	_	_	.	_

1	He	_	_	PRP	_
2	runs	_	_	VBZ	_
3	.	_	_	.	_

1	The	_	_	DT	_
2	runs	_	_	NNS	_
3	end	_	_	VBP	_
4	.	_	_	.	_
`))
	sentences = append(sentences, more...)
	var data [][]Tagged
	for range 15 {
		for _, s := range sentences {
			data = append(data, s.Words)
		}
	}
	m := Train(data, nil, 1)
	if len(m.known) > 3 || len(m.keys) < 30 || len(m.votes) < 50 {
		t.Fatalf("the model has %d known words, %d features and %d weights: nothing was learned by voting",
			len(m.known), len(m.keys), len(m.votes))
	}
	var file, again bytes.Buffer
	if _, err := m.WriteTo(&file); err != nil {
		t.Fatal(err)
	}
	Train(data, nil, 1).WriteTo(&again)
	if !bytes.Equal(file.Bytes(), again.Bytes()) {
		t.Error("training twice gave different files")
	}
	back, err := ReadModel(bytes.NewReader(file.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	// It learned most of its training sentences (not all: the smallest
	// weights are pruned), and the model read back tags as it does.
	tags := func(model *Model) (all []string, right int) {
		for _, s := range sentences {
			toks := make([]Token, len(s.Words))
			for i, w := range s.Words {
				toks[i].Text = w.Word
			}
			model.Tag(toks)
			for i, w := range s.Words {
				all = append(all, model.Name(toks[i].Tag))
				if all[len(all)-1] == w.Tag {
					right++
				}
			}
		}
		return
	}
	trained, right := tags(m)
	if right*4 < len(trained)*3 {
		t.Errorf("the model tags %d of its %d training words right", right, len(trained))
	}
	if read, _ := tags(back); !reflect.DeepEqual(read, trained) {
		t.Errorf("read back, the model tags\n %v\nnot %v", read, trained)
	}

	// A tag the file gives a known word, or a weight, must be one of its
	// tags; and nothing may follow the end.
	big := make([][]Tagged, 0, 60)
	for range 30 {
		big = append(big, sentences[0].Words, sentences[1].Words)
	}
	var knownFile bytes.Buffer
	withKnown := Train(big, nil, 1)
	if len(withKnown.known) == 0 {
		t.Fatal("no known words after 30 repeats")
	}
	withKnown.WriteTo(&knownFile)
	kf := knownFile.Bytes()
	if _, err := ReadModel(bytes.NewReader(kf)); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadModel(bytes.NewReader(append(append([]byte{}, kf...), 0))); err == nil {
		t.Error("a file with a byte after its end was read")
	}
	flips := 0
	for i := len(modelMagic); i < len(kf); i++ {
		bad := append([]byte{}, kf...)
		bad[i] = 0xEE
		if back, err := ReadModel(bytes.NewReader(bad)); err == nil {
			flips++
			for _, tg := range back.known {
				if tg == 0 || int(tg) >= len(back.Tags) {
					t.Fatalf("byte %d changed: a known word has tag %d of %d", i, tg, len(back.Tags))
				}
			}
			for _, v := range back.votes {
				if v.tag == 0 || int(v.tag) >= len(back.Tags) {
					t.Fatalf("byte %d changed: a weight has tag %d of %d", i, v.tag, len(back.Tags))
				}
			}
		}
	}
	_ = flips

	// Damaged files are refused, wherever they are cut.
	good := file.Bytes()
	for _, bad := range [][]byte{nil, []byte("nonsense"), good[:len(modelMagic)], good[:len(good)/2], good[:len(good)-1]} {
		if _, err := ReadModel(bytes.NewReader(bad)); err == nil {
			t.Errorf("a damaged file of %d bytes was read", len(bad))
		}
	}
	for cut := len(modelMagic); cut < len(good); cut++ {
		if _, err := ReadModel(bytes.NewReader(good[:cut])); err == nil {
			t.Fatalf("a file cut at %d of %d bytes was read", cut, len(good))
		}
	}
	// A slice of tokens made by hand, with an empty one, does no harm.
	Sentences([]Token{{Text: "."}, {Text: ""}, {Text: ""}, {Text: "."}})
}

func TestNormalizeAndShape(t *testing.T) {
	for in, want := range map[string]string{
		"The": "the", "1999": "!YEAR", "3.5": "!DIGITS", "1,000": "!DIGITS", "10:30": "!DIGITS",
		"B2B": "b2b", "’s": "'s", "“": `"`, "ÉCOLE": "école",
	} {
		if got := normalize(in); got != want {
			t.Errorf("normalize(%q) = %q", in, got)
		}
	}
	for in, want := range map[string]string{
		"the": "", "The": "C", "THE": "U", "iPhone": "M", "B2B": "Ud", "well-known": "-", "3": "d", "": "",
	} {
		if got := shape(in); got != want {
			t.Errorf("shape(%q) = %q", in, got)
		}
	}
}

func BenchmarkTag(b *testing.B) {
	m, _ := English()
	sents := Sentences(Tokens("The club met on Tuesday to review the budget for the coming year. After a long " +
		"discussion, the members agreed that the first priority should be to repair the roof of the main hall."))
	for b.Loop() {
		for _, s := range sents {
			m.Tag(s)
		}
	}
}
