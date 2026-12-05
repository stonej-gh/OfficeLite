// Package tag splits English text into sentences and tokens and gives
// each token its part of speech. The grammar checker's rules are written
// over its output.
//
// Tokens follow the conventions of the Penn Treebank and of the treebank
// the tagger is trained on (Universal Dependencies English-EWT), since
// the tagger only knows text cut up that way: punctuation marks are
// tokens of their own, a hyphen between words is one too (well - known),
// and contractions come apart at the clitic: do n't, I 'm, the dog 's,
// can not. Positions are counted in characters (runes), as in package
// text.
package tag

import (
	"strings"
	"unicode"
)

// Token is one token of a text.
type Token struct {
	Start, End int    // the characters [Start, End) of the text
	Text       string // the token as written
	Tag        Tag    // its part of speech, once tagged
}

// Tokens splits s into tokens, in order.
func Tokens(s string) []Token {
	var out []Token
	runes := []rune(s)
	for i := 0; i < len(runes); {
		if unicode.IsSpace(runes[i]) || runes[i] == '￼' {
			i++
			continue
		}
		// One chunk: a run without white space.
		j := i
		for j < len(runes) && !unicode.IsSpace(runes[j]) && runes[j] != '￼' {
			j++
		}
		out = appendChunk(out, runes, i, j)
		i = j
	}
	return out
}

// appendChunk adds the tokens of runes[from:to], a run without white
// space.
func appendChunk(out []Token, runes []rune, from, to int) []Token {
	add := func(a, b int) {
		if b > a {
			out = append(out, Token{Start: a, End: b, Text: string(runes[a:b])})
		}
	}
	chunk := string(runes[from:to])
	// An address or a file name is one token, whatever is in it. A
	// trailing mark is not part of it.
	if isAddress(chunk) || isDottedName(chunk) {
		end := to
		for end > from && strings.ContainsRune(".,;:!?)]}\"'’”", runes[end-1]) {
			end--
		}
		add(from, end)
		for k := end; k < to; k++ {
			add(k, k+1)
		}
		return out
	}
	for i := from; i < to; {
		r := runes[i]
		switch {
		case isWordRune(r):
			j := wordEnd(runes, i, to)
			// The period of an abbreviation belongs to it: Dr., Inc.
			if j < to && runes[j] == '.' && abbreviations[strings.ToLower(string(runes[i:j]))] {
				j++
			}
			out = appendWord(out, runes, i, j)
			i = j
		case r == '.' || r == '!' || r == '?' || r == '-' || r == '*' || r == '_' || r == '=':
			// A run of one mark is one token: ..., --, !!! (and ! with
			// ? in any mix: ?!)
			j := i
			for j < to && (runes[j] == r || (r == '!' || r == '?') && (runes[j] == '!' || runes[j] == '?')) {
				j++
			}
			add(i, j)
			i = j
		default:
			add(i, i+1)
			i++
		}
	}
	return out
}

func isWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsMark(r)
}

func isApostrophe(r rune) bool { return r == '\'' || r == '’' }

// isAddress reports whether a run without white space is an internet
// address: it has "://" or an @ between word characters, or starts with
// www.
func isAddress(chunk string) bool {
	if strings.Contains(chunk, "://") || strings.HasPrefix(strings.ToLower(chunk), "www.") {
		return true
	}
	at := strings.IndexByte(chunk, '@')
	return at > 0 && at < len(chunk)-1 && strings.Contains(chunk[at:], ".")
}

// isDottedName reports whether a run without white space is a file or
// host name: letters, digits and - _ with a period inside, the last part
// two to four letters (report.docx, example.com). A capital after the
// period makes it two sentences with the space left out.
func isDottedName(chunk string) bool {
	chunk = strings.TrimRight(chunk, ".,;:!?)]}\"'’”")
	dot := strings.LastIndexByte(chunk, '.')
	if dot <= 0 || len(chunk)-dot-1 < 2 || len(chunk)-dot-1 > 4 {
		return false
	}
	for i, r := range chunk {
		switch {
		case i > dot && !unicode.IsLower(r) && !unicode.IsDigit(r):
			return false
		case !isWordRune(r) && r != '.' && r != '-' && r != '_':
			return false
		}
	}
	return unicode.IsLetter(rune(chunk[dot+1])) && !strings.Contains(chunk, "..")
}

// wordEnd returns the end of the word starting at i: letters, digits and
// marks, with these inside it when a word character follows: an
// apostrophe (don't, o'clock), a period or comma between digits (3.5,
// 1,000), a period after a single letter (U.S., e.g.), and a slash or
// colon between digits (1/2, 10:30).
func wordEnd(runes []rune, i, to int) int {
	j := i
	for j < to {
		r := runes[j]
		switch {
		case isWordRune(r):
			j++
			continue
		case j+1 < to && isWordRune(runes[j+1]):
			next, prev := runes[j+1], runes[j-1]
			digits := unicode.IsDigit(prev) && unicode.IsDigit(next)
			switch {
			case isApostrophe(r) && unicode.IsLetter(next),
				(r == '.' || r == ',' || r == '/' || r == ':') && digits,
				r == '.' && unicode.IsLetter(prev) && unicode.IsLetter(next) && (j-2 < i || !isWordRune(runes[j-2])):
				j++
				continue
			}
		case r == '.' && j-1 >= i && unicode.IsLetter(runes[j-1]) && (j-2 < i || runes[j-2] == '.') && j > i+1:
			// The last period of an abbreviation of single letters
			// (U.S.) belongs to it.
			j++
		}
		break
	}
	return j
}

// clitics are the endings a contraction is split at, lower case, longest
// first.
var clitics = []string{"n't", "'ll", "'re", "'ve", "'s", "'m", "'d"}

// appendWord adds the tokens of the word runes[a:b]: the word, or its
// parts when it is a contraction.
func appendWord(out []Token, runes []rune, a, b int) []Token {
	w := strings.ReplaceAll(strings.ToLower(string(runes[a:b])), "’", "'")
	cut := b
	switch {
	case w == "cannot":
		cut = a + 3
	default:
		for _, c := range clitics {
			if n := len(c); len(w) > n && strings.HasSuffix(w, c) {
				cut = b - n // the clitics are ASCII: n bytes are n runes
				break
			}
		}
	}
	if cut > a {
		out = append(out, Token{Start: a, End: cut, Text: string(runes[a:cut])})
	}
	if cut < b {
		out = append(out, Token{Start: cut, End: b, Text: string(runes[cut:b])})
	}
	return out
}

// abbreviations end in a period that does not end a sentence, lower
// case, without the period.
var abbreviations = map[string]bool{
	"mr": true, "mrs": true, "ms": true, "dr": true, "prof": true, "sr": true, "jr": true, "st": true,
	"vs": true, "etc": true, "inc": true, "ltd": true, "co": true, "corp": true, "fig": true,
	"jan": true, "feb": true, "mar": true, "apr": true, "jun": true, "jul": true, "aug": true, "sep": true,
	"sept": true, "oct": true, "nov": true, "dec": true, "gen": true, "col": true, "lt": true, "sgt": true,
	"rev": true, "hon": true, "gov": true, "sen": true, "rep": true, "approx": true, "dept": true, "est": true,
}

// Sentences cuts tokens into sentences: after a period, question mark or
// exclamation mark (and any closing quotation marks or brackets after
// it) when the next token starts with a capital letter, a digit or an
// opening quotation mark, unless the period belongs to an abbreviation
// (Dr. Smith). The slices share tokens' memory.
func Sentences(tokens []Token) [][]Token {
	var out [][]Token
	start := 0
	for i := 0; i < len(tokens); i++ {
		t := tokens[i].Text
		if t == "" || !strings.ContainsRune(".!?", rune(t[0])) || strings.Trim(t, ".!?") != "" {
			continue
		}
		end := i + 1
		for end < len(tokens) && isCloser(tokens[end].Text) && tokens[end].Start == tokens[end-1].End {
			end++
		}
		if end < len(tokens) && !startsSentence(tokens[end].Text) {
			continue
		}
		out = append(out, tokens[start:end])
		start, i = end, end-1
	}
	if start < len(tokens) {
		out = append(out, tokens[start:])
	}
	return out
}

func isCloser(t string) bool {
	return t == `"` || t == "'" || t == "”" || t == "’" || t == ")" || t == "]"
}

func startsSentence(t string) bool {
	r := []rune(t)[0]
	return unicode.IsUpper(r) || unicode.IsDigit(r) || strings.ContainsRune("\"'“‘([", r)
}
