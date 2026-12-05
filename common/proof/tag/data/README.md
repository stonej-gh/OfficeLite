# Tagger model

`en.tagger.gz` is the English part-of-speech tagger that `common/proof/tag`
embeds. It is generated, not edited: `go run ./cmd/proofdata -tagger`
downloads the treebank below, checks it against a recorded SHA-256, trains
with a fixed seed and writes the file. The same treebank always gives the
same bytes.

## Licence: not OfficeLite's

This one file is under the
[Creative Commons Attribution-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-sa/4.0/),
because it is made from a work under that licence. The rest of OfficeLite,
including the code that trains and reads the model, is under OfficeLite's
own licence.

The model is trained on the training part of the
[Universal Dependencies English Web Treebank](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.19),
release 2.19. Its notice:

```
Universal Dependencies English Web Treebank annotations © 2013-2021
by The Board of Trustees of The Leland Stanford Junior University.
All Rights Reserved.

The annotations and database rights of the Universal Dependencies
English Web Treebank are licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License.

You should have received a copy of the license along with this
work. If not, see <http://creativecommons.org/licenses/by-sa/4.0/>.

The underlying texts come from various sources collected for the
LDC English Web Treebank. Some parts are in the public domain.
Portions may be © 2012 Google Inc., © 2011 Yahoo! Inc.,
© 2012 Trustees of the University of Pennsylvania and/or
© other original authors.
```

The treebank is described in: Natalia Silveira, Timothy Dozat,
Marie-Catherine de Marneffe, Samuel Bowman, Miriam Connor, John Bauer and
Christopher D. Manning, "A Gold Standard Dependency Corpus for English",
LREC 2014.

What was changed: the treebank's words and tags were used to train a
statistical model. The file holds the model's numbers (weights for hashed
features) and the tags of a few hundred very common words; it does not
hold the treebank's sentences.

A program built from OfficeLite that checks grammar has this file inside
it. If you distribute OfficeLite, or such a program, keep this notice
with it; the apps name the model and its licence on File ▸ Info. The
`LICENSE` file at the top of the repository does not cover this file. To build without the model, replace the file with one trained on
text of your own (`tag.Train`).

## Format

Gzip-compressed binary, described at `modelMagic` in `tagger.go`.
