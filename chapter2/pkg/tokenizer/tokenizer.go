package tokenizer

import (
	"regexp"
	"strings"
)

var tokenizerRegex = regexp.MustCompile(`--|[,.:;?_!"()']|[^,.:;?_!"()'\s\-]+(-[^,.:;?_!"()'\s\-]+)*`)
var punctuationSpaceRegex = regexp.MustCompile(`\s+([,.?!"()'])`)

type Tokenizer struct {
	strToInt map[string]int
	intToStr map[int]string
}

func NewTokenizer(vocab map[string]int) *Tokenizer {
	intToStr := make(map[int]string)
	for str, int := range vocab {
		intToStr[int] = str
	}

	return &Tokenizer{
		strToInt: vocab,
		intToStr: intToStr,
	}
}

func (t *Tokenizer) Encode(text string) []int {
	preprocessed := tokenizerRegex.FindAllString(text, -1)

	var encoded = make([]int, len(preprocessed))

	for i, token := range preprocessed {
		var ok bool
		encoded[i], ok = t.strToInt[token]
		if !ok {
			encoded[i] = t.strToInt["<|unk|>"]
		}
	}

	return encoded
}

func (t *Tokenizer) Decode(tokens []int) string {
	var decoded = make([]string, len(tokens))
	for i, token := range tokens {
		decoded[i] = t.intToStr[token]
	}

	text := strings.Join(decoded, " ")
	text = punctuationSpaceRegex.ReplaceAllString(text, "$1")
	return text
}
