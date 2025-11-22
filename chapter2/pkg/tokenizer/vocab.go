package tokenizer

import "slices"

func BuildVocab(text string) map[string]int {
	preprocessed := tokenizerRegex.FindAllString(text, -1)

	vocab := make(map[string]int)
	for _, word := range preprocessed {
		vocab[word] = 0
	}

	allTokens := make([]string, 0, len(vocab))
	for token := range vocab {
		allTokens = append(allTokens, token)
	}
	slices.Sort(allTokens)

	allTokens = append(allTokens, "<|endoftext|>")
	allTokens = append(allTokens, "<|unk|>")

	for i, token := range allTokens {
		vocab[token] = i
	}
	return vocab
}
