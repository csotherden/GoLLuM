package main

import (
	"fmt"
	"log"
	"os"
	"regexp"
	"slices"
)

func main() {
	rawText, err := os.ReadFile("the-verdict.txt")
	if err != nil {
		log.Fatalf("Error reading file: %v", err)
	}

	fmt.Println(len(rawText))
	fmt.Println(string(rawText[:99]))

	text := "Hello, World. Is this-- a test?"

	re := regexp.MustCompile(`--|[,.:;?_!"()']|[^,.:;?_!"()'\s\-]+(-[^,.:;?_!"()'\s\-]+)*`)

	splitText := re.FindAllString(text, -1)

	fmt.Printf("%#v\n", splitText)

	preprocessed := re.FindAllString(string(rawText), -1)

	fmt.Println(len(preprocessed))
	fmt.Printf("%#v\n", preprocessed[:30])

	vocab := make(map[string]int)
	for _, word := range preprocessed {
		vocab[word] = 0
	}

	allWords := make([]string, 0, len(vocab))
	for word := range vocab {
		allWords = append(allWords, word)
	}
	slices.Sort(allWords)

	for i, word := range allWords {
		vocab[word] = i
	}

	vocabSize := len(allWords)
	fmt.Println(vocabSize)

	for i := 0; i <= 50; i++ {
		fmt.Printf("%s: %d\n", allWords[i], vocab[allWords[i]])
	}
}
