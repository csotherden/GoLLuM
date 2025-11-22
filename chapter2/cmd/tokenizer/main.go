package main

import (
	"GoLLuM/chapter2/pkg/tokenizer"
	"fmt"
	"log"
	"os"
	"strings"
)

func main() {
	rawText, err := os.ReadFile("the-verdict.txt")
	if err != nil {
		log.Fatalf("Error reading file: %v", err)
	}

	testText := `"It's the last he painted you know, Mrs. Gisburn said with pardonable pride."`

	vocab := tokenizer.BuildVocab(string(rawText))
	t := tokenizer.NewTokenizer(vocab)

	encoded := t.Encode(testText)
	fmt.Printf("%#v\n", encoded)

	decoded := t.Decode(encoded)
	fmt.Printf("%#v\n", decoded)

	unknownText := "Hello, do you like tea?"

	encodedUnknown := t.Encode(unknownText)
	fmt.Printf("%#v\n", encodedUnknown)

	decodedUnknown := t.Decode(encodedUnknown)
	fmt.Printf("%#v\n", decodedUnknown)

	text1 := "Hello, do you like tea?"
	text2 := "In the sunlit terraces of the palace."

	text := strings.Join([]string{text1, text2}, " <|endoftext|> ")
	fmt.Printf("%#v\n", text)

	encoded = t.Encode(text)
	fmt.Printf("%#v\n", encoded)

	decoded = t.Decode(encoded)
	fmt.Printf("%#v\n", decoded)
}
