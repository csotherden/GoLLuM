package main

import (
	"fmt"
	"log"

	"github.com/pkoukk/tiktoken-go"
)

func main() {
	tokenizer, err := tiktoken.GetEncoding("r50k_base") // r50k_base is the encoding for the GPT-2 model
	if err != nil {
		log.Fatalf("Error creating tokenizer: %v", err)
	}

	text := "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."

	encoded := tokenizer.Encode(text, []string{"<|endoftext|>"}, nil)
	fmt.Printf("%#v\n", encoded)

	decoded := tokenizer.Decode(encoded)
	fmt.Printf("%#v\n", decoded)
}
