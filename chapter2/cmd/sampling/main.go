package main

import (
	"fmt"
	"log"
	"os"

	"github.com/pkoukk/tiktoken-go"
)

func main() {
	rawText, err := os.ReadFile("the-verdict.txt")
	if err != nil {
		log.Fatalf("Error reading file: %v", err)
	}

	tokenizer, err := tiktoken.GetEncoding("r50k_base") // r50k_base is the encoding for the GPT-2 model
	if err != nil {
		log.Fatalf("Error creating tokenizer: %v", err)
	}

	encText := tokenizer.Encode(string(rawText), nil, nil)

	encSample := encText[50:]

	contextSize := 4

	x := encSample[:contextSize]
	y := encSample[1 : contextSize+1]

	fmt.Printf("x: %#v\n", x)
	fmt.Printf("y:\t%#v\n", y)

	for i := 1; i < contextSize+1; i++ {
		context := encSample[:i]
		desired := encSample[i]

		fmt.Printf("%#v ----> %#v\n", context, desired)
	}

	for i := 1; i < contextSize+1; i++ {
		context := encSample[:i]
		desired := encSample[i]

		fmt.Printf("%#v ----> %#v\n", tokenizer.Decode(context), tokenizer.Decode([]int{desired}))
	}
}
