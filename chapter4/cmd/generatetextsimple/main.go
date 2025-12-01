package main

import (
	"fmt"
	"log"

	"GoLLuM/chapter4/pkg/dummygpt"

	"github.com/pkoukk/tiktoken-go"
)

func main() {
	// Configuration (GPT-2 124M style)
	cfg := dummygpt.Config{
		VocabSize:     50257,
		ContextLength: 1024,
		EmbDim:        768,
		NumHeads:      12,
		NumLayers:     12,
		DropRate:      0.0, // disable dropout for deterministic generation (like model.eval())
		QKVBias:       false,
	}

	// Tokenizer equivalent to tiktoken.get_encoding("gpt2")
	tokenizer, err := tiktoken.GetEncoding("r50k_base")
	if err != nil {
		log.Fatalf("Error creating tokenizer: %v", err)
	}

	startContext := "Hello, I am"
	encoded := tokenizer.Encode(startContext, nil, nil)
	fmt.Printf("encoded: %v\n", encoded)

	// Build initial idx as a batch of size 1
	idx := [][]int{encoded}
	fmt.Printf("Initial idx lengths: %d\n", len(idx[0]))

	// Construct the model
	model := dummygpt.NewDummyGPTModel(cfg, 123)

	// Generation helper
	gen := dummygpt.NewGenerateTextSimple(model, cfg.ContextLength)

	maxNewTokens := 6
	outIdx, err := gen.Generate(idx, maxNewTokens)
	if err != nil {
		log.Fatalf("Error during generation: %v", err)
	}

	fmt.Printf("Output indices: %v\n", outIdx)
	fmt.Printf("Output length: %d\n", len(outIdx[0]))

	// Decode back to text
	decoded := tokenizer.Decode(outIdx[0])
	fmt.Println("Decoded text:")
	fmt.Println(decoded)
}
