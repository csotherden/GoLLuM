package main

import (
	"fmt"
	"log"

	"GoLLuM/chapter4/pkg/dummygpt"

	"github.com/pkoukk/tiktoken-go"
	"gorgonia.org/tensor"
)

func main() {
	config := dummygpt.Config{
		VocabSize:     50257,
		ContextLength: 1024,
		EmbDim:        768,
		NumHeads:      12,
		NumLayers:     12,
		DropRate:      0.1,
		QKVBias:       false,
	}

	// Construct the dummy GPT model
	model := dummygpt.NewDummyGPTModel(config, 123)

	// Tokenization using tiktoken-go (equivalent to Python tiktoken.get_encoding(\"gpt2\"))
	tokenizer, err := tiktoken.GetEncoding("r50k_base")
	if err != nil {
		log.Fatalf("Error creating tokenizer: %v", err)
	}

	txt1 := "Every effort moves you"
	txt2 := "Every day holds a"

	encoded1 := tokenizer.Encode(txt1, nil, nil)
	encoded2 := tokenizer.Encode(txt2, nil, nil)

	fmt.Printf("Encoded txt1: %v\n", encoded1)
	fmt.Printf("Encoded txt2: %v\n", encoded2)

	// Build a batch by padding to the maximum sequence length
	batchSize := 2
	len1 := len(encoded1)
	len2 := len(encoded2)
	seqLen := len1
	if len2 > seqLen {
		seqLen = len2
	}
	if seqLen > config.ContextLength {
		log.Fatalf("Sequence length %d exceeds model ContextLength %d", seqLen, config.ContextLength)
	}

	batchData := make([]int, batchSize*seqLen)

	// Row 0
	copy(batchData[0:len1], encoded1)
	// Pad remaining positions with 0
	for i := len1; i < seqLen; i++ {
		batchData[i] = 0
	}

	// Row 1
	offset := seqLen
	copy(batchData[offset:offset+len2], encoded2)
	for i := len2; i < seqLen; i++ {
		batchData[offset+i] = 0
	}

	inIdx := tensor.New(
		tensor.WithShape(batchSize, seqLen),
		tensor.WithBacking(batchData),
	)

	fmt.Printf("Batch token indices (shape %v):\n%v\n", inIdx.Shape(), inIdx)

	// Forward pass
	logits, err := model.Forward(inIdx)
	if err != nil {
		log.Fatalf("Error in model.Forward: %v", err)
	}

	fmt.Printf("Output shape: %v\n", logits.Shape()) // Expect (batchSize, seqLen, vocabSize)

	// Logits are very large (vocabSize=50257). For sanity, print only a small slice.
	logitsData := logits.Data().([]float32)
	if len(logitsData) > 20 {
		fmt.Printf("First token, first 20 logits: %v\n", logitsData[:20])
	} else {
		fmt.Printf("Logits data: %v\n", logitsData)
	}
}
