package main

import (
	"fmt"
	"log"

	"GoLLuM/chapter3/pkg/attention"

	"gorgonia.org/tensor"
)

func main() {
	// 1. Setup the hardcoded data (same as previous examples)
	data := []float32{
		0.43, 0.15, 0.89, // Your    (x^1)
		0.55, 0.87, 0.66, // journey (x^2)
		0.57, 0.85, 0.64, // starts  (x^3)
		0.22, 0.58, 0.33, // with    (x^4)
		0.77, 0.25, 0.10, // one     (x^5)
		0.05, 0.80, 0.55, // step    (x^6)
	}

	// 2. Create a batch by stacking two copies of inputs
	batchSize := 2
	numTokens := 6
	dIn := 3

	batchData := make([]float32, batchSize*numTokens*dIn)
	copy(batchData[0:numTokens*dIn], data)
	copy(batchData[numTokens*dIn:], data)

	batch := tensor.New(
		tensor.WithShape(batchSize, numTokens, dIn),
		tensor.WithBacking(batchData),
	)

	fmt.Printf("Batch shape: %v\n", batch.Shape()) // (2, 6, 3)

	// 3. Create CausalAttention layer
	dOut := 2
	contextLength := batch.Shape()[1]
	dropoutProb := float32(0.0) // match Python example using 0.0 here
	seed := int64(123)

	ca := attention.NewCausalAttention(dIn, dOut, contextLength, dropoutProb, seed)

	// 4. Forward pass
	contextVecs, err := ca.Forward(batch)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("\nContext vectors:\n%v\n", contextVecs)
	fmt.Printf("context_vecs.shape: %v\n", contextVecs.Shape())
}
