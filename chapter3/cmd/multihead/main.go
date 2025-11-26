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

	// 2. Create a batch by stacking two copies of the sequence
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

	// 3. Multi-head causal attention wrapper (inline, no struct)
	dOut := 2
	contextLength := batch.Shape()[1]
	dropoutProb := float32(0.0) // match Python example using 0.0 here
	numHeads := 2
	baseSeed := int64(123)

	// Create heads: list of CausalAttention instances
	heads := make([]*attention.CausalAttention, numHeads)
	for h := 0; h < numHeads; h++ {
		// Use different seeds per head to mimic PyTorch's sequential RNG draws
		heads[h] = attention.NewCausalAttention(dIn, dOut, contextLength, dropoutProb, baseSeed+int64(h))
	}

	// 4. Forward pass for each head: each returns (batch, numTokens, dOut)
	headOutputs := make([]*tensor.Dense, numHeads)
	for h := 0; h < numHeads; h++ {
		out, err := heads[h].Forward(batch.Clone().(*tensor.Dense))
		if err != nil {
			log.Fatal(err)
		}
		headOutputs[h] = out
	}

	// 5. Concatenate along the last dimension (dim = -1)
	// Result shape: (batch, numTokens, dOut * numHeads)
	outD := dOut * numHeads
	combinedData := make([]float32, batchSize*numTokens*outD)

	for b := 0; b < batchSize; b++ {
		for t := 0; t < numTokens; t++ {
			for h := 0; h < numHeads; h++ {
				headData := headOutputs[h].Data().([]float32)
				for f := 0; f < dOut; f++ {
					// index in this head's output
					headIdx := (b*numTokens+t)*dOut + f
					// index in combined output
					outIdx := (b*numTokens+t)*outD + h*dOut + f
					combinedData[outIdx] = headData[headIdx]
				}
			}
		}
	}

	contextVecs := tensor.New(
		tensor.WithShape(batchSize, numTokens, outD),
		tensor.WithBacking(combinedData),
	)

	fmt.Printf("\nMulti-head context vectors:\n%v\n", contextVecs)
	fmt.Printf("context_vecs.shape: %v\n", contextVecs.Shape())
}


