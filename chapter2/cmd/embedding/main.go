package main

import (
	"GoLLuM/chapter2/pkg/embedding"
	"fmt"
	"log"

	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

func main() {
	g := gorgonia.NewGraph()

	// Configuration matching the book's small example
	vocabSize := 6
	outputDim := 3
	contextLength := 4 // max_length in the book

	// 1. Define the Layers
	// Note: We use different seeds to ensure they initialize differently
	tokenEmb := embedding.NewEmbedding(g, vocabSize, outputDim, "token_embedding", 123)
	posEmb := embedding.NewEmbedding(g, contextLength, outputDim, "pos_embedding", 999)

	// 2. Prepare Inputs
	// Token IDs: [2, 3, 5, 1]
	inputIdxData := []int{2, 3, 5, 1}
	tokenIndices := gorgonia.NewTensor(g,
		tensor.Int, 1, gorgonia.WithShape(4),
		gorgonia.WithValue(tensor.New(tensor.WithBacking(inputIdxData))),
		gorgonia.WithName("token_indices"),
	)

	// Position IDs: [0, 1, 2, 3] (Always 0 to L-1)
	posIdxData := []int{0, 1, 2, 3}
	posIndices := gorgonia.NewTensor(g,
		tensor.Int, 1, gorgonia.WithShape(4),
		gorgonia.WithValue(tensor.New(tensor.WithBacking(posIdxData))),
		gorgonia.WithName("pos_indices"),
	)

	// 3. Forward Pass
	// A. Look up the vectors
	tokVectors, err := tokenEmb.Forward(tokenIndices)
	if err != nil {
		log.Fatal(err)
	}

	posVectors, err := posEmb.Forward(posIndices)
	if err != nil {
		log.Fatal(err)
	}

	// B. Add them together
	//input_data = token_embeddings + pos_embeddings
	// Add will reuse the original tokVectors for memory efficiency so it's not valuable to inspect it after this operation.
	finalInput, err := gorgonia.Add(tokVectors, posVectors)
	if err != nil {
		log.Fatal(err)
	}

	// 4. Run
	machine := gorgonia.NewTapeMachine(g)
	if err := machine.RunAll(); err != nil {
		log.Fatal(err)
	}

	fmt.Printf("Final Input (Token + Pos):\n%v\n", finalInput.Value())
}
