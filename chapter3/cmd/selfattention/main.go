package main

import (
	"fmt"
	"log"

	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

func main() {
	// 1. Setup the hardcoded data
	// PyTorch defaults to float32 for tensors usually, but let's be explicit.
	data := []float32{
		0.43, 0.15, 0.89, // Your    (x^1)
		0.55, 0.87, 0.66, // journey (x^2)
		0.57, 0.85, 0.64, // starts  (x^3)
		0.22, 0.58, 0.33, // with    (x^4)
		0.77, 0.25, 0.10, // one     (x^5)
		0.05, 0.80, 0.55, // step    (x^6)
	}

	// Create inputs tensor shape (6, 3)
	inputs := tensor.New(
		tensor.WithShape(6, 3),
		tensor.WithBacking(data),
	)

	fmt.Printf("Inputs Shape: %v\n", inputs.Shape())

	// =========================================================================
	// 1. Compute Attention Scores
	// attn_scores = inputs @ inputs.T
	// =========================================================================

	// Transpose inputs to get (3, 6)
	// T() is an in-place operation returning error, so we must clone first to preserve original inputs
	inputsT := inputs.Clone().(*tensor.Dense)
	if err := inputsT.T(); err != nil {
		log.Fatal(err)
	}

	// Matrix Multiplication: (6, 3) @ (3, 6) -> (6, 6)
	// tensor.MatMul calculates the dot product of two matrices
	attnScores, err := tensor.MatMul(inputs, inputsT)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("\nAttention Scores:\n%v\n", attnScores)

	// =========================================================================
	// 2. Compute Attention Weights (Softmax)
	// attn_weights = torch.softmax(attn_scores, dim=-1)
	// =========================================================================

	// We use Gorgonia for the Softmax operation
	g := gorgonia.NewGraph()
	scoreNode := gorgonia.NodeFromAny(g, attnScores)

	// Gorgonia's SoftMax typically applies along the last dimension (rows) for 2D tensors
	// equivalent to dim=-1 in PyTorch
	softmaxNode, err := gorgonia.SoftMax(scoreNode)
	if err != nil {
		log.Fatal(err)
	}

	// Run the graph
	machine := gorgonia.NewTapeMachine(g)
	if err := machine.RunAll(); err != nil {
		log.Fatal(err)
	}

	attnWeights := softmaxNode.Value().(*tensor.Dense)
	machine.Close()

	fmt.Printf("\nAttention Weights:\n%v\n", attnWeights)

	// =========================================================================
	// 3. Verify Sums
	// Check that rows sum to 1.0
	// =========================================================================

	// Sum along axis 1 (rows) -> Result shape (6)
	rowSums, err := attnWeights.Sum(1)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("\nRow Sums (Should be all 1.0):\n%v\n", rowSums)

	// Specific check for Row 2 (index 1)
	row2Sum, _ := rowSums.At(1)
	fmt.Printf("Row 2 Sum: %v\n", row2Sum)

	// =========================================================================
	// 4. Compute Context Vectors
	// all_context_vecs = attn_weights @ inputs
	// =========================================================================

	// Matrix Multiplication: (6, 6) @ (6, 3) -> (6, 3)
	allContextVecs, err := tensor.MatMul(attnWeights, inputs)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("\nAll Context Vectors:\n%v\n", allContextVecs)
}
