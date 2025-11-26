package main

import (
	"fmt"
	"log"

	"GoLLuM/chapter3/pkg/attention"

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

	// =========================================================================
	// TRANSLATION: query = inputs[1]
	// =========================================================================

	// In Python, inputs[1] returns a 1D vector of shape (3,).
	// In Gorgonia, inputs.Slice(...) preserves the rank, returning (1, 3).
	// To perform a Dot product later (which expects 1D vectors), we must Reshape it.

	// inputs.Slice returns a View with shape (1, 3)
	queryView, _ := inputs.Slice(tensor.S(1, 2))

	// Clone and Reshape to (3) to make it a Vector
	query := queryView.Clone().(*tensor.Dense)
	if err := query.Reshape(3); err != nil {
		log.Fatal(err)
	}

	fmt.Printf("Query Shape: %v\n", query.Shape()) // Should be (3)

	// =========================================================================
	// TRANSLATION: Loop for Dot Products
	// attn_scores_2[i] = torch.dot(x_i, query)
	// =========================================================================

	attnScores2 := tensor.New(tensor.WithShape(6), tensor.Of(tensor.Float32))

	for i := 0; i < 6; i++ {
		// Slice row i
		rowView, _ := inputs.Slice(tensor.S(i, i+1))
		x_i := rowView.Clone().(*tensor.Dense)
		_ = x_i.Reshape(3)

		// Perform Dot Product
		// dotResult is an interface{} holding a *tensor.Dense (Scalar Tensor)
		dotResult, err := tensor.Dot(x_i, query)
		if err != nil {
			log.Fatal(err)
		}

		// --- FIX 1: Extract the float from the Scalar Tensor ---
		// A Scalar Tensor has Data() returning a slice of length 1
		dotTensor := dotResult.(*tensor.Dense)
		dotValue := dotTensor.Data().(float32)

		// Set the raw float value into our scores tensor
		attnScores2.SetAt(dotValue, i)
	}

	fmt.Printf("Attn Scores 2:\n%v\n", attnScores2)

	// =========================================================================
	// TRANSLATION: Manual Check
	// res += inputs[0][idx] * query[idx]
	// =========================================================================

	res := float32(0.0)

	// Get the first row (inputs[0])
	row0View, err := inputs.Slice(tensor.S(0, 1))
	if err != nil {
		log.Fatal(err)
	}

	// Clone to Dense and Reshape to 1D for easy iteration
	// This avoids issues with View indexing and ensures we have a clean 1D vector
	row0 := row0View.Clone().(*tensor.Dense)
	if err := row0.Reshape(3); err != nil {
		log.Fatal(err)
	}

	// Loop 3 times (columns)
	for idx := 0; idx < 3; idx++ {
		// input[0][idx]
		// At() is the safest way to get a scalar value from a view
		valInput, err := row0.At(idx)
		if err != nil {
			log.Fatalf("row0.At(%d) failed: %v", idx, err)
		}
		valQuery, err := query.At(idx)
		if err != nil {
			log.Fatalf("query.At(%d) failed: %v", idx, err)
		}

		res += valInput.(float32) * valQuery.(float32)
	}

	fmt.Printf("Manual Dot Check (res): %f\n", res)

	// Check against tensor.Dot
	dotCheck, _ := tensor.Dot(row0, query)
	fmt.Printf("Tensor Dot Check:       %v\n", dotCheck)

	// =========================================================================
	// TRANSLATION: Normalization
	// attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
	// =========================================================================

	// 1. Calculate Sum
	// Sum(0) reduces the 0-th dimension (the only dimension here)
	sumTensor, err := attnScores2.Sum(0)
	if err != nil {
		log.Fatal(err)
	}

	// Extract the scalar sum value
	sumVal := sumTensor.Data().(float32)
	fmt.Printf("Sum: %f\n", sumVal)

	// 2. Divide vector by scalar
	// We clone attnScores2 so we don't mutate the original scores (optional but good practice)
	// --- FIX 3: Type Assert Clone() result ---
	// Clone() returns `tensor.Tensor` (interface). We need `*tensor.Dense` to use DivScalar.
	attnWeights2Tmp := attnScores2.Clone().(*tensor.Dense)

	// DivScalar(scalar, left bool)
	// left=false -> tensor / scalar
	// It returns the result tensor.
	normalized, err := attnWeights2Tmp.DivScalar(sumVal, true)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("Attention Weights: \n%v\n", normalized)

	// Verify Sum is 1.0
	finalSum, _ := normalized.Sum()
	fmt.Printf("Sum of Weights: %v\n", finalSum)

	// =========================================================================
	// TRANSLATION: Naive Softmax
	// attn_weights_2_naive = softmax_naive(attn_scores_2)
	// =========================================================================

	// We use our newly implemented NaiveSoftmax function
	attnWeights2Naive, err := attention.NaiveSoftmax(attnScores2.Clone().(*tensor.Dense))
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("\nAttention Weights (Naive Softmax): \n%v\n", attnWeights2Naive)

	naiveSum, _ := attnWeights2Naive.Sum()
	fmt.Printf("Sum of Naive Weights: %v\n", naiveSum)

	// =========================================================================
	// TRANSLATION: Gorgonia Softmax
	// Using the framework's graph-based SoftMax
	// =========================================================================

	// 1. Create a graph
	g := gorgonia.NewGraph()

	// 2. Create a Node from our scores tensor
	// We use NewTensor since we have concrete data
	scoreNode := gorgonia.NodeFromAny(g, attnScores2)

	// 3. Define the operation
	softmaxNode, err := gorgonia.SoftMax(scoreNode)
	if err != nil {
		log.Fatal(err)
	}

	// 4. Run the graph
	// We create a tape machine (VM) to execute the graph
	machine := gorgonia.NewTapeMachine(g)
	if err := machine.RunAll(); err != nil {
		log.Fatal(err)
	}

	// 5. Extract the result
	attnWeights2Gorgonia := softmaxNode.Value()
	fmt.Printf("\nAttention Weights (Gorgonia SoftMax): \n%v\n", attnWeights2Gorgonia)

	gorgoniaSum, _ := attnWeights2Gorgonia.(*tensor.Dense).Sum()
	fmt.Printf("Sum of Gorgonia Weights: %v\n", gorgoniaSum)

	// Clean up
	machine.Close()

	// =========================================================================
	// TRANSLATION: Compute Context Vector
	// context_vec_2 = sum(attn_weights_2[i] * inputs[i])
	// =========================================================================

	// 1. Initialize context vector as zeros (shape 3)
	contextVec2 := tensor.New(tensor.WithShape(3), tensor.Of(tensor.Float32))

	// Cast weights to Dense for easy access
	weightsDense := attnWeights2Gorgonia.(*tensor.Dense)

	for i := 0; i < 6; i++ {
		// Get x_i (the input token embedding)
		// We reuse the logic from earlier: Slice -> Clone -> Reshape
		rowView, _ := inputs.Slice(tensor.S(i, i+1))
		x_i := rowView.Clone().(*tensor.Dense)
		_ = x_i.Reshape(3)

		// Get the weight for this token
		weight, _ := weightsDense.At(i)
		weightVal := weight.(float32)

		// Calculate weighted vector: x_i * weight
		// MulScalar(scalar, left=false) -> tensor * scalar
		weightedXi, err := x_i.MulScalar(weightVal, false)
		if err != nil {
			log.Fatal(err)
		}

		// Add to context vector
		if _, err := contextVec2.Add(weightedXi, tensor.UseUnsafe()); err != nil {
			log.Fatal(err)
		}
	}

	fmt.Printf("\nContext Vector 2:\n%v\n", contextVec2)
}
