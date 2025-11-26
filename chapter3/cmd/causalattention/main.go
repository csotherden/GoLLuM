package main

import (
	"fmt"
	"log"
	"math"
	"math/rand"

	"GoLLuM/chapter3/pkg/attention"

	"gorgonia.org/tensor"
)

func main() {
	// 1. Setup the hardcoded data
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

	// Reuse the query and key weight matrices of the SelfAttention object
	dIn := 3
	dOut := 2
	sa := attention.NewSelfAttention(dIn, dOut, 123)

	// queries = inputs @ W_query
	queries, err := tensor.MatMul(inputs, sa.WQuery)
	if err != nil {
		log.Fatal(err)
	}

	// keys = inputs @ W_key
	keys, err := tensor.MatMul(inputs, sa.WKey)
	if err != nil {
		log.Fatal(err)
	}

	// attn_scores = queries @ keys.T
	keysT := keys.Clone().(*tensor.Dense)
	if err := keysT.T(); err != nil {
		log.Fatal(err)
	}

	attnScores, err := tensor.MatMul(queries, keysT)
	if err != nil {
		log.Fatal(err)
	}

	// attn_weights = softmax(attn_scores / scale)
	scale := float32(math.Sqrt(float64(dOut)))
	scoresScaled, err := attnScores.(*tensor.Dense).DivScalar(scale, true) // tensor / scalar
	if err != nil {
		log.Fatal(err)
	}

	attnWeights, err := attention.NaiveSoftmax(scoresScaled)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("Attention Weights (Pre-Mask):\n%v\n", attnWeights)

	// =========================================================================
	// Create Mask (Tril)
	// mask_simple = torch.tril(torch.ones(context_length, context_length))
	// =========================================================================
	contextLength := attnScores.Shape()[0] // 6
	maskSimple := tensor.New(tensor.WithShape(contextLength, contextLength), tensor.Of(tensor.Float32))

	for i := 0; i < contextLength; i++ {
		for j := 0; j < contextLength; j++ {
			if j <= i {
				maskSimple.SetAt(float32(1.0), i, j)
			} else {
				maskSimple.SetAt(float32(0.0), i, j)
			}
		}
	}

	fmt.Printf("\nMask Simple:\n%v\n", maskSimple)

	// =========================================================================
	// Apply Mask
	// masked_simple = attn_weights * mask_simple
	// =========================================================================
	maskedSimple, err := attnWeights.Mul(maskSimple)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("\nMasked Simple:\n%v\n", maskedSimple)

	// =========================================================================
	// Robust Masking (-inf)
	// mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
	// masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
	// =========================================================================

	// 1. Create Mask (Upper Triangle above diagonal)
	mask := tensor.New(tensor.WithShape(contextLength, contextLength), tensor.Of(tensor.Float32))
	for i := 0; i < contextLength; i++ {
		for j := 0; j < contextLength; j++ {
			if j > i {
				mask.SetAt(float32(1.0), i, j)
			} else {
				mask.SetAt(float32(0.0), i, j)
			}
		}
	}

	// 2. Apply Mask (-inf)
	// We work on a clone of attnScores
	maskedScores := attnScores.(*tensor.Dense).Clone().(*tensor.Dense)
	negInf := float32(math.Inf(-1))

	// Iterate and fill
	// Since we constructed the mask manually, we can just use the same loop logic or use the mask tensor values
	// Using the loop logic (j > i) is more direct than reading back the mask tensor we just made
	for i := 0; i < contextLength; i++ {
		for j := 0; j < contextLength; j++ {
			if j > i {
				maskedScores.SetAt(negInf, i, j)
			}
		}
	}

	fmt.Printf("\nMasked Scores (-inf):\n%v\n", maskedScores)

	// 3. Softmax
	// attn_weights = softmax(masked / scale)
	// We perform Row-Wise Softmax to ensure each row sums to 1.0
	scoresScaledRobust, err := maskedScores.DivScalar(scale, true)
	if err != nil {
		log.Fatal(err)
	}

	// Use our helper for row-wise softmax
	attnWeightsRobust, err := attention.RowWiseSoftmax(scoresScaledRobust)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("\nAttention Weights (Robust -inf Masking):\n%v\n", attnWeightsRobust)

	// =========================================================================
	// Dropout demonstration (analogous to torch.nn.Dropout)
	// =========================================================================

	// torch.manual_seed(123)
	r := rand.New(rand.NewSource(123))

	// dropout = torch.nn.Dropout(0.5)
	p := float32(0.5)

	// example = torch.ones(6, 6)
	example := tensor.New(tensor.WithShape(contextLength, contextLength), tensor.Of(tensor.Float32))
	for i := 0; i < contextLength; i++ {
		for j := 0; j < contextLength; j++ {
			example.SetAt(float32(1.0), i, j)
		}
	}

	// First dropout call on ones
	droppedExample, err := dropout(example, p, r)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\nDropout on ones (p=0.5):\n%v\n", droppedExample)

	// Second dropout call on attention weights (continues same RNG sequence)
	droppedAttn, err := dropout(attnWeightsRobust, p, r)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\nDropout on attention weights (p=0.5):\n%v\n", droppedAttn)
}

// dropout applies inverted dropout to a tensor: zeroing elements with prob p
// and scaling the remaining ones by 1/(1-p), similar to torch.nn.Dropout in training mode.
func dropout(x *tensor.Dense, p float32, r *rand.Rand) (*tensor.Dense, error) {
	if p <= 0 {
		return x, nil
	}
	if p >= 1 {
		// All zeros; avoid division by zero
		out := x.Clone().(*tensor.Dense)
		data := out.Data().([]float32)
		for i := range data {
			data[i] = 0
		}
		return out, nil
	}

	out := x.Clone().(*tensor.Dense)
	data := out.Data().([]float32)
	scale := float32(1.0 / (1.0 - p))

	for i := range data {
		if r.Float32() < p {
			data[i] = 0
		} else {
			data[i] *= scale
		}
	}

	return out, nil
}
