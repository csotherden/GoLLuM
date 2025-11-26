package main

import (
	"fmt"
	"log"
	"math"

	"GoLLuM/chapter3/pkg/attention"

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
	// Setup Parameters
	// =========================================================================
	// x_2 = inputs[1] # second input element
	rowView, _ := inputs.Slice(tensor.S(1, 2))
	x_2 := rowView.Clone().(*tensor.Dense)
	_ = x_2.Reshape(3) // (3)

	d_in := inputs.Shape()[1] // 3
	d_out := 2

	fmt.Printf("d_in: %d, d_out: %d\n", d_in, d_out)

	// torch.manual_seed(123)
	// W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
	// W_key   = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
	// W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

	// We use our SeededUniform helper to generate weights matching torch.rand (Uniform[0,1))
	// We use distinct seeds to ensure deterministic behavior across runs for this Go program.
	wQueryData := attention.SeededUniform(0.0, 1.0, 123)(tensor.Float32, d_in, d_out).([]float32)
	wKeyData := attention.SeededUniform(0.0, 1.0, 124)(tensor.Float32, d_in, d_out).([]float32)
	wValueData := attention.SeededUniform(0.0, 1.0, 125)(tensor.Float32, d_in, d_out).([]float32)

	W_query := tensor.New(tensor.WithShape(d_in, d_out), tensor.WithBacking(wQueryData))
	W_key := tensor.New(tensor.WithShape(d_in, d_out), tensor.WithBacking(wKeyData))
	W_value := tensor.New(tensor.WithShape(d_in, d_out), tensor.WithBacking(wValueData))

	// =========================================================================
	// Compute Projections for x_2
	// query_2 = x_2 @ W_query
	// key_2   = x_2 @ W_key
	// value_2 = x_2 @ W_value
	// =========================================================================

	// Note: x_2 is (3). W_query is (3, 2).
	// Tensor dot: (3) dot (3, 2) -> (2)
	query_2, err := tensor.Dot(x_2, W_query)
	if err != nil {
		log.Fatal(err)
	}
	key_2, err := tensor.Dot(x_2, W_key)
	if err != nil {
		log.Fatal(err)
	}
	value_2, err := tensor.Dot(x_2, W_value)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("query_2:\n%v\n", query_2)
	fmt.Printf("key_2:\n%v\n", key_2)
	fmt.Printf("value_2:\n%v\n", value_2)

	// =========================================================================
	// Compute Projections for all inputs
	// keys = inputs @ W_key
	// values = inputs @ W_value
	// =========================================================================

	// (6, 3) @ (3, 2) -> (6, 2)
	keys, err := tensor.MatMul(inputs, W_key)
	if err != nil {
		log.Fatal(err)
	}
	values, err := tensor.MatMul(inputs, W_value)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("keys.shape: %v\n", keys.Shape())
	fmt.Printf("values.shape: %v\n", values.Shape())

	// =========================================================================
	// Compute Attention Score for x_2 with itself
	// keys_2 = keys[1]
	// attn_score_22 = query_2.dot(keys_2)
	// =========================================================================

	keysRow1, _ := keys.Slice(tensor.S(1, 2))
	keys_2 := keysRow1.Clone().(*tensor.Dense)
	_ = keys_2.Reshape(2) // (2)

	attn_score_22, err := tensor.Dot(query_2, keys_2)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("attn_score_22: %v\n", attn_score_22)

	// =========================================================================
	// Compute All Attention Scores for query_2
	// attn_scores_2 = query_2 @ keys.T
	// =========================================================================

	// query_2 is (2). keys is (6, 2). keys.T is (2, 6).
	// (2) dot (2, 6) -> (6) (vector-matrix multiplication)
	// Or more strictly for MatMul: (1, 2) @ (2, 6) -> (1, 6)
	// tensor.Dot usually handles vector-matrix.
	// Let's try dotting query_2 (vector) with keys (matrix)? No.
	// We want query_2 (1, 2) @ keys.T (2, 6).

	// Transpose keys
	keysT := keys.Clone().(*tensor.Dense)
	if err := keysT.T(); err != nil {
		log.Fatal(err)
	}

	// We need to reshape query_2 to (1, 2) to behave like a row vector for MatMul if Dot doesn't handle it
	// But let's try simple Dot first if supported, or Reshape.
	// PyTorch `query_2 @ keys.T` automatically broadcasts.
	// In Gorgonia tensor, we might need explicit shapes.
	q2Mat := query_2.(*tensor.Dense).Clone().(*tensor.Dense)
	_ = q2Mat.Reshape(1, 2)

	attn_scores_2, err := tensor.MatMul(q2Mat, keysT)
	if err != nil {
		log.Fatal(err)
	}
	// Result is (1, 6). Let's flatten to (6) for easier printing/softmax
	_ = attn_scores_2.Reshape(6)

	fmt.Printf("attn_scores_2:\n%v\n", attn_scores_2)

	// =========================================================================
	// Compute Attention Weights with Scaling
	// d_k = keys.shape[1]
	// attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
	// =========================================================================

	d_k := keys.Shape()[1] // 2
	scale := float32(math.Sqrt(float64(d_k)))

	// Normalize scores: scores / scale
	// DivScalar(scalar, true) -> tensor / scalar
	scoresScaled, err := attn_scores_2.(*tensor.Dense).DivScalar(scale, true)
	if err != nil {
		log.Fatal(err)
	}

	// Softmax
	// We reuse our NaiveSoftmax for simplicity as we are in `tensor` land
	// (Gorgonia Softmax requires graph overhead)
	attn_weights_2, err := attention.NaiveSoftmax(scoresScaled)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("attn_weights_2:\n%v\n", attn_weights_2)

	// =========================================================================
	// Compute Context Vector
	// context_vec_2 = attn_weights_2 @ values
	// =========================================================================

	// weights: (6). values: (6, 2).
	// We want weighted sum.
	// (1, 6) @ (6, 2) -> (1, 2)
	wMat := attn_weights_2.Clone().(*tensor.Dense)
	_ = wMat.Reshape(1, 6)

	context_vec_2, err := tensor.MatMul(wMat, values)
	if err != nil {
		log.Fatal(err)
	}
	// Reshape back to vector (2)
	_ = context_vec_2.Reshape(2)

	fmt.Printf("context_vec_2:\n%v\n", context_vec_2)
}
