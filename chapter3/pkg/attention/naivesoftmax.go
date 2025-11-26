package attention

import (
	"math"

	"gorgonia.org/tensor"
)

// NaiveSoftmax implements softmax_naive(x) = exp(x) / sum(exp(x))
// It takes a Tensor and applies softmax over ALL elements globally.
// For 1D tensors, this is standard softmax.
// For 2D tensors, this normalizes the entire matrix to sum to 1.
func NaiveSoftmax(x *tensor.Dense) (*tensor.Dense, error) {
	// 1. Calculate exp(x)
	// We'll create a new tensor for the result to avoid modifying x in place if that's not desired.
	// Clone x first
	expX := x.Clone().(*tensor.Dense)

	// Apply Exp function element-wise
	_, err := expX.Apply(func(v float32) float32 {
		return float32(math.Exp(float64(v)))
	}, tensor.UseUnsafe())
	if err != nil {
		return nil, err
	}

	// 2. Calculate sum(exp(x))
	sumTensor, err := expX.Sum()
	if err != nil {
		return nil, err
	}
	// Extract the scalar sum
	sumVal := sumTensor.Data().(float32)

	// 3. Divide exp(x) by sum
	// DivScalar(scalar, true) -> tensor / scalar (Correct: exp / sum)
	// DivScalar(scalar, false) -> scalar / tensor (Inverted)
	out, err := expX.DivScalar(sumVal, true)
	if err != nil {
		return nil, err
	}

	return out, nil
}

// RowWiseSoftmax applies NaiveSoftmax to each row of a 2D tensor independently.
func RowWiseSoftmax(x *tensor.Dense) (*tensor.Dense, error) {
	rows, _ := x.Shape()[0], x.Shape()[1]
	cols := x.Shape()[1]
	out := tensor.New(tensor.WithShape(rows, cols), tensor.Of(tensor.Float32))

	// We iterate per row to apply softmax independently
	for i := 0; i < rows; i++ {
		// Slice row
		rowView, err := x.Slice(tensor.S(i, i+1))
		if err != nil {
			return nil, err
		}
		row := rowView.Clone().(*tensor.Dense)
		_ = row.Reshape(cols)

		// Apply NaiveSoftmax to this row
		rowSoftmax, err := NaiveSoftmax(row)
		if err != nil {
			return nil, err
		}

		// Copy back
		data := rowSoftmax.Data().([]float32)
		for j, val := range data {
			out.SetAt(val, i, j)
		}
	}
	return out, nil
}
