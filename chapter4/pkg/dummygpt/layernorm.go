package dummygpt

import (
	"fmt"
	"math"

	"gorgonia.org/tensor"
)

// DummyLayerNorm mimics a LayerNorm module: it normalizes over the last dimension
// and then applies learnable scale and shift parameters. It is used here as a
// simple, tensor-based analogue of PyTorch's nn.LayerNorm for the dummy GPT model.
type DummyLayerNorm struct {
	NormalizedShape int
	Eps             float64

	Scale []float32 // gamma
	Shift []float32 // beta
}

// NewDummyLayerNorm constructs a DummyLayerNorm with scale=1 and shift=0.
func NewDummyLayerNorm(normalizedShape int, eps float64) *DummyLayerNorm {
	scale := make([]float32, normalizedShape)
	shift := make([]float32, normalizedShape)
	for i := range scale {
		scale[i] = 1.0
	}
	// shift defaults to 0.0

	return &DummyLayerNorm{
		NormalizedShape: normalizedShape,
		Eps:             eps,
		Scale:           scale,
		Shift:           shift,
	}
}

// Forward applies layer normalization along the last dimension of x.
// It supports inputs of rank >= 1. The last dimension must match NormalizedShape.
// For a 3D tensor x with shape (batch, seqLen, embDim), it normalizes each
// (embDim)-vector independently, matching the behavior used in GPT-style models.
func (ln *DummyLayerNorm) Forward(x *tensor.Dense) (*tensor.Dense, error) {
	shape := x.Shape()
	if len(shape) == 0 {
		return x, nil
	}
	lastDim := shape[len(shape)-1]
	if lastDim != ln.NormalizedShape {
		return nil, fmt.Errorf("DummyLayerNorm.Forward: expected last dim=%d, got %d", ln.NormalizedShape, lastDim)
	}

	out := x.Clone().(*tensor.Dense)
	data := out.Data().([]float32)

	embDim := ln.NormalizedShape
	numVecs := len(data) / embDim

	for v := 0; v < numVecs; v++ {
		base := v * embDim

		// 1. Mean
		var sum float32
		for i := 0; i < embDim; i++ {
			sum += data[base+i]
		}
		mean := sum / float32(embDim)

		// 2. Variance (unbiased=False, divide by N)
		var sqSum float32
		for i := 0; i < embDim; i++ {
			diff := data[base+i] - mean
			sqSum += diff * diff
		}
		variance := sqSum / float32(embDim)

		// 3. Normalize and apply scale/shift
		denom := float32(math.Sqrt(float64(variance + float32(ln.Eps))))
		for i := 0; i < embDim; i++ {
			norm := (data[base+i] - mean) / denom
			data[base+i] = ln.Scale[i]*norm + ln.Shift[i]
		}
	}

	return out, nil
}
