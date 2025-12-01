package dummygpt

import (
	"fmt"
	"math"

	"GoLLuM/chapter2/pkg/embedding"

	"gorgonia.org/tensor"
)

// GELU implements the Gaussian Error Linear Unit activation used in many GPT-style models.
// This matches the common tanh-based approximation:
// 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3) ))
type GELU struct{}

// NewGELU constructs a GELU activation module.
func NewGELU() *GELU {
	return &GELU{}
}

// Forward applies GELU element-wise to the input tensor.
func (g *GELU) Forward(x *tensor.Dense) (*tensor.Dense, error) {
	out := x.Clone().(*tensor.Dense)
	data := out.Data().([]float32)

	coeff := float32(math.Sqrt(2.0 / math.Pi))

	for i, v := range data {
		// 0.5 * x * (1 + tanh(coeff * (x + 0.044715 * x^3)))
		xv := v
		x3 := xv * xv * xv
		inner := coeff * (xv + 0.044715*x3)
		t := float32(math.Tanh(float64(inner)))
		data[i] = 0.5 * xv * (1.0 + t)
	}

	return out, nil
}

// FeedForward is a position-wise MLP used inside Transformer blocks.
// It corresponds to:
//
//	Linear(embDim -> 4*embDim) -> GELU -> Linear(4*embDim -> embDim)
type FeedForward struct {
	DIn    int
	Hidden int
	DOut   int

	W1 *tensor.Dense // (DIn, Hidden)
	B1 []float32     // (Hidden)
	W2 *tensor.Dense // (Hidden, DOut)
	B2 []float32     // (DOut)

	Act *GELU
}

// NewFeedForward constructs a FeedForward MLP from the model Config.
// We use SeededGaussian for weight initialization to be consistent with the rest of the model.
func NewFeedForward(cfg Config, seed int64) *FeedForward {
	dIn := cfg.EmbDim
	dOut := cfg.EmbDim
	hidden := 4 * cfg.EmbDim

	const initStd = 0.02

	// W1: (dIn, hidden)
	w1Data := embedding.SeededGaussian(0.0, initStd, seed)(tensor.Float32, dIn, hidden).([]float32)
	w1 := tensor.New(
		tensor.WithShape(dIn, hidden),
		tensor.WithBacking(w1Data),
	)
	// B1: zeros
	b1 := make([]float32, hidden)

	// W2: (hidden, dOut)
	w2Data := embedding.SeededGaussian(0.0, initStd, seed+1)(tensor.Float32, hidden, dOut).([]float32)
	w2 := tensor.New(
		tensor.WithShape(hidden, dOut),
		tensor.WithBacking(w2Data),
	)
	// B2: zeros
	b2 := make([]float32, dOut)

	return &FeedForward{
		DIn:    dIn,
		Hidden: hidden,
		DOut:   dOut,
		W1:     w1,
		B1:     b1,
		W2:     w2,
		B2:     b2,
		Act:    NewGELU(),
	}
}

// Forward applies the feed-forward MLP to x.
// x is expected to have shape (batch, seqLen, embDim).
// The result has the same shape.
func (ff *FeedForward) Forward(x *tensor.Dense) (*tensor.Dense, error) {
	shape := x.Shape()
	if len(shape) != 3 {
		return nil, fmt.Errorf("FeedForward.Forward: expected rank-3 input, got shape %v", shape)
	}
	batch, seqLen, dIn := shape[0], shape[1], shape[2]
	if dIn != ff.DIn {
		return nil, fmt.Errorf("FeedForward.Forward: expected d_in=%d, got %d", ff.DIn, dIn)
	}

	// Flatten (batch, seqLen, dIn) -> (N, dIn)
	n := batch * seqLen
	xFlat := x.Clone().(*tensor.Dense)
	if err := xFlat.Reshape(n, dIn); err != nil {
		return nil, err
	}

	// First linear: xFlat @ W1 -> (N, Hidden)
	h1, err := tensor.MatMul(xFlat, ff.W1)
	if err != nil {
		return nil, err
	}
	h1Dense := h1.(*tensor.Dense)
	h1Data := h1Dense.Data().([]float32)

	// Add bias B1
	for i := 0; i < n; i++ {
		rowBase := i * ff.Hidden
		for j := 0; j < ff.Hidden; j++ {
			h1Data[rowBase+j] += ff.B1[j]
		}
	}

	// GELU activation
	h1Act, err := ff.Act.Forward(h1Dense)
	if err != nil {
		return nil, err
	}

	// Second linear: h1Act @ W2 -> (N, DOut)
	h2, err := tensor.MatMul(h1Act, ff.W2)
	if err != nil {
		return nil, err
	}
	h2Dense := h2.(*tensor.Dense)
	h2Data := h2Dense.Data().([]float32)

	// Add bias B2
	for i := 0; i < n; i++ {
		rowBase := i * ff.DOut
		for j := 0; j < ff.DOut; j++ {
			h2Data[rowBase+j] += ff.B2[j]
		}
	}

	// Reshape back to (batch, seqLen, dOut)
	if err := h2Dense.Reshape(batch, seqLen, ff.DOut); err != nil {
		return nil, err
	}

	return h2Dense, nil
}
