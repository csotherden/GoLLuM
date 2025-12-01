package dummygpt

import (
	"fmt"

	"GoLLuM/chapter2/pkg/embedding"

	"gorgonia.org/tensor"
)

// DummyDeepNeuralNet is a simple multi-layer perceptron with optional
// residual (shortcut) connections between layers. It corresponds to the
// Python example that stacks Linear+GELU layers and optionally adds
// shortcuts when input and output shapes match.
type DummyDeepNeuralNet struct {
	useShortcut bool
	layers      []*dummyMLPLayer
}

type dummyMLPLayer struct {
	inDim  int
	outDim int
	W      *tensor.Dense
	B      []float32
	Act    *GELU
}

// NewDummyDeepNeuralNet constructs a DummyDeepNeuralNet given explicit
// layer sizes and a shortcut flag.
//
// layerSizes: [d0, d1, d2, ..., dn] where each consecutive pair defines
//
//	a Linear(d_i -> d_{i+1}) + GELU layer.
//
// useShortcut: if true, adds residual connections whenever input and
//
//	output shapes of a layer match.
func NewDummyDeepNeuralNet(layerSizes []int, useShortcut bool, seed int64) *DummyDeepNeuralNet {
	if len(layerSizes) < 2 {
		panic("NewDummyDeepNeuralNet: need at least 2 layer sizes")
	}

	const initStd = 0.02

	layers := make([]*dummyMLPLayer, len(layerSizes)-1)
	for i := 0; i < len(layerSizes)-1; i++ {
		inDim := layerSizes[i]
		outDim := layerSizes[i+1]

		wData := embedding.SeededGaussian(0.0, initStd, seed+int64(i))(tensor.Float32, inDim, outDim).([]float32)
		w := tensor.New(
			tensor.WithShape(inDim, outDim),
			tensor.WithBacking(wData),
		)
		b := make([]float32, outDim)

		layers[i] = &dummyMLPLayer{
			inDim:  inDim,
			outDim: outDim,
			W:      w,
			B:      b,
			Act:    NewGELU(),
		}
	}

	return &DummyDeepNeuralNet{
		useShortcut: useShortcut,
		layers:      layers,
	}
}

// Forward applies the stacked Linear+GELU layers with optional shortcuts.
// It normalizes shapes to 2D (N, D) by flattening all leading dimensions
// into N and treating the last dimension as the feature dimension. After
// processing, it reshapes back to the original leading dimensions with
// the possibly updated last dimension.
func (nn *DummyDeepNeuralNet) Forward(x *tensor.Dense) (*tensor.Dense, error) {
	shape := x.Shape()
	if len(shape) == 0 {
		return x, nil
	}
	lastDim := shape[len(shape)-1]
	if lastDim != nn.layers[0].inDim {
		return nil, fmt.Errorf("DummyDeepNeuralNet.Forward: expected last dim=%d, got %d", nn.layers[0].inDim, lastDim)
	}

	// Flatten leading dimensions into N
	N := 1
	for i := 0; i < len(shape)-1; i++ {
		N *= shape[i]
	}

	cur := x.Clone().(*tensor.Dense)
	if err := cur.Reshape(N, lastDim); err != nil {
		return nil, err
	}
	curData := cur.Data().([]float32)
	curDim := lastDim

	for _, layer := range nn.layers {
		// Linear: cur (N, curDim) @ W (curDim, outDim) -> (N, outDim)
		h, err := tensor.MatMul(cur, layer.W)
		if err != nil {
			return nil, err
		}
		hDense := h.(*tensor.Dense)
		hData := hDense.Data().([]float32)

		// Add bias
		for i := 0; i < N; i++ {
			rowBase := i * layer.outDim
			for j := 0; j < layer.outDim; j++ {
				hData[rowBase+j] += layer.B[j]
			}
		}

		// Activation
		hAct, err := layer.Act.Forward(hDense)
		if err != nil {
			return nil, err
		}
		hActData := hAct.Data().([]float32)

		// Optional shortcut/residual if shapes match
		if nn.useShortcut && layer.inDim == layer.outDim && curDim == layer.outDim {
			for i := range hActData {
				hActData[i] += curData[i]
			}
		}

		// Prepare for next layer
		cur = hAct
		curData = hActData
		curDim = layer.outDim
	}

	// Reshape back to original leading dimensions with updated last dim
	outShape := make([]int, len(shape))
	copy(outShape, shape)
	outShape[len(outShape)-1] = curDim
	if err := cur.Reshape(outShape...); err != nil {
		return nil, err
	}
	return cur, nil
}
