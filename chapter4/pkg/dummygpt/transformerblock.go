package dummygpt

import (
	"math/rand"

	"GoLLuM/chapter3/pkg/attention"

	"gorgonia.org/tensor"
)

// DummyTransformerBlock is a simple Transformer-style block that combines:
// - Multi-head causal self-attention
// - Feed-forward MLP
// - Pre-layer normalization and residual (shortcut) connections
//
// It mirrors the Python example:
//
//	x = x + Dropout(att(LayerNorm(x)))
//	x = x + Dropout(ff(LayerNorm(x)))
type DummyTransformerBlock struct {
	att        *attention.MultiHeadAttention
	ff         *FeedForward
	norm1      *DummyLayerNorm
	norm2      *DummyLayerNorm
	dropProb   float32
	dropoutRNG *rand.Rand
}

// NewDummyTransformerBlock constructs a DummyTransformerBlock from the model Config.
func NewDummyTransformerBlock(cfg Config, seed int64) *DummyTransformerBlock {
	return &DummyTransformerBlock{
		att:        attention.NewMultiHeadAttention(cfg.EmbDim, cfg.EmbDim, cfg.ContextLength, float32(cfg.DropRate), cfg.NumHeads, seed),
		ff:         NewFeedForward(cfg, seed+1),
		norm1:      NewDummyLayerNorm(cfg.EmbDim, 1e-5),
		norm2:      NewDummyLayerNorm(cfg.EmbDim, 1e-5),
		dropProb:   float32(cfg.DropRate),
		dropoutRNG: rand.New(rand.NewSource(seed + 2)),
	}
}

// Forward applies:
// 1) x = x + Dropout( att( LayerNorm(x) ) )
// 2) x = x + Dropout( ff( LayerNorm(x) ) )
//
// x is expected to have shape (batch, numTokens, embDim).
func (b *DummyTransformerBlock) Forward(x *tensor.Dense) (*tensor.Dense, error) {
	// Attention sub-block with residual
	shortcut := x.Clone().(*tensor.Dense)

	n1, err := b.norm1.Forward(x)
	if err != nil {
		return nil, err
	}

	attOut, err := b.att.Forward(n1)
	if err != nil {
		return nil, err
	}

	if b.dropProb > 0 {
		if err := b.applyDropoutTensor(attOut); err != nil {
			return nil, err
		}
	}

	// x = attOut + shortcut
	xData := attOut.Data().([]float32)
	shortData := shortcut.Data().([]float32)
	for i := range xData {
		xData[i] += shortData[i]
	}

	// Feed-forward sub-block with residual
	shortcut2 := attOut.Clone().(*tensor.Dense)

	n2, err := b.norm2.Forward(attOut)
	if err != nil {
		return nil, err
	}

	ffOut, err := b.ff.Forward(n2)
	if err != nil {
		return nil, err
	}

	if b.dropProb > 0 {
		if err := b.applyDropoutTensor(ffOut); err != nil {
			return nil, err
		}
	}

	outData := ffOut.Data().([]float32)
	short2Data := shortcut2.Data().([]float32)
	for i := range outData {
		outData[i] += short2Data[i]
	}

	return ffOut, nil
}

// applyDropoutTensor applies inverted dropout to all elements of x in-place.
func (b *DummyTransformerBlock) applyDropoutTensor(x *tensor.Dense) error {
	p := b.dropProb
	if p <= 0 {
		return nil
	}
	if p >= 1 {
		data := x.Data().([]float32)
		for i := range data {
			data[i] = 0
		}
		return nil
	}

	scale := float32(1.0 / (1.0 - p))
	data := x.Data().([]float32)
	for i := range data {
		if b.dropoutRNG.Float32() < p {
			data[i] = 0
		} else {
			data[i] *= scale
		}
	}
	return nil
}
