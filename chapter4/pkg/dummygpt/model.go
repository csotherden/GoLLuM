package dummygpt

import (
	"fmt"
	"math/rand"

	"GoLLuM/chapter2/pkg/embedding"

	"gorgonia.org/tensor"
)

// DummyGPTModel is a minimal GPT-style model used in the book to introduce
// the overall architecture before implementing full Transformer blocks.
// It mirrors the Python DummyGPTModel: token + position embeddings, dropout,
// a stack of (dummy) Transformer blocks, final LayerNorm, and an output head.
type DummyGPTModel struct {
	cfg Config

	// Embeddings
	tokEmb *tensor.Dense // (vocabSize, embDim)
	posEmb *tensor.Dense // (contextLength, embDim)

	// Dropout
	dropRate float64
	rng      *rand.Rand

	// Transformer blocks
	trfBlocks []*DummyTransformerBlock

	// Final norm
	finalNorm *DummyLayerNorm

	// Output head: projects hidden states to vocabulary logits
	outHead *tensor.Dense // (embDim, vocabSize)
}

// NewDummyGPTModel constructs a DummyGPTModel with randomly initialized
// embeddings and output head. It uses a fixed seed for reproducibility.
func NewDummyGPTModel(cfg Config, seed int64) *DummyGPTModel {
	r := rand.New(rand.NewSource(seed))

	// Use SeededGaussian for consistency with earlier chapters and to mimic
	// PyTorch-style small, zero-mean initializations.
	const initStd = 0.02

	// Token embeddings: (vocabSize, embDim)
	tokData := embedding.SeededGaussian(0.0, initStd, seed)(tensor.Float32, cfg.VocabSize, cfg.EmbDim).([]float32)
	tokEmb := tensor.New(
		tensor.WithShape(cfg.VocabSize, cfg.EmbDim),
		tensor.WithBacking(tokData),
	)

	// Position embeddings: (contextLength, embDim)
	posData := embedding.SeededGaussian(0.0, initStd, seed+1)(tensor.Float32, cfg.ContextLength, cfg.EmbDim).([]float32)
	posEmb := tensor.New(
		tensor.WithShape(cfg.ContextLength, cfg.EmbDim),
		tensor.WithBacking(posData),
	)

	// Output head: (embDim, vocabSize)
	outData := embedding.SeededGaussian(0.0, initStd, seed+2)(tensor.Float32, cfg.EmbDim, cfg.VocabSize).([]float32)
	outHead := tensor.New(
		tensor.WithShape(cfg.EmbDim, cfg.VocabSize),
		tensor.WithBacking(outData),
	)

	// Transformer blocks
	blocks := make([]*DummyTransformerBlock, cfg.NumLayers)
	for i := 0; i < cfg.NumLayers; i++ {
		blocks[i] = NewDummyTransformerBlock(cfg, seed+int64(i)+100)
	}

	return &DummyGPTModel{
		cfg:       cfg,
		tokEmb:    tokEmb,
		posEmb:    posEmb,
		dropRate:  cfg.DropRate,
		rng:       r,
		trfBlocks: blocks,
		finalNorm: NewDummyLayerNorm(cfg.EmbDim, 1e-5),
		outHead:   outHead,
	}
}

// Forward runs a forward pass of the DummyGPTModel.
// inIdx is expected to be a 2D tensor of integer token indices
// with shape (batchSize, seqLen).
//
// Returns logits of shape (batchSize, seqLen, vocabSize).
func (m *DummyGPTModel) Forward(inIdx *tensor.Dense) (*tensor.Dense, error) {
	shape := inIdx.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("DummyGPTModel.Forward: expected rank-2 input, got shape %v", shape)
	}
	batchSize, seqLen := shape[0], shape[1]
	if seqLen > m.cfg.ContextLength {
		return nil, fmt.Errorf("DummyGPTModel.Forward: seqLen %d exceeds ContextLength %d", seqLen, m.cfg.ContextLength)
	}

	// 1. Token embeddings: look up rows from tokEmb
	embDim := m.cfg.EmbDim
	tokData := m.tokEmb.Data().([]float32)
	posData := m.posEmb.Data().([]float32)

	// Allocate (batchSize, seqLen, embDim)
	xData := make([]float32, batchSize*seqLen*embDim)

	for b := 0; b < batchSize; b++ {
		for t := 0; t < seqLen; t++ {
			// Read token index
			idxVal, err := inIdx.At(b, t)
			if err != nil {
				return nil, err
			}

			var tokenIdx int
			switch v := idxVal.(type) {
			case int:
				tokenIdx = v
			case int32:
				tokenIdx = int(v)
			case int64:
				tokenIdx = int(v)
			default:
				return nil, fmt.Errorf("DummyGPTModel.Forward: expected integer token indices, got %T", idxVal)
			}
			if tokenIdx < 0 || tokenIdx >= m.cfg.VocabSize {
				return nil, fmt.Errorf("DummyGPTModel.Forward: token index %d out of range [0, %d)", tokenIdx, m.cfg.VocabSize)
			}

			dstBase := (b*seqLen + t) * embDim
			srcBaseTok := tokenIdx * embDim
			srcBasePos := t * embDim

			// tok_embeds + pos_embeds
			for e := 0; e < embDim; e++ {
				xData[dstBase+e] = tokData[srcBaseTok+e] + posData[srcBasePos+e]
			}
		}
	}

	// 2. Dropout on embeddings (inverted dropout)
	if m.dropRate > 0 {
		m.applyDropout(xData)
	}

	// Wrap xData in a tensor for downstream blocks
	xTensor := tensor.New(
		tensor.WithShape(batchSize, seqLen, embDim),
		tensor.WithBacking(xData),
	)

	var err error

	// 3. Transformer blocks (attention + feed-forward with residuals)
	for _, blk := range m.trfBlocks {
		xTensor, err = blk.Forward(xTensor)
		if err != nil {
			return nil, err
		}
	}

	// 4. Final normalization (real layer norm on last dimension)
	normX, err := m.finalNorm.Forward(xTensor)
	if err != nil {
		return nil, err
	}
	xData = normX.Data().([]float32)

	// 5. Output head: linear projection to vocabulary logits
	vocabSize := m.cfg.VocabSize
	outHeadData := m.outHead.Data().([]float32) // (embDim, vocabSize) row-major

	logitsData := make([]float32, batchSize*seqLen*vocabSize)

	for b := 0; b < batchSize; b++ {
		for t := 0; t < seqLen; t++ {
			inBase := (b*seqLen + t) * embDim
			outBase := (b*seqLen + t) * vocabSize

			// For each vocab item, compute dot(x, W[:, v])
			for v := 0; v < vocabSize; v++ {
				sum := float32(0.0)
				for e := 0; e < embDim; e++ {
					w := outHeadData[e*vocabSize+v]
					sum += xData[inBase+e] * w
				}
				logitsData[outBase+v] = sum
			}
		}
	}

	logits := tensor.New(
		tensor.WithShape(batchSize, seqLen, vocabSize),
		tensor.WithBacking(logitsData),
	)
	return logits, nil
}

// applyDropout applies inverted dropout to x in-place over the entire slice.
func (m *DummyGPTModel) applyDropout(x []float32) {
	p := m.dropRate
	if p <= 0 {
		return
	}
	if p >= 1 {
		for i := range x {
			x[i] = 0
		}
		return
	}
	scale := float32(1.0 / (1.0 - p))
	for i := range x {
		if m.rng.Float64() < p {
			x[i] = 0
		} else {
			x[i] *= scale
		}
	}
}
