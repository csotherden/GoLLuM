package attention

import (
	"fmt"
	"math"
	"math/rand"

	"GoLLuM/chapter2/pkg/embedding"

	"gorgonia.org/tensor"
)

// MultiHeadAttention implements a standard multi-head causal self-attention layer
// using a single set of projection matrices (weight splitting).
//
// Shapes:
//   - Input x:  (batch, num_tokens, d_in)
//   - Output:   (batch, num_tokens, d_out)
//   - d_out must be divisible by num_heads; head_dim = d_out / num_heads
type MultiHeadAttention struct {
	WQuery  *tensor.Dense
	WKey    *tensor.Dense
	WValue  *tensor.Dense
	WOutProj *tensor.Dense

	DIn           int
	DOut          int
	NumHeads      int
	HeadDim       int
	ContextLength int

	DropoutProb float32
	rng         *rand.Rand

	// Mask is an upper-triangular matrix with ones above the main diagonal (j > i),
	// of shape (contextLength, contextLength).
	mask *tensor.Dense
}

// NewMultiHeadAttention creates a new MultiHeadAttention layer with initialized weights and mask.
// dIn: input embedding size
// dOut: output embedding size (must be divisible by numHeads)
// contextLength: maximum supported context length (sequence length)
// dropout: dropout probability (0.0 disables dropout)
// numHeads: number of attention heads
// seed: random seed for weight initialization and dropout RNG
func NewMultiHeadAttention(dIn, dOut, contextLength int, dropout float32, numHeads int, seed int64) *MultiHeadAttention {
	if dOut%numHeads != 0 {
		panic(fmt.Sprintf("MultiHeadAttention: d_out (%d) must be divisible by num_heads (%d)", dOut, numHeads))
	}
	headDim := dOut / numHeads

	// Initialize weights with small zero-mean Gaussian, similar in spirit to
	// PyTorch's default linear/embedding initializations.
	const initStd = 0.02

	wQueryData := embedding.SeededGaussian(0.0, initStd, seed)(tensor.Float32, dIn, dOut).([]float32)
	wKeyData := embedding.SeededGaussian(0.0, initStd, seed+1)(tensor.Float32, dIn, dOut).([]float32)
	wValueData := embedding.SeededGaussian(0.0, initStd, seed+2)(tensor.Float32, dIn, dOut).([]float32)
	wOutProjData := embedding.SeededGaussian(0.0, initStd, seed+3)(tensor.Float32, dOut, dOut).([]float32)

	// Create causal mask (upper triangular above diagonal)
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

	return &MultiHeadAttention{
		WQuery:   tensor.New(tensor.WithShape(dIn, dOut), tensor.WithBacking(wQueryData)),
		WKey:     tensor.New(tensor.WithShape(dIn, dOut), tensor.WithBacking(wKeyData)),
		WValue:   tensor.New(tensor.WithShape(dIn, dOut), tensor.WithBacking(wValueData)),
		WOutProj: tensor.New(tensor.WithShape(dOut, dOut), tensor.WithBacking(wOutProjData)),
		DIn:      dIn,
		DOut:     dOut,
		NumHeads: numHeads,
		HeadDim:  headDim,

		ContextLength: contextLength,
		DropoutProb:   dropout,
		rng:           rand.New(rand.NewSource(seed)),
		mask:          mask,
	}
}

// Forward performs multi-head causal self-attention over a batched input.
// x is expected to have shape (batch, num_tokens, d_in).
// Returns a tensor of shape (batch, num_tokens, d_out).
func (m *MultiHeadAttention) Forward(x *tensor.Dense) (*tensor.Dense, error) {
	shape := x.Shape()
	if len(shape) != 3 {
		return nil, fmt.Errorf("MultiHeadAttention: expected input rank 3, got %v", shape)
	}
	batch, numTokens, dIn := shape[0], shape[1], shape[2]
	if dIn != m.DIn {
		return nil, fmt.Errorf("MultiHeadAttention: expected d_in=%d, got %d", m.DIn, dIn)
	}
	if numTokens > m.ContextLength {
		return nil, fmt.Errorf("MultiHeadAttention: num_tokens=%d exceeds context_length=%d", numTokens, m.ContextLength)
	}

	outData := make([]float32, batch*numTokens*m.DOut)
	negInf := float32(math.Inf(-1))

	for b := 0; b < batch; b++ {
		// Slice batch element: shape (1, numTokens, dIn)
		batchView, err := x.Slice(tensor.S(b, b+1))
		if err != nil {
			return nil, err
		}
		// Reshape to (numTokens, dIn)
		batchX := batchView.Clone().(*tensor.Dense)
		if err := batchX.Reshape(numTokens, dIn); err != nil {
			return nil, err
		}

		// 1. Compute combined Queries, Keys, Values: (numTokens, dOut)
		queriesAll, err := tensor.MatMul(batchX, m.WQuery)
		if err != nil {
			return nil, err
		}
		keysAll, err := tensor.MatMul(batchX, m.WKey)
		if err != nil {
			return nil, err
		}
		valuesAll, err := tensor.MatMul(batchX, m.WValue)
		if err != nil {
			return nil, err
		}

		qAllData := queriesAll.(*tensor.Dense).Data().([]float32)
		kAllData := keysAll.(*tensor.Dense).Data().([]float32)
		vAllData := valuesAll.(*tensor.Dense).Data().([]float32)

		// Prepare per-batch context (numTokens, dOut) by concatenating head outputs
		contextCatData := make([]float32, numTokens*m.DOut)

		scale := float32(math.Sqrt(float64(m.HeadDim)))

		for h := 0; h < m.NumHeads; h++ {
			colStart := h * m.HeadDim
			colEnd := colStart + m.HeadDim

			// Slice per-head projections: shape (numTokens, headDim)
			qHeadData := make([]float32, numTokens*m.HeadDim)
			kHeadData := make([]float32, numTokens*m.HeadDim)
			vHeadData := make([]float32, numTokens*m.HeadDim)

			for t := 0; t < numTokens; t++ {
				baseAll := t * m.DOut
				baseHead := t * m.HeadDim
				copy(qHeadData[baseHead:baseHead+m.HeadDim], qAllData[baseAll+colStart:baseAll+colEnd])
				copy(kHeadData[baseHead:baseHead+m.HeadDim], kAllData[baseAll+colStart:baseAll+colEnd])
				copy(vHeadData[baseHead:baseHead+m.HeadDim], vAllData[baseAll+colStart:baseAll+colEnd])
			}

			qHead := tensor.New(tensor.WithShape(numTokens, m.HeadDim), tensor.WithBacking(qHeadData))
			kHead := tensor.New(tensor.WithShape(numTokens, m.HeadDim), tensor.WithBacking(kHeadData))
			vHead := tensor.New(tensor.WithShape(numTokens, m.HeadDim), tensor.WithBacking(vHeadData))

			// 2. Attention scores for this head: Q_h @ K_h^T -> (numTokens, numTokens)
			kHeadT := kHead.Clone().(*tensor.Dense)
			if err := kHeadT.T(); err != nil {
				return nil, err
			}
			attnScores, err := tensor.MatMul(qHead, kHeadT)
			if err != nil {
				return nil, err
			}
			scoresDense := attnScores.(*tensor.Dense)

			// 3. Apply causal mask: set future positions to -Inf
			for i := 0; i < numTokens; i++ {
				for j := 0; j < numTokens; j++ {
					mval, err := m.mask.At(i, j)
					if err != nil {
						return nil, err
					}
					if mval.(float32) == 1.0 {
						scoresDense.SetAt(negInf, i, j)
					}
				}
			}

			// 4. Scale scores by sqrt(headDim)
			scoresScaled, err := scoresDense.DivScalar(scale, true)
			if err != nil {
				return nil, err
			}

			// 5. Row-wise softmax
			attnWeights, err := RowWiseSoftmax(scoresScaled)
			if err != nil {
				return nil, err
			}

			// 6. Dropout on attention weights
			if m.DropoutProb > 0 {
				if err := m.applyDropout(attnWeights); err != nil {
					return nil, err
				}
			}

			// 7. Context for this head: (numTokens, headDim)
			contextHead, err := tensor.MatMul(attnWeights, vHead)
			if err != nil {
				return nil, err
			}
			contextHeadData := contextHead.(*tensor.Dense).Data().([]float32)

			// Concatenate into contextCatData along feature dimension
			for t := 0; t < numTokens; t++ {
				baseCat := t*m.DOut + colStart
				baseHead := t*m.HeadDim
				copy(contextCatData[baseCat:baseCat+m.HeadDim], contextHeadData[baseHead:baseHead+m.HeadDim])
			}
		}

		// 8. Optional output projection: (numTokens, dOut) @ (dOut, dOut) -> (numTokens, dOut)
		contextCat := tensor.New(tensor.WithShape(numTokens, m.DOut), tensor.WithBacking(contextCatData))
		contextProj, err := tensor.MatMul(contextCat, m.WOutProj)
		if err != nil {
			return nil, err
		}
		contextProjData := contextProj.(*tensor.Dense).Data().([]float32)

		// Copy this batch's context into the output backing slice
		copy(outData[b*numTokens*m.DOut:(b+1)*numTokens*m.DOut], contextProjData)
	}

	// Construct output tensor (batch, numTokens, dOut)
	out := tensor.New(
		tensor.WithShape(batch, numTokens, m.DOut),
		tensor.WithBacking(outData),
	)
	return out, nil
}

// applyDropout applies inverted dropout to attention weights in-place:
// zeros elements with probability p and scales surviving ones by 1/(1-p).
func (m *MultiHeadAttention) applyDropout(x *tensor.Dense) error {
	p := m.DropoutProb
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
		if m.rng.Float32() < p {
			data[i] = 0
		} else {
			data[i] *= scale
		}
	}
	return nil
}


