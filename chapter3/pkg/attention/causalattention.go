package attention

import (
	"fmt"
	"math"
	"math/rand"

	"gorgonia.org/tensor"
)

// CausalAttention implements a causal self-attention layer over batched inputs.
// It is the tensor-based analogue of the Python CausalAttention(nn.Module) example.
//
// Shapes:
//   - Input x: (batch, num_tokens, d_in)
//   - Output:  (batch, num_tokens, d_out)
type CausalAttention struct {
	WQuery *tensor.Dense
	WKey   *tensor.Dense
	WValue *tensor.Dense

	DIn           int
	DOut          int
	ContextLength int

	DropoutProb float32
	rng         *rand.Rand

	// Mask is an upper-triangular matrix with ones above the main diagonal (j > i),
	// of shape (contextLength, contextLength).
	mask *tensor.Dense
}

// NewCausalAttention creates a new CausalAttention layer with initialized weights and mask.
// dIn: input embedding size
// dOut: output embedding size
// contextLength: maximum supported context length (sequence length)
// dropout: dropout probability (0.0 disables dropout)
// seed: random seed for weight initialization and dropout RNG
func NewCausalAttention(dIn, dOut, contextLength int, dropout float32, seed int64) *CausalAttention {
	// Initialize weights with uniform distribution [0, 1), similar to torch.rand
	wQueryData := SeededUniform(0.0, 1.0, seed)(tensor.Float32, dIn, dOut).([]float32)
	wKeyData := SeededUniform(0.0, 1.0, seed+1)(tensor.Float32, dIn, dOut).([]float32)
	wValueData := SeededUniform(0.0, 1.0, seed+2)(tensor.Float32, dIn, dOut).([]float32)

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

	return &CausalAttention{
		WQuery:        tensor.New(tensor.WithShape(dIn, dOut), tensor.WithBacking(wQueryData)),
		WKey:          tensor.New(tensor.WithShape(dIn, dOut), tensor.WithBacking(wKeyData)),
		WValue:        tensor.New(tensor.WithShape(dIn, dOut), tensor.WithBacking(wValueData)),
		DIn:           dIn,
		DOut:          dOut,
		ContextLength: contextLength,
		DropoutProb:   dropout,
		rng:           rand.New(rand.NewSource(seed)),
		mask:          mask,
	}
}

// Forward performs causal self-attention over a batched input.
// x is expected to have shape (batch, num_tokens, d_in).
// Returns a tensor of shape (batch, num_tokens, d_out).
func (c *CausalAttention) Forward(x *tensor.Dense) (*tensor.Dense, error) {
	shape := x.Shape()
	if len(shape) != 3 {
		return nil, fmt.Errorf("CausalAttention: expected input rank 3, got %v", shape)
	}
	batch, numTokens, dIn := shape[0], shape[1], shape[2]
	if dIn != c.DIn {
		return nil, fmt.Errorf("CausalAttention: expected d_in=%d, got %d", c.DIn, dIn)
	}
	if numTokens > c.ContextLength {
		return nil, fmt.Errorf("CausalAttention: num_tokens=%d exceeds context_length=%d", numTokens, c.ContextLength)
	}

	// Prepare output backing slice
	outData := make([]float32, batch*numTokens*c.DOut)

	negInf := float32(math.Inf(-1))
	scale := float32(math.Sqrt(float64(c.DOut)))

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

		// 1. Compute Queries, Keys, Values
		queries, err := tensor.MatMul(batchX, c.WQuery)
		if err != nil {
			return nil, err
		}
		keys, err := tensor.MatMul(batchX, c.WKey)
		if err != nil {
			return nil, err
		}
		values, err := tensor.MatMul(batchX, c.WValue)
		if err != nil {
			return nil, err
		}

		// 2. Attention scores: Q @ K^T, shape (numTokens, numTokens)
		keysT := keys.Clone().(*tensor.Dense)
		if err := keysT.T(); err != nil {
			return nil, err
		}
		attnScores, err := tensor.MatMul(queries, keysT)
		if err != nil {
			return nil, err
		}
		scoresDense := attnScores.(*tensor.Dense)

		// 3. Apply causal mask: set future positions to -Inf
		for i := 0; i < numTokens; i++ {
			for j := 0; j < numTokens; j++ {
				// Use stored mask: 1.0 where j > i
				mval, err := c.mask.At(i, j)
				if err != nil {
					return nil, err
				}
				if mval.(float32) == 1.0 {
					scoresDense.SetAt(negInf, i, j)
				}
			}
		}

		// 4. Scale scores: scores / sqrt(d_out)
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
		if c.DropoutProb > 0 {
			if err := c.applyDropout(attnWeights); err != nil {
				return nil, err
			}
		}

		// 7. Context vectors: weights @ values, shape (numTokens, dOut)
		context, err := tensor.MatMul(attnWeights, values)
		if err != nil {
			return nil, err
		}
		contextDense := context.(*tensor.Dense)

		// Copy this batch's context into the output backing slice
		ctxData := contextDense.Data().([]float32)
		copy(outData[b*numTokens*c.DOut:(b+1)*numTokens*c.DOut], ctxData)
	}

	// Construct output tensor (batch, numTokens, dOut)
	out := tensor.New(
		tensor.WithShape(batch, numTokens, c.DOut),
		tensor.WithBacking(outData),
	)
	return out, nil
}

// applyDropout applies inverted dropout to attnWeights in-place:
// zeros elements with probability p and scales surviving ones by 1/(1-p).
func (c *CausalAttention) applyDropout(x *tensor.Dense) error {
	p := c.DropoutProb
	if p <= 0 {
		return nil
	}
	if p >= 1 {
		// All zeros; avoid division by zero
		data := x.Data().([]float32)
		for i := range data {
			data[i] = 0
		}
		return nil
	}

	scale := float32(1.0 / (1.0 - p))
	data := x.Data().([]float32)
	for i := range data {
		if c.rng.Float32() < p {
			data[i] = 0
		} else {
			data[i] *= scale
		}
	}
	return nil
}
