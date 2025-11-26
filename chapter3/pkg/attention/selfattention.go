package attention

import (
	"math"

	"gorgonia.org/tensor"
)

type SelfAttention struct {
	WQuery *tensor.Dense
	WKey   *tensor.Dense
	WValue *tensor.Dense

	DIn  int
	DOut int
}

// NewSelfAttention creates a new SelfAttention layer with initialized weights.
// We use SeededUniform for initialization to match our previous examples.
func NewSelfAttention(dIn, dOut int, seed int64) *SelfAttention {
	// Initialize weights using Uniform distribution [0, 1)
	// We use distinct seeds for each matrix
	wQueryData := SeededUniform(0.0, 1.0, seed)(tensor.Float32, dIn, dOut).([]float32)
	wKeyData := SeededUniform(0.0, 1.0, seed+1)(tensor.Float32, dIn, dOut).([]float32)
	wValueData := SeededUniform(0.0, 1.0, seed+2)(tensor.Float32, dIn, dOut).([]float32)

	return &SelfAttention{
		WQuery: tensor.New(tensor.WithShape(dIn, dOut), tensor.WithBacking(wQueryData)),
		WKey:   tensor.New(tensor.WithShape(dIn, dOut), tensor.WithBacking(wKeyData)),
		WValue: tensor.New(tensor.WithShape(dIn, dOut), tensor.WithBacking(wValueData)),
		DIn:    dIn,
		DOut:   dOut,
	}
}

// Forward performs the self-attention mechanism.
// x: Input tensor of shape (seq_len, d_in)
// Returns: Context vector tensor of shape (seq_len, d_out)
func (s *SelfAttention) Forward(x *tensor.Dense) (*tensor.Dense, error) {
	// 1. Compute Queries, Keys, Values
	// Q = x @ W_q
	queries, err := tensor.MatMul(x, s.WQuery)
	if err != nil {
		return nil, err
	}

	// K = x @ W_k
	keys, err := tensor.MatMul(x, s.WKey)
	if err != nil {
		return nil, err
	}

	// V = x @ W_v
	values, err := tensor.MatMul(x, s.WValue)
	if err != nil {
		return nil, err
	}

	// 2. Compute Attention Scores
	// scores = Q @ K.T
	// First transpose keys
	keysT := keys.Clone().(*tensor.Dense)
	if err := keysT.T(); err != nil {
		return nil, err
	}

	attnScores, err := tensor.MatMul(queries, keysT)
	if err != nil {
		return nil, err
	}

	// 3. Scale Scores
	// scores = scores / sqrt(d_out)
	// Note: keys.shape[-1] is d_out (since keys is (seq_len, d_out))
	scale := float32(math.Sqrt(float64(s.DOut)))
	// DivScalar(scale, true) -> tensor / scalar (Correct)
	scoresScaled, err := attnScores.(*tensor.Dense).DivScalar(scale, true)
	if err != nil {
		return nil, err
	}

	// 4. Softmax
	// attn_weights = softmax(scores)
	// We use RowWiseSoftmax to ensure each row sums to 1.0 (standard self-attention behavior)
	attnWeights, err := RowWiseSoftmax(scoresScaled)
	if err != nil {
		return nil, err
	}

	// 5. Compute Context Vectors
	// context = weights @ values
	contextVec, err := tensor.MatMul(attnWeights, values)
	if err != nil {
		return nil, err
	}

	return contextVec.(*tensor.Dense), nil
}
