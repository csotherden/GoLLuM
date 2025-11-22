package embedding

import (
	"math/rand"

	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// SeededGaussian returns a gorgonia.InitWFn compatible with NewMatrix/NewTensor
func SeededGaussian(mean, std float64, seed int64) gorgonia.InitWFn {
	// Create a local source seeded with the specific value
	r := rand.New(rand.NewSource(seed))

	return func(dt tensor.Dtype, shapes ...int) interface{} {
		// 1. Calculate the total number of elements needed
		size := 1
		for _, s := range shapes {
			size *= s
		}

		// 2. Generate the slice based on the requested Data Type
		switch dt {
		case tensor.Float32:
			out := make([]float32, size)
			for i := range out {
				out[i] = float32(r.NormFloat64()*std + mean)
			}
			return out

		case tensor.Float64:
			out := make([]float64, size)
			for i := range out {
				out[i] = r.NormFloat64()*std + mean
			}
			return out

		default:
			panic("SeededGaussian only supports Float32 and Float64")
		}
	}
}

// Embedding mimics torch.nn.Embedding
type Embedding struct {
	Weights *gorgonia.Node
}

// NewEmbedding creates the weight matrix
func NewEmbedding(g *gorgonia.ExprGraph, vocabSize, outputDim int, name string, seed int64) *Embedding {
	// torch.nn.Embedding uses a Normal/Gaussian distribution N(0, 1) by default
	// We use WithInit to define this behavior.
	w := gorgonia.NewMatrix(g,
		tensor.Float32,
		gorgonia.WithShape(vocabSize, outputDim),
		gorgonia.WithName(name),
		gorgonia.WithInit(SeededGaussian(0.0, 1.0, seed)),
	)

	return &Embedding{Weights: w}
}

// Forward mimics the __call__ or forward method
func (e *Embedding) Forward(indices *gorgonia.Node) (*gorgonia.Node, error) {
	// ByIndices is the equivalent of slicing the matrix: Weights[indices]
	// axis 0 means we are selecting ROWS (the vocabulary items)
	return gorgonia.ByIndices(e.Weights, indices, 0)
}
