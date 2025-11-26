package attention

import (
	"math/rand"

	"gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

// SeededUniform returns a gorgonia.InitWFn that generates numbers from a uniform distribution [min, max)
func SeededUniform(min, max float64, seed int64) gorgonia.InitWFn {
	r := rand.New(rand.NewSource(seed))

	return func(dt tensor.Dtype, shapes ...int) interface{} {
		size := 1
		for _, s := range shapes {
			size *= s
		}

		switch dt {
		case tensor.Float32:
			out := make([]float32, size)
			for i := range out {
				out[i] = float32(min + (max-min)*r.Float64())
			}
			return out

		case tensor.Float64:
			out := make([]float64, size)
			for i := range out {
				out[i] = min + (max-min)*r.Float64()
			}
			return out

		default:
			panic("SeededUniform only supports Float32 and Float64")
		}
	}
}
