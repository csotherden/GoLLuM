package main

import (
	"fmt"
	"log"
	"math"
	"math/rand"
)

func main() {
	// Seed to mimic torch.manual_seed(123)
	r := rand.New(rand.NewSource(123))

	// 1) Create 2 training examples with 5 dimensions each: (2, 5)
	const batchSize = 2
	const inDim = 5
	const outDim = 6

	batchExample := make([][]float64, batchSize)
	for i := 0; i < batchSize; i++ {
		row := make([]float64, inDim)
		for j := 0; j < inDim; j++ {
			row[j] = r.NormFloat64() // ~ N(0,1), like torch.randn
		}
		batchExample[i] = row
	}

	// 2) Define a simple layer: Linear(5 -> 6) + ReLU
	// Weight shape: (inDim, outDim), bias shape: (outDim)
	W := make([][]float64, inDim)
	for i := 0; i < inDim; i++ {
		row := make([]float64, outDim)
		for j := 0; j < outDim; j++ {
			row[j] = r.NormFloat64()
		}
		W[i] = row
	}
	bias := make([]float64, outDim)
	for j := 0; j < outDim; j++ {
		bias[j] = r.NormFloat64()
	}

	// Forward: out = ReLU(batchExample * W + bias)
	out := make([][]float64, batchSize)
	for b := 0; b < batchSize; b++ {
		row := make([]float64, outDim)
		for j := 0; j < outDim; j++ {
			sum := 0.0
			for i := 0; i < inDim; i++ {
				sum += batchExample[b][i] * W[i][j]
			}
			sum += bias[j]
			// ReLU
			if sum < 0 {
				sum = 0
			}
			row[j] = sum
		}
		out[b] = row
	}

	fmt.Println("Layer outputs (Linear + ReLU):")
	printMatrix(out)

	// 3) Compute per-example mean and variance over last dim (features)
	mean := make([][]float64, batchSize)
	variance := make([][]float64, batchSize)

	for b := 0; b < batchSize; b++ {
		m, v := meanVar(out[b])
		mean[b] = []float64{m}
		variance[b] = []float64{v}
	}

	fmt.Println("\nMean:")
	printMatrix(mean)
	fmt.Println("\nVariance:")
	printMatrix(variance)

	// 4) Normalize: (out - mean) / sqrt(var)
	outNorm := make([][]float64, batchSize)
	for b := 0; b < batchSize; b++ {
		row := make([]float64, outDim)
		m := mean[b][0]
		v := variance[b][0]
		if v <= 0 {
			log.Fatalf("Non-positive variance for row %d: %v", b, v)
		}
		std := math.Sqrt(v)
		for j := 0; j < outDim; j++ {
			row[j] = (out[b][j] - m) / std
		}
		outNorm[b] = row
	}

	fmt.Println("\nNormalized layer outputs:")
	printMatrix(outNorm)

	// 5) Recompute mean and variance after normalization
	meanNorm := make([][]float64, batchSize)
	varNorm := make([][]float64, batchSize)
	for b := 0; b < batchSize; b++ {
		m, v := meanVar(outNorm[b])
		meanNorm[b] = []float64{m}
		varNorm[b] = []float64{v}
	}

	fmt.Println("\nMean after normalization:")
	printMatrix(meanNorm)
	fmt.Println("\nVariance after normalization:")
	printMatrix(varNorm)
}

// meanVar computes the (unbiased) mean and variance of a 1D slice,
// matching torch.var(dim=-1) default behavior (unbiased=True).
func meanVar(x []float64) (mean, variance float64) {
	n := float64(len(x))
	if n <= 1 {
		return 0, 0
	}
	sum := 0.0
	for _, v := range x {
		sum += v
	}
	mean = sum / n

	sqSum := 0.0
	for _, v := range x {
		diff := v - mean
		sqSum += diff * diff
	}
	// Unbiased variance (divide by n-1)
	variance = sqSum / (n - 1.0)
	return mean, variance
}

// printMatrix prints a 2D slice in a compact, row-wise format.
func printMatrix(m [][]float64) {
	for _, row := range m {
		fmt.Println(row)
	}
}
