package dummygpt

import (
	"fmt"

	"gorgonia.org/tensor"
)

// GenerateTextSimple wraps simple greedy text generation logic around a DummyGPTModel.
// It mirrors the Python generate_text_simple(model, idx, max_new_tokens, context_size)
// function from the book.
//
// Usage:
//
//	g := NewGenerateTextSimple(model, cfg.ContextLength)
//	outIdx, err := g.Generate(initialIdx, maxNewTokens)
//
// Shapes:
//   - idx is [][]int with shape (batchSize, seqLen)
//   - returned idx has shape (batchSize, seqLen+maxNewTokens)
type GenerateTextSimple struct {
	model       *DummyGPTModel
	contextSize int
}

// NewGenerateTextSimple constructs a GenerateTextSimple helper.
func NewGenerateTextSimple(model *DummyGPTModel, contextSize int) *GenerateTextSimple {
	return &GenerateTextSimple{
		model:       model,
		contextSize: contextSize,
	}
}

// Generate performs greedy generation for maxNewTokens steps.
// idx is modified in-place (and also returned) by appending new tokens.
func (g *GenerateTextSimple) Generate(idx [][]int, maxNewTokens int) ([][]int, error) {
	if len(idx) == 0 {
		return nil, fmt.Errorf("GenerateTextSimple.Generate: empty batch")
	}

	batchSize := len(idx)

	for step := 0; step < maxNewTokens; step++ {
		// Assume all rows have the same length
		curLen := len(idx[0])
		if curLen == 0 {
			return nil, fmt.Errorf("GenerateTextSimple.Generate: empty sequence at step %d", step)
		}

		// Apply context window if needed
		seqLen := curLen
		if seqLen > g.contextSize {
			seqLen = g.contextSize
		}

		batchData := make([]int, batchSize*seqLen)

		for b := 0; b < batchSize; b++ {
			row := idx[b]
			if len(row) != curLen {
				return nil, fmt.Errorf("GenerateTextSimple.Generate: variable sequence lengths not supported (got %d vs %d)", len(row), curLen)
			}

			// Crop to last contextSize tokens if necessary
			start := 0
			if curLen > g.contextSize {
				start = curLen - g.contextSize
			}
			window := row[start:]
			copy(batchData[b*seqLen:], window)
		}

		inIdx := tensor.New(
			tensor.WithShape(batchSize, seqLen),
			tensor.WithBacking(batchData),
		)

		logits, err := g.model.Forward(inIdx)
		if err != nil {
			return nil, err
		}

		// Greedy: take argmax over last token's logits for each batch element
		logitsShape := logits.Shape()
		if len(logitsShape) != 3 {
			return nil, fmt.Errorf("GenerateTextSimple.Generate: expected logits rank-3, got %v", logitsShape)
		}
		if logitsShape[0] != batchSize || logitsShape[1] != seqLen {
			return nil, fmt.Errorf("GenerateTextSimple.Generate: logits shape mismatch %v vs expected (%d, %d, vocab)", logitsShape, batchSize, seqLen)
		}

		vocabSize := logitsShape[2]
		logitsData := logits.Data().([]float32)

		for b := 0; b < batchSize; b++ {
			// last position index: t = seqLen-1
			base := (b*seqLen + (seqLen - 1)) * vocabSize
			bestIdx := 0
			bestVal := logitsData[base]
			for v := 1; v < vocabSize; v++ {
				val := logitsData[base+v]
				if val > bestVal {
					bestVal = val
					bestIdx = v
				}
			}

			// Append new token
			idx[b] = append(idx[b], bestIdx)
		}
	}

	return idx, nil
}
