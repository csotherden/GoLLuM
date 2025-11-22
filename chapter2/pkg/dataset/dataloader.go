package dataset

import (
	"log"
	"math/rand"
	"time"

	"github.com/pkoukk/tiktoken-go"
	"gorgonia.org/tensor"
)

// Dataset interface allows us to swap out implementations later
type Dataset interface {
	Len() int
	GetItem(idx int) (tensor.Tensor, tensor.Tensor)
}

// DataLoaderConfig holds the parameters from the book
type DataLoaderConfig struct {
	BatchSize  int
	Shuffle    bool
	DropLast   bool
	NumWorkers int // Included for API compatibility, unused in logic
}

// DataLoader holds the dataset and configuration
type DataLoader struct {
	dataset Dataset
	config  DataLoaderConfig
}

// DataLoaderIterator manages the state of a single loop (one epoch)
type DataLoaderIterator struct {
	loader  *DataLoader
	indices []int
	cursor  int
}

// Iterator creates a new stateful iterator for a loop
func (dl *DataLoader) Iterator() *DataLoaderIterator {
	n := dl.dataset.Len()
	indices := make([]int, n)
	for i := 0; i < n; i++ {
		indices[i] = i
	}

	if dl.config.Shuffle {
		r := rand.New(rand.NewSource(time.Now().UnixNano()))
		r.Shuffle(n, func(i, j int) { indices[i], indices[j] = indices[j], indices[i] })
	}

	return &DataLoaderIterator{
		loader:  dl,
		indices: indices,
		cursor:  0,
	}
}

// Next returns true if there is another batch available
func (it *DataLoaderIterator) Next() bool {
	if it.cursor >= len(it.indices) {
		return false
	}

	// Check if we have enough items left for a full batch
	remaining := len(it.indices) - it.cursor
	if it.loader.config.DropLast && remaining < it.loader.config.BatchSize {
		return false
	}

	return true
}

// Batch returns the current input and target batches
func (it *DataLoaderIterator) Batch() (tensor.Tensor, tensor.Tensor, error) {
	start := it.cursor
	end := start + it.loader.config.BatchSize

	// Handle the last batch if it's smaller than batch_size (and DropLast is false)
	if end > len(it.indices) {
		end = len(it.indices)
	}

	// 1. Collect the slices of tensors
	batchIndices := it.indices[start:end]
	var inputs []tensor.Tensor
	var targets []tensor.Tensor

	for _, idx := range batchIndices {
		in, tgt := it.loader.dataset.GetItem(idx)
		inputs = append(inputs, in)
		targets = append(targets, tgt)
	}

	// Advance cursor
	it.cursor = end

	// 2. Collate: Stack them into a single tensor
	// tensor.Stack takes axis, first tensor, then others
	inputBatch, err := tensor.Stack(0, inputs[0], inputs[1:]...)
	if err != nil {
		return nil, nil, err
	}
	targetBatch, err := tensor.Stack(0, targets[0], targets[1:]...)
	if err != nil {
		return nil, nil, err
	}

	return inputBatch, targetBatch, nil
}

func CreateDataLoader(
	txt string,
	batchSize int,
	maxLength int,
	stride int,
	shuffle bool,
	dropLast bool,
	numWorkers int,
) (*DataLoader, error) {
	tokenizer, err := tiktoken.GetEncoding("r50k_base") // r50k_base is the encoding for the GPT-2 model
	if err != nil {
		log.Fatalf("Error creating tokenizer: %v", err)
	}

	dataset := NewGPTDataset(txt, tokenizer, maxLength, stride)

	return &DataLoader{
		dataset: dataset,
		config: DataLoaderConfig{
			BatchSize:  batchSize,
			Shuffle:    shuffle,
			DropLast:   dropLast,
			NumWorkers: numWorkers,
		},
	}, nil
}
