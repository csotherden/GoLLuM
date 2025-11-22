package dataset

import (
	"github.com/pkoukk/tiktoken-go"
	"gorgonia.org/tensor"
)

type GPTDataset struct {
	inputIds  []tensor.Tensor
	targetIds []tensor.Tensor
}

func NewGPTDataset(text string, tokenizer *tiktoken.Tiktoken, maxLength, stride int) *GPTDataset {
	tokenIds := tokenizer.Encode(text, nil, nil)

	var inputIds []tensor.Tensor
	var targetIds []tensor.Tensor

	for i := 0; i < len(tokenIds)-maxLength; i += stride {
		inputChunk := tokenIds[i : i+maxLength]
		targetChunk := tokenIds[i+1 : i+maxLength+1]

		inputIds = append(inputIds, tensor.New(tensor.Of(tensor.Int), tensor.WithShape(maxLength), tensor.WithBacking(inputChunk)))
		targetIds = append(targetIds, tensor.New(tensor.Of(tensor.Int), tensor.WithShape(maxLength), tensor.WithBacking(targetChunk)))
	}

	return &GPTDataset{
		inputIds:  inputIds,
		targetIds: targetIds,
	}
}

func (d *GPTDataset) Len() int {
	return len(d.inputIds)
}

func (d *GPTDataset) GetItem(index int) (tensor.Tensor, tensor.Tensor) {
	return d.inputIds[index], d.targetIds[index]
}
