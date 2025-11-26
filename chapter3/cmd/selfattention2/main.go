package main

import (
	"fmt"
	"log"

	"GoLLuM/chapter3/pkg/attention"

	"gorgonia.org/tensor"
)

func main() {
	// 1. Setup the hardcoded data
	data := []float32{
		0.43, 0.15, 0.89, // Your    (x^1)
		0.55, 0.87, 0.66, // journey (x^2)
		0.57, 0.85, 0.64, // starts  (x^3)
		0.22, 0.58, 0.33, // with    (x^4)
		0.77, 0.25, 0.10, // one     (x^5)
		0.05, 0.80, 0.55, // step    (x^6)
	}

	// Create inputs tensor shape (6, 3)
	inputs := tensor.New(
		tensor.WithShape(6, 3),
		tensor.WithBacking(data),
	)
	fmt.Printf("Inputs Shape: %v\n", inputs.Shape())

	dIn := 3
	dOut := 2
	seed := int64(123)

	// 2. Create SelfAttention layer
	// We use dOut=2 to match the trainableweights example
	sa := attention.NewSelfAttention(dIn, dOut, seed)

	// 3. Forward pass
	contextVecs, err := sa.Forward(inputs)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("\nContext Vectors (Shape %v):\n%v\n", contextVecs.Shape(), contextVecs)

	// 4. Validate specific row (compare with trainableweights output if possible)
	// In trainableweights, we calculated context vector for input[1] (2nd token).
	// We can check the 2nd row of contextVecs.
	// Note: As established, NaiveSoftmax performs GLOBAL normalization over the (6,6) matrix.
	// So these values will be different (smaller) than trainableweights which normalized over (1,6).
	// But it demonstrates the usage of the component.
	row1, _ := contextVecs.Slice(tensor.S(1, 2))
	fmt.Printf("\nContext Vector for 2nd token:\n%v\n", row1)
}

