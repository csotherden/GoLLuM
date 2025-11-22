package main

import (
	"GoLLuM/chapter2/pkg/dataset"
	"fmt"
	"log"
	"os"
)

func main() {
	rawText, err := os.ReadFile("the-verdict.txt")
	if err != nil {
		log.Fatalf("Error reading file: %v", err)
	}

	// maxLength := 4
	// stride := 1
	// batchSize := 1
	// shuffle := false
	// dropLast := true
	// numWorkers := 1

	maxLength := 4
	stride := 4
	batchSize := 8
	shuffle := false
	dropLast := true
	numWorkers := 1

	dataloader, err := dataset.CreateDataLoader(string(rawText), batchSize, maxLength, stride, shuffle, dropLast, numWorkers)
	if err != nil {
		log.Fatalf("Error creating data loader: %v", err)
	}

	dataIter := dataloader.Iterator()

	// firstInput, firstTarget, err := dataIter.Batch()
	// if err != nil {
	// 	log.Fatalf("Error getting first batch: %v", err)
	// }

	// fmt.Printf("First input: %v\n", firstInput)
	// fmt.Printf("First target: %v\n", firstTarget)

	// secondInput, secondTarget, err := dataIter.Batch()
	// if err != nil {
	// 	log.Fatalf("Error getting second batch: %v", err)
	// }

	// fmt.Printf("Second input: %v\n", secondInput)
	// fmt.Printf("Second target: %v\n", secondTarget)

	input, target, err := dataIter.Batch()
	if err != nil {
		log.Fatalf("Error getting batch: %v", err)
	}

	fmt.Printf("Input: %v\n", input)
	fmt.Printf("Target: %v\n", target)
}
