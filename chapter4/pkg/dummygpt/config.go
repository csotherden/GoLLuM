package dummygpt

type Config struct {
	VocabSize     int     // The number of tokens in the vocabulary
	ContextLength int     // Maximum input token count
	EmbDim        int     // The embedding size for token inputs
	NumHeads      int     // The number of attention heads in the multi-head attention mechanism
	NumLayers     int     // The number of transformer blocks within the model
	DropRate      float64 // The dropout mechanism's intensity. 0.1 means dropping 10% of hidden units during training to mitigate overfitting
	QKVBias       bool    // Whether to include a bias vector when computing query (Q), key (K), and value (V) tensors
}
