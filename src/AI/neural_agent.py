import numpy as np

class NeuralAgent:
    """Simple feedforward neural network. It never trains itself: evolution sets its genes."""
    def __init__(self, input_size, hidden_sizes, output_size):
        self.layer_sizes = [input_size] + list(hidden_sizes) + [output_size]
        self.weights = []
        for n_in, n_out in zip(self.layer_sizes, self.layer_sizes[1:]):
            self.weights.append(np.random.randn(n_in, n_out) * np.sqrt(2 / (n_in + n_out)))
        self.biases = [np.zeros((1, s)) for s in self.layer_sizes[1:]]

    @classmethod
    def from_genes(cls, layer_sizes, genes):
        network = cls(layer_sizes[0], layer_sizes[1:-1], layer_sizes[-1])
        network.genes = genes
        return network

    @staticmethod
    def gene_count(layer_sizes):
        return sum((n_in + 1) * n_out for n_in, n_out in zip(layer_sizes, layer_sizes[1:]))

    @property
    def genes(self):
        """All weights and biases as one flat vector"""
        return np.concatenate([p.ravel() for p in self.weights + self.biases])

    @genes.setter
    def genes(self, genes):
        start = 0
        for p in self.weights + self.biases:
            p[...] = np.reshape(genes[start:start + p.size], p.shape)
            start += p.size

    def activations(self, x):
        """Values of every layer, from the input to the output"""
        layers = [np.atleast_2d(x)]
        for i in range(len(self.weights)):
            z = np.dot(layers[-1], self.weights[i]) + self.biases[i]
            if i < len(self.weights) - 1:
                layers.append(np.tanh(z))
            else:
                layers.append(1 / (1 + np.exp(-z)))
        return layers

    def forward(self, x):
        """Forward pass"""
        return self.activations(x)[-1]
