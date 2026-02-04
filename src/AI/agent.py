import numpy as np

class NeuralAgent:
    """Simple feedforward neural network agent (unoptimized)"""
    def __init__(self, input_size, hidden_sizes, output_size):
        self.weights = []
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2 / (layer_sizes[i] + layer_sizes[i+1]))
            self.weights.append(w)
        self.biases = [np.zeros((1, s)) for s in layer_sizes[1:]]

    def forward(self, x):
        """Forward pass"""
        a = x
        for i in range(len(self.weights)):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            if i < len(self.weights) - 1:
                a = np.tanh(z)
            else:
                a = 1 / (1 + np.exp(-z))
        return a
