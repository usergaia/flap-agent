import numpy as np
from AI.agent import NeuralAgent

class Agent:
    def __init__(self, neural_agent, x=235, y=750, size=30, color=(0, 119, 181), gravity=0.75):
        self.x = x
        self.y = y
        self.size = size
        self.color = color
        self.velocity_y = 0
        self.gravity = gravity
        self.neural_agent = neural_agent

    def decide_action(self, state):
        # use the neural network to decide whether to flap (jump) or not
        return self.neural_agent.forward(state)[0][0] > 0.5

    def update(self, action, w, h):
        # use neural network's decision (action) to flap
        if action:
            self.velocity_y = -10  # Flap
        self.velocity_y += self.gravity
        self.y += self.velocity_y

        # bound position within window size
        self.x = max(0, min(self.x, w - self.size))
        self.y = max(0, min(self.y, h - self.size))