class Agent:
    def __init__(self, neural_agent, x=235, y=385, size=30, gravity=0.75):
        self.x = x
        self.y = y
        self.size = size
        self.velocity_y = 0
        self.gravity = gravity
        self.neural_agent = neural_agent
        self.alive = True
        self.crashed_at = None  # frame of the crash
        self.score = 0          # pillars passed
        self.progress = 0.0     # share of the course completed, 0 to 1

    def decide_action(self, state):
        # use the neural network to decide whether to flap (jump) or not
        return self.neural_agent.forward(state)[0][0] > 0.5

    def update(self, action):
        # use neural network's decision (action) to flap
        if action:
            self.velocity_y = -10  # Flap
        self.velocity_y += self.gravity
        self.y += self.velocity_y
