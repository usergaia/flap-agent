class Agent:
    def __init__(self):
        self.x = 235
        self.y = 750
        self.size = 30
        self.color = (0, 119, 181)
        self.velocity_y = 0
        self.gravity = 0.75

    def update(self, keys, w, h):
        # apply gravity
        self.velocity_y += self.gravity
        self.y += self.velocity_y

        # bound position within window size
        self.x = max(0, min(self.x, w - self.size))
        self.y = max(0, min(self.y, h - self.size))