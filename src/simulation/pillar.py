import random

class Pillar:
    def __init__(self, x, window_height=800, gap_height=200, rng=random):
        self.x = x
        self.window_height = window_height
        self.pillar_width = 100
        self.gap_height = gap_height
        # the middle of the gap has the same range for every gap height, so each step up or down stays possible
        self.gap_y = rng.uniform(175, window_height - 175) - gap_height / 2

    def update(self, speed=3):
        self.x -= speed
