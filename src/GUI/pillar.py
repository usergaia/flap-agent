from random import uniform
class Pillar:
    def __init__(self, window_width = 1150, window_height = 800):
        self.x = window_width   
        self.window_height = window_height
        self.pillar_width = 100
        self.gap_height = 200
        self.gap_y = (window_height - self.gap_height) / round(uniform(1.1, 8.0), 2)
        self.color = (34, 139, 34)

    def update(self, speed=3):
        self.x -= speed