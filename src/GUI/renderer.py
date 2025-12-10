# renderer.py
import pygame

class Renderer:
    def __init__(self, screen):
        self.screen = screen

    def draw_environment(self):
        self.screen.fill((223, 223, 223)) 

    def draw_agent(self, agent):
        pygame.draw.rect(self.screen, agent.color, (agent.x, agent.y, agent.size, agent.size))
        agent.y += 0.75  

    def draw_pillar(self, pillar):
        # Top part
        pygame.draw.rect(
            self.screen,
            pillar.color,
            (pillar.x, 0, pillar.pillar_width, pillar.gap_y)
        )
        # Bottom part
        pygame.draw.rect(
            self.screen,
            pillar.color,
            (
                pillar.x,
                pillar.gap_y + pillar.gap_height,
                pillar.pillar_width,
                pillar.window_height - (pillar.gap_y + pillar.gap_height)
            )
        )

    def draw_pillars(self, pillars):
        for pillar in pillars:
            self.draw_pillar(pillar)

    def draw(self, agent, pillars):
        self.draw_environment()
        self.draw_agent(agent)
        self.draw_pillars(pillars)