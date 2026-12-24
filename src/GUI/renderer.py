import pygame
from simulation.rules import get_next_pillar
from GUI.text import write

LEADER_COLOR = (244, 114, 48)
ALIVE_COLOR = (0, 119, 181)
CRASHED_COLOR = (120, 120, 120)
PILLAR_COLOR = (34, 139, 34)

class Renderer:
    def __init__(self, screen):
        self.screen = screen

    def draw_environment(self):
        self.screen.fill((223, 223, 223))

    def draw_agent(self, x, agent, color):
        # see-through, so that agents on top of each other can be told from a single one
        square = pygame.Surface((agent.size, agent.size), pygame.SRCALPHA)
        square.fill((*color, 100))
        pygame.draw.rect(square, (*color, 200), square.get_rect(), 1)
        self.screen.blit(square, (x, agent.y))

    def draw_population(self, world):
        for agent in world.agents:
            if agent.alive:
                self.draw_agent(agent.x, agent, ALIVE_COLOR)
            else:
                # a crashed agent stays where it crashed, so it moves away with the pillars
                self.draw_agent(agent.x - (world.frame - agent.crashed_at) * world.SPEED, agent, CRASHED_COLOR)

    def draw_leader(self, world):
        leader = world.best
        center = (leader.x + leader.size / 2, leader.y + leader.size / 2)
        pillar = get_next_pillar(leader, world.pillars)
        x = pillar.x + pillar.pillar_width
        for y in (pillar.gap_y, pillar.gap_y + pillar.gap_height):
            pygame.draw.line(self.screen, LEADER_COLOR, center, (x, y), 2)
            pygame.draw.circle(self.screen, LEADER_COLOR, (x, y), 6)
        body = pygame.Rect(leader.x, leader.y, leader.size, leader.size)
        pygame.draw.rect(self.screen, (25, 25, 25), body.inflate(8, 8))
        pygame.draw.rect(self.screen, LEADER_COLOR, body)

    def draw_pillar(self, pillar):
        # Top part
        pygame.draw.rect(
            self.screen,
            PILLAR_COLOR,
            (pillar.x, 0, pillar.pillar_width, pillar.gap_y)
        )
        # Bottom part
        pygame.draw.rect(
            self.screen,
            PILLAR_COLOR,
            (
                pillar.x,
                pillar.gap_y + pillar.gap_height,
                pillar.pillar_width,
                pillar.window_height
            )
        )

    def draw_pillars(self, pillars):
        for pillar in pillars:
            self.draw_pillar(pillar)

    def draw(self, world):
        self.draw_environment()
        self.draw_pillars(world.pillars)
        self.draw_population(world)
        self.draw_leader(world)

    def draw_result(self, title, text, hint):
        """A large box at the end of a course, beside the agents"""
        box = pygame.Rect(320, 300, 640, 200)
        pygame.draw.rect(self.screen, (255, 255, 255), box, border_radius=12)
        pygame.draw.rect(self.screen, (25, 25, 25), box, 3, border_radius=12)
        write(self.screen, title, box.centerx, box.top + 50, 72, align="center")
        write(self.screen, text, box.centerx, box.top + 112, 36, align="center")
        write(self.screen, hint, box.centerx, box.top + 160, 24, (102, 102, 102), "center")
