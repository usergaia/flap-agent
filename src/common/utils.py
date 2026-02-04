import pygame
import numpy as np

def check_collision(agent, pillars):
    agent_rect = pygame.Rect(agent.x, agent.y, agent.size, agent.size)
    for pillar in pillars:
        top_rect = pygame.Rect(pillar.x, 0, pillar.pillar_width, pillar.gap_y)
        bottom_rect = pygame.Rect(
            pillar.x,
            pillar.gap_y + pillar.gap_height,
            pillar.pillar_width,
            pillar.window_height - (pillar.gap_y + pillar.gap_height)
        )
        if agent_rect.colliderect(top_rect) or agent_rect.colliderect(bottom_rect):
            print("Collision detected, distance between agent and pillar:", (agent.x + agent.size) - pillar.x)
            return True
    return False

def get_state(agent, pillars):
    # find the next pillar ahead of the agent
    ahead_pillars = [p for p in pillars if p.x + p.pillar_width > agent.x]
    if ahead_pillars:
        next_pillar = min(ahead_pillars, key=lambda p: p.x)
    else:
        next_pillar = pillars[0]


    state = np.array([
        agent.y, # vertical position
        agent.velocity_y, # vertical velocity
        next_pillar.x, # nearest pillar x position
        next_pillar.gap_y, # nearest pillar gap y position
        next_pillar.x - agent.x, # distance to nearest pillar
    ])
    return state