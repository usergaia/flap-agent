import pygame
from GUI.renderer import Renderer
from GUI.agent import Agent
from GUI.pillar import Pillar

def initial_state():
    agent = Agent()

    pillars = []
    for i in range(10):
        pillar = Pillar(1150 + (i * 300), 800)
        pillars.append(pillar)
    return agent, pillars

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
            return True
    return False

def main():
    pygame.init()
    clock = pygame.time.Clock()
    w = 1500
    h = 800
    screen = pygame.display.set_mode((w, h))
    renderer = Renderer(screen)

    agent, pillars = initial_state()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                agent.velocity_y = -10 
                
        keys = pygame.key.get_pressed()
        agent.update(keys, w, h)

        for pillar in pillars:
            pillar.update()
        
        renderer.draw(agent, pillars)

        if check_collision(agent, pillars):
            agent, pillars = initial_state()

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

if __name__ == "__main__":
    main()