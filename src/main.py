import pygame
from GUI.renderer import Renderer
from GUI.agent import Agent
from GUI.pillar import Pillar
import numpy as np
from common.utils import check_collision, get_state
from AI.agent import NeuralAgent

def initial_state():
    neural_agent = NeuralAgent(input_size=5, hidden_sizes=[4, 3], output_size=1)
    agent = Agent(neural_agent)
    pillars = [Pillar(1150 + (i * 300), 800) for i in range(10)]
    return agent, pillars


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

        try:
            state = get_state(agent, pillars)
            
            print("\n" + "="*30)
            print(f"Agent State:")
            print(f"  Y Position           : {state[0]:.2f}")
            print(f"  Y Velocity           : {state[1]:.2f}")
            print(f"  Nearest Pillar X     : {state[2]:.2f}")
            print(f"  Nearest Pillar Gap Y : {state[3]:.2f}")
            print(f"  Dist to Nearest Pillar: {state[4]:.2f}")
            print("="*30 + "\n")
            
            # use neural network to decide action
            action = agent.decide_action(state)
            agent.update(action, w, h)
        except Exception as e:
            print(f"Error updating agent: {e}")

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