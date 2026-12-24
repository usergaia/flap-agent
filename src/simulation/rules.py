import numpy as np

# what the network sees, in the order of get_state
STATE_LABELS = ["Y position", "Y velocity", "Pillar distance", "Gap top", "Gap bottom"]

def hits_pillar(agent, pillar):
    if agent.x + agent.size <= pillar.x or agent.x >= pillar.x + pillar.pillar_width:
        return False
    return agent.y < pillar.gap_y or agent.y + agent.size > pillar.gap_y + pillar.gap_height

def check_collision(agent, pillars, window_height):
    if agent.y < 0 or agent.y + agent.size > window_height:
        return True
    return any(hits_pillar(agent, pillar) for pillar in pillars)

def get_next_pillar(agent, pillars):
    """The first pillar the agent has not fully passed yet (pillars are ordered left to right)"""
    for pillar in pillars:
        if pillar.x + pillar.pillar_width > agent.x:
            return pillar
    return pillars[-1]

def get_state(agent, pillars, window_height=800):
    """Network input, scaled to roughly -1..1 so that tanh does not saturate"""
    pillar = get_next_pillar(agent, pillars)
    return np.array([
        agent.y / window_height * 2 - 1,                                        # height
        agent.velocity_y / 15,                                                  # vertical velocity
        (pillar.x + pillar.pillar_width - agent.x) / 500,                       # distance until the pillar is passed
        (agent.y - pillar.gap_y) / 400,                                         # room above, inside the gap
        (pillar.gap_y + pillar.gap_height - agent.y - agent.size) / 400,        # room below, inside the gap
    ])
