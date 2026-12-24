import random
from simulation.agent import Agent
from simulation.pillar import Pillar
from simulation.rules import check_collision, get_state

LEVELS = [200, 180, 160, 140, 120]  # gap height of level 1, 2, ...

class World:
    """One course and the agents flying it. Holds all game rules and needs no window."""
    WIDTH = 1500
    HEIGHT = 800
    FIRST_PILLAR_X = 1150
    PILLAR_SPACING = 300
    SPEED = 3

    def __init__(self, networks, course_length=50, seed=None, level=1):
        self.agents = [Agent(network) for network in networks]
        self.course_length = course_length
        self.seed = seed
        self.level = level
        self.frame = 0
        self._rng = random.Random(seed)
        self._pillars_made = 0
        self.pillars = []       # pillars on or near the screen, left to right
        self._add_pillars()
        # distance until the last pillar is fully behind the agents
        self._course_distance = (self.FIRST_PILLAR_X + (course_length - 1) * self.PILLAR_SPACING
                                 + self.pillars[0].pillar_width - Agent(None).x)

    def _add_pillars(self):
        while self._pillars_made < self.course_length:
            x = self.pillars[-1].x + self.PILLAR_SPACING if self.pillars else self.FIRST_PILLAR_X
            if self.pillars and x > self.WIDTH + self.PILLAR_SPACING:
                break
            self.pillars.append(Pillar(x, self.HEIGHT, LEVELS[self.level - 1], self._rng))
            self._pillars_made += 1

    @property
    def alive(self):
        return [agent for agent in self.agents if agent.alive]

    @property
    def finished(self):
        """True when at least one agent completed the course"""
        return self.frame * self.SPEED >= self._course_distance and bool(self.alive)

    @property
    def done(self):
        return self.finished or not self.alive

    @property
    def best(self):
        """The leading agent. Stays the same one for as long as it leads."""
        return max(self.agents, key=lambda agent: agent.progress)

    def step(self):
        """Advance one frame"""
        if self.done:
            return
        alive = self.alive
        for agent in alive:
            agent.update(agent.decide_action(get_state(agent, self.pillars, self.HEIGHT)))
        for pillar in self.pillars:
            pillar.update(self.SPEED)
        self.frame += 1

        passed = self._pillars_made - len(self.pillars)
        passed += sum(p.x + p.pillar_width <= alive[0].x for p in self.pillars)
        for agent in alive:
            if check_collision(agent, self.pillars, self.HEIGHT):
                agent.alive = False
                agent.crashed_at = self.frame
            else:
                agent.score = passed
                agent.progress = min(1.0, self.frame * self.SPEED / self._course_distance)

        if self.pillars[0].x + self.pillars[0].pillar_width < 0 and len(self.pillars) > 1:
            self.pillars.pop(0)
        self._add_pillars()
