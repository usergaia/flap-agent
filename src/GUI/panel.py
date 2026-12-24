import pygame
from simulation.rules import STATE_LABELS, get_state
from GUI.renderer import ALIVE_COLOR, CRASHED_COLOR, LEADER_COLOR
from GUI.text import TEXT, write
from simulation.world import LEVELS

SURFACE = (255, 255, 255)
SOFT_TEXT = (102, 102, 102)
PALE_TEXT = (190, 190, 190)
LINE = (225, 225, 225)
POSITIVE = (0, 138, 23)
NEGATIVE = (236, 70, 71)

def blend(color, amount):
    """From the surface (amount 0) to the full color (amount 1)"""
    return [round(s + (c - s) * amount) for s, c in zip(SURFACE, color)]

def percent(share):
    """Rounded down, so that 100% means completed"""
    return f"{int(share * 100)}%"

class Panel:
    """The state of the simulation and the leader's network. Details are the activations and the fitness chart."""
    MARGIN = 24

    def __init__(self, screen):
        self.screen = screen
        self.left = self.MARGIN
        self.right = screen.get_width() - self.MARGIN

    def draw(self, world, evolution, figures, status, message, keys, details):
        self.screen.fill(SURFACE)
        self.draw_title(world, evolution)
        write(self.screen, status, self.right, 34, 36, SOFT_TEXT, "right")
        y = self.draw_figures(figures, 78)
        self.draw_progress(world.best.progress, y)
        if evolution:
            self.draw_legend([(LEADER_COLOR, "leader"), (ALIVE_COLOR, "alive"), (CRASHED_COLOR, "crashed")], y + 26)
        write(self.screen, "Leader's network" if evolution else "Network", self.left, 232, 24)
        write(self.screen, "-".join(map(str, world.best.neural_agent.layer_sizes)), self.right, 232, 20, SOFT_TEXT, "right")
        self.draw_network(world, pygame.Rect(self.left, 248, self.right - self.left, 230), details)
        self.draw_legend([(POSITIVE, "positive"), (NEGATIVE, "negative")], 496)
        if evolution and details:
            self.draw_history(evolution.history, pygame.Rect(self.left + 44, 560, self.right - self.left - 44, 100))
        write(self.screen, message, self.left, 712, 20)
        self.draw_keys(keys)

    def draw_title(self, world, evolution):
        if not evolution:
            write(self.screen, f"Replay, level {world.level}", self.left, 34, 48)
        elif evolution.learned:     # green: time to save the champion
            pygame.draw.rect(self.screen, POSITIVE, (self.left, 12, 290, 44), border_radius=8)
            write(self.screen, f"{len(LEVELS)} of {len(LEVELS)} passed", self.left + 145, 35, 48, SURFACE, "center")
        else:
            write(self.screen, f"Level {world.level} of {len(LEVELS)}", self.left, 34, 48)

    def draw_figures(self, figures, y):
        """Three in a row. Returns the height below them."""
        for i, (label, value) in enumerate(figures):
            x = self.left + i % 3 * 155
            write(self.screen, label, x, y + i // 3 * 54, 20, SOFT_TEXT)
            write(self.screen, value, x, y + 24 + i // 3 * 54, 36)
        return y + 44 + (len(figures) - 1) // 3 * 54

    def draw_progress(self, progress, y):
        bar = pygame.Rect(self.left, y, self.right - self.left, 8)
        pygame.draw.rect(self.screen, LINE, bar, border_radius=4)
        bar.width = round(bar.width * progress)
        pygame.draw.rect(self.screen, LEADER_COLOR, bar, border_radius=4)

    def draw_legend(self, entries, y):
        x = self.left
        for color, name in entries:
            pygame.draw.rect(self.screen, color, (x, y - 6, 12, 12))
            x = write(self.screen, name, x + 18, y, 20, SOFT_TEXT).right + 18

    def draw_network(self, world, area, details):
        leader = world.best
        network = leader.neural_agent
        layers = [layer[0] for layer in network.activations(get_state(leader, world.pillars, world.HEIGHT))]

        left, right = area.left + 135, area.right - 30
        positions = []
        for i, layer in enumerate(layers):
            x = left + (right - left) * i / (len(layers) - 1)
            positions.append([(x, area.top + area.height * (j + 0.5) / len(layer)) for j in range(len(layer))])

        largest = max(abs(weights).max() for weights in network.weights)
        for weights, starts, ends in zip(network.weights, positions, positions[1:]):
            for i, start in enumerate(starts):
                for j, end in enumerate(ends):
                    color = POSITIVE if weights[i][j] > 0 else NEGATIVE
                    width = max(1, round(8 * abs(weights[i][j]) / largest))
                    pygame.draw.line(self.screen, color, start, end, width)

        for layer, places in zip(layers, positions):
            for value, place in zip(layer, places):
                strength = min(1, abs(value))
                pygame.draw.circle(self.screen, SURFACE, place, 22)
                pygame.draw.circle(self.screen, blend(POSITIVE if value > 0 else NEGATIVE, strength), place, 20)
                pygame.draw.circle(self.screen, SOFT_TEXT, place, 20, 1)
                if details:
                    write(self.screen, f"{value:z.2f}", *place, 20, SURFACE if strength > 0.6 else TEXT, "center")

        for label, (x, y) in zip(STATE_LABELS, positions[0]):
            write(self.screen, label, area.left, y, 20)
        # lit for a few frames after each flap, one frame is too short to see
        x, y = positions[-1][0]
        flapped = leader.velocity_y < -4
        if flapped:
            pygame.draw.rect(self.screen, POSITIVE, (x - 30, y - 52, 60, 26), border_radius=6)
        write(self.screen, "flap", x, y - 38, 24, SURFACE if flapped else PALE_TEXT, "center")

    def draw_history(self, history, area):
        write(self.screen, "Fitness", self.left, area.top - 20, 20, SOFT_TEXT)
        for share in (0, 1):
            y = area.bottom - area.height * share
            pygame.draw.line(self.screen, LINE, (area.left, y), (area.right, y))
            write(self.screen, f"{share:.0%}", area.left - 8, y, 20, SOFT_TEXT, "right")
        if not history:
            write(self.screen, "starts when generation 1 ends", *area.center, 20, SOFT_TEXT, "center")
            return
        xs = [area.left + area.width * i / max(1, len(history) - 1) for i in range(len(history))]
        for x, before, after in zip(xs[1:], history, history[1:]):
            if before["level"] != after["level"]:
                pygame.draw.line(self.screen, PALE_TEXT, (x, area.top), (x, area.bottom))
        legend_x = self.right
        for name, color in (("mean", ALIVE_COLOR), ("best", LEADER_COLOR)):
            points = [(x, area.bottom - area.height * h[name]) for x, h in zip(xs, history)]
            if len(points) > 1:
                pygame.draw.lines(self.screen, color, False, points, 2)
            pygame.draw.circle(self.screen, color, points[-1], 4)
            label = f"{name} {percent(history[-1][name])}"
            legend_x = write(self.screen, label, legend_x, area.top - 20, 20, align="right").left - 12
            pygame.draw.circle(self.screen, color, (legend_x, area.top - 20), 5)
            legend_x -= 16
        y = area.bottom + 16
        write(self.screen, "1", area.left, y, 20, SOFT_TEXT)
        if len(history) > 1:
            write(self.screen, str(history[-1]["generation"]), area.right, y, 20, SOFT_TEXT, "right")
        if history[-1]["level"] > 1:
            write(self.screen, "| level up", area.centerx + 20, y, 20, SOFT_TEXT, "center")

    def draw_keys(self, keys):
        pygame.draw.line(self.screen, LINE, (self.left, 730), (self.right, 730))
        for i, (key, action) in enumerate(keys):
            x, y = self.left + i % 3 * 155, 746 + i // 3 * 20
            x = write(self.screen, key, x, y, 20).right + 6
            write(self.screen, action, x, y, 20, SOFT_TEXT)
