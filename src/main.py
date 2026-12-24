"""Watch the evolution: python src/main.py
Watch a saved agent: python src/main.py --replay champion"""
import argparse
import math
import os
import sys
import pygame
from AI.evolution import MODELS_FOLDER, Evolution, load_network, save_genes
from GUI.panel import Panel
from GUI.renderer import Renderer
from simulation.world import LEVELS, World

SPEEDS = [1, 2, 4, 8, 16]       # steps per drawn frame
STEP_TIME = 12                  # most milliseconds of steps per drawn frame, keeps the window responsive
HOLD_FRAMES = 30                # drawn frames that show the end of a course, half a second
COURSE_WIDTH = 1000             # the panel gets the rest of the window

class Replay:
    """Flies one saved network over random courses, one after the other, and counts the completed ones"""
    def __init__(self, network, level):
        self.network = network
        self.level = level
        self.completed = 0
        self.flown = 0
        self._start_course()

    def _start_course(self):
        self.world = World([self.network], level=self.level)

    def step(self):
        """Advance one frame, or start a new course when this one is done (then returns True)"""
        if self.world.done:
            self._start_course()
            return True
        self.world.step()
        if self.world.done:
            self.flown += 1
            self.completed += self.world.finished
        return False


class Viewer:
    """The window: runs an Evolution or a Replay, draws it and handles the keys"""
    def __init__(self, simulation):
        self.simulation = simulation
        self.evolution = simulation if isinstance(simulation, Evolution) else None
        self.speed = SPEEDS[0]
        self.paused = False
        self.auto_next = self.evolution is not None
        self.details = True
        self.skipping = False
        self.hold = 0           # drawn frames left before the next generation or course starts
        self.running = True
        self.message = ""       # shown until the next key

        # start as large as the desktop allows, the user can resize it
        width, height = pygame.display.get_desktop_sizes()[0]
        scale = min(1, width * 0.95 / World.WIDTH, height * 0.85 / World.HEIGHT)
        pygame.display.set_mode((int(World.WIDTH * scale), int(World.HEIGHT * scale)), pygame.RESIZABLE)
        pygame.display.set_caption("flap-agent")
        self.canvas = pygame.Surface((World.WIDTH, World.HEIGHT))
        self.renderer = Renderer(self.canvas.subsurface((0, 0, COURSE_WIDTH, World.HEIGHT)))
        self.panel = Panel(self.canvas.subsurface((COURSE_WIDTH, 0, World.WIDTH - COURSE_WIDTH, World.HEIGHT)))

    def keys(self):
        """What to show on screen: key and what it does"""
        keys = [("Space", "pause"), ("Up / Down", "speed"), ("N", "skip ahead"),
                ("A", f"auto next: {'on' if self.auto_next else 'off'}"),
                ("D", f"details: {'on' if self.details else 'off'}"), ("Q", "quit")]
        return keys + [("S", "save champion")] if self.evolution else keys

    def figures(self):
        """What to show on screen: label and value"""
        world = self.simulation.world
        pillars = ("Pillars passed", f"{world.best.score} / {world.course_length}")
        gap = ("Gap height", f"{LEVELS[world.level - 1]} px")
        if not self.evolution:
            return [pillars, ("Completed", f"{self.simulation.completed} / {self.simulation.flown}"), gap]
        agents = len(world.agents)
        finishers = [h["finishers"] for h in self.evolution.history if h["level"] == world.level]
        finishers.append(len(world.alive) if world.finished else 0)
        needed = math.ceil(self.evolution.PASS_SHARE * agents)
        return [("Generation", str(self.evolution.generation)), ("Alive", f"{len(world.alive)} / {agents}"), pillars,
                gap, ("Most finishers", f"{max(finishers)} / {needed}")]

    def result(self):
        """The end of a course: title, value and hint"""
        world = self.simulation.world
        value = f"{world.best.score} / {world.course_length} pillars"
        if self.evolution and world.finished:
            value = f"{len(world.alive)} / {len(world.agents)} agents"
        return "Completed" if world.finished else "Crashed", value, "N: next"

    def press(self, key):
        self.message = ""
        if key == pygame.K_q:
            self.running = False
        elif key in (pygame.K_UP, pygame.K_DOWN):
            i = SPEEDS.index(self.speed) + (1 if key == pygame.K_UP else -1)
            self.speed = SPEEDS[max(0, min(i, len(SPEEDS) - 1))]
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_a:
            self.auto_next = not self.auto_next
        elif key == pygame.K_d:
            self.details = not self.details
        elif key == pygame.K_n:
            if self.simulation.world.done:
                self.start_next()
            else:
                self.skipping = True
        elif key == pygame.K_s and self.evolution:
            self.save_best()

    def save_best(self):
        """Save the best agent of the last completed generation, which is the one on screen when it is done"""
        evolution = self.evolution
        generation, level, genes = evolution.generation, evolution.level, evolution.world.best.neural_agent.genes
        if not evolution.world.done:
            if not evolution.history:
                self.message = "Nothing to save before generation 1 ends"
                return
            generation, level, genes = generation - 1, evolution.history[-1]["level"], evolution.champion
        name = f"generation-{generation}"
        try:
            save_genes(MODELS_FOLDER / f"{name}.npz", evolution.layer_sizes, genes, level)
        except OSError as error:
            self.message = f"Could not save: {error.strerror}"
        else:
            self.message = f"Saved: --replay {name}"
            print(replay_command(name), flush=True)

    def start_next(self):
        self.simulation.step()
        self.skipping = False

    def advance(self):
        """Run the steps of one drawn frame. Stops at the end and the start of a course, so both are seen."""
        if self.paused and not self.skipping:
            return
        if self.simulation.world.done:
            if self.auto_next and (self.skipping or not self.hold):
                self.start_next()
            else:
                self.skipping = False
                self.hold = max(0, self.hold - 1)
            return
        end = pygame.time.get_ticks() + STEP_TIME
        steps = 0
        while (self.skipping or steps < self.speed) and pygame.time.get_ticks() < end:
            steps += 1
            self.simulation.step()
            if self.simulation.world.done:
                self.hold = HOLD_FRAMES
                break

    def draw(self):
        world = self.simulation.world
        self.renderer.draw(world)
        if world.done and not self.auto_next:
            self.renderer.draw_result(*self.result())
        status = "skipping" if self.skipping else "paused" if self.paused else f"speed {self.speed}x"
        self.panel.draw(world, self.evolution, self.figures(), status, self.message, self.keys(), self.details)

        # fit the picture into the window, keeping its shape
        window = pygame.display.get_surface()
        picture = self.canvas.get_rect().fit(window.get_rect())
        window.fill((0, 0, 0))
        window.blit(pygame.transform.smoothscale(self.canvas, picture.size), picture)
        pygame.display.flip()

    def run(self):
        clock = pygame.time.Clock()
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    self.press(event.key)
            self.advance()
            self.draw()
            clock.tick(60)


def replay_command(name):
    """What to type in the folder the program was started from"""
    script = os.path.abspath(__file__)
    try:
        script = min(script, os.path.relpath(script), key=len)
    except ValueError:      # started from another drive
        pass
    script = script.replace("\\", "/")
    return f'python "{script}" --replay {name}' if " " in script else f"python {script} --replay {name}"

def find_agent(name):
    """The file for a path, or for a name from the models folder, with or without .npz"""
    for path in (name, f"{name}.npz", MODELS_FOLDER / name, MODELS_FOLDER / f"{name}.npz"):
        if os.path.isfile(path):
            return path
    sys.exit(f"There is no saved agent {name}. The saved ones are in {MODELS_FOLDER}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", metavar="AGENT",
                        help="watch a saved agent instead of the evolution: a file, or its name in the models folder")
    args = parser.parse_args()

    if args.replay:
        path = find_agent(args.replay)
        try:
            simulation = Replay(*load_network(path))
        except (OSError, ValueError):
            sys.exit(f"{path} is not a saved agent")
    else:
        simulation = Evolution(course_length=30)  # as in train.py

    pygame.init()
    Viewer(simulation).run()
    pygame.quit()

if __name__ == "__main__":
    main()
