"""Run with: python test/test_view.py"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pygame
import main
from AI.evolution import MODELS_FOLDER, Evolution, load_network
from simulation.world import LEVELS, World

CHAMPION = MODELS_FOLDER / "champion.npz"

class ViewerTest(unittest.TestCase):
    def setUp(self):
        self.models = Path(self.enterContext(tempfile.TemporaryDirectory())) / "models"
        self.enterContext(mock.patch("main.MODELS_FOLDER", self.models))
        self.printed = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        pygame.init()
        self.evolution = Evolution(population_size=10, course_length=3, seed=1)
        self.viewer = main.Viewer(self.evolution)
        self.champion = load_network(CHAMPION)[0]

    def draw(self, frames=1):
        """Returns the texts on the last drawn frame"""
        for _ in range(frames):
            self.viewer.advance()
            with (mock.patch("GUI.panel.write", wraps=main.Panel.draw.__globals__["write"]) as panel,
                  mock.patch("GUI.renderer.write", wraps=main.Renderer.draw.__globals__["write"]) as course):
                self.viewer.draw()
        return [call.args[1] for call in panel.call_args_list + course.call_args_list]

    def skip(self):
        self.viewer.press(pygame.K_n)
        while self.viewer.skipping:
            self.draw()

    def let_champions_fly(self, agents):
        world = World([self.champion] * agents, course_length=3, seed=1)
        self.viewer.simulation.world = world
        return world

    def test_skip_ends_the_generation(self):
        self.viewer.press(pygame.K_SPACE)
        self.skip()
        self.assertEqual((self.evolution.generation, self.evolution.world.frame), (2, 0))
        self.assertTrue(self.viewer.paused)

    def test_speed_and_pause(self):
        self.viewer.press(pygame.K_UP)
        self.viewer.advance()
        self.assertEqual(self.evolution.world.frame, 2)
        self.viewer.press(pygame.K_SPACE)
        self.viewer.advance()
        self.assertEqual(self.evolution.world.frame, 2)

    def test_auto_next_shows_the_end_for_a_moment(self):
        world = self.let_champions_fly(10)
        self.viewer.speed = 16
        while not world.done:
            texts = self.draw()
        self.assertIn("3 / 3", texts)
        self.assertNotIn("Completed", texts)
        self.viewer.press(pygame.K_SPACE)
        self.draw(2 * main.HOLD_FRAMES)
        self.viewer.press(pygame.K_SPACE)
        self.draw(main.HOLD_FRAMES)
        self.assertIs(self.evolution.world, world)
        self.draw()
        self.assertIsNot(self.evolution.world, world)

    def test_without_auto_next_the_end_stays(self):
        for simulation, agents in ((self.evolution, 10), (main.Replay(self.champion, 5), 1)):
            for speed in (1, 16):
                self.viewer = main.Viewer(simulation)
                self.viewer.auto_next = False
                self.viewer.speed = speed
                world = self.let_champions_fly(agents)
                while not world.done:
                    self.viewer.advance()
                texts = self.draw(3 * main.HOLD_FRAMES)
                self.assertIs(simulation.world, world)
                self.assertIn("N: next", texts)
                self.assertIn("Completed", texts)
                self.assertIn("3 / 3", texts)
                self.viewer.press(pygame.K_n)
                self.assertIsNot(simulation.world, world)
                self.assertNotIn("N: next", self.draw())

    def test_skip_without_auto_next_stops_at_the_end(self):
        self.viewer.press(pygame.K_a)
        world = self.evolution.world
        self.skip()
        self.assertTrue(world.done)
        self.assertIs(self.evolution.world, world)
        self.viewer.press(pygame.K_a)
        self.draw(main.HOLD_FRAMES + 1)
        self.assertIsNot(self.evolution.world, world)

    def test_replay_counts_and_changes_courses(self):
        self.viewer = main.Viewer(main.Replay(self.champion, 5))
        self.assertFalse(self.viewer.auto_next)
        gaps = set()
        for _ in range(3):
            self.assertEqual(self.viewer.simulation.world.level, 5)
            gaps.add(self.viewer.simulation.world.pillars[0].gap_y)
            self.skip()
            self.draw(5)
            self.viewer.press(pygame.K_n)
        self.assertEqual(len(gaps), 3)
        self.assertEqual((self.viewer.simulation.completed, self.viewer.simulation.flown), (3, 3))
        self.assertIn("3 / 3", self.draw())

    def test_save(self):
        self.viewer.press(pygame.K_s)
        self.assertFalse(self.models.exists())
        self.skip()
        self.evolution.level = 2    # the saved agent flew level 1
        self.viewer.press(pygame.K_s)
        network, level = load_network(self.models / "generation-1.npz")
        self.assertEqual((network.genes.tolist(), level), (self.evolution.champion.tolist(), 1))
        self.assertIn("--replay generation-1\n", self.printed.getvalue())

    def test_save_at_the_end_takes_the_agent_on_screen(self):
        self.viewer.auto_next = False
        self.skip()
        self.viewer.press(pygame.K_s)
        saved = load_network(self.models / "generation-1.npz")[0].genes.tolist()
        self.viewer.press(pygame.K_n)
        self.assertEqual(saved, self.evolution.champion.tolist())

    def test_find_agent(self):
        self.skip()
        self.viewer.press(pygame.K_s)
        path = self.models / "generation-1.npz"
        for name in ("generation-1", "generation-1.npz", str(path), str(path.with_suffix(""))):
            self.assertTrue(os.path.samefile(main.find_agent(name), path))
        self.assertRaises(SystemExit, main.find_agent, "generation-2")

    def test_figures(self):
        def end_generation(finishers):
            for i, agent in enumerate(self.evolution.world.agents):
                agent.progress = 1.0 if i < finishers else 0.5
            self.evolution.next_generation()
            return self.draw()
        self.assertIn("0 / 2", self.draw())
        self.assertIn("1 / 2", end_generation(1))
        self.assertIn("1 / 2", end_generation(0))   # the most of any generation on this level
        for level in range(2, len(LEVELS) + 1):
            texts = end_generation(2)
            self.assertTrue({f"Level {level} of 5", f"{LEVELS[level - 1]} px", "0 / 2"} <= set(texts))
        for finishers in (2, 0):
            self.assertIn("5 of 5 passed", end_generation(finishers))

    def test_saving_hides_nothing(self):
        self.skip()
        self.viewer.press(pygame.K_SPACE)
        before = self.draw()
        self.viewer.press(pygame.K_s)
        after = self.draw()
        self.assertIn("Fitness", after)
        self.assertEqual([t for t in after if t != "Saved: --replay generation-1"], [t for t in before if t])

if __name__ == "__main__":
    unittest.main()
