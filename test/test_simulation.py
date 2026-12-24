"""Run with: python test/test_simulation.py"""
import os
import sys
import tempfile
import unittest
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pygame
from AI.neural_agent import NeuralAgent
from AI.evolution import Evolution, load_network, save_genes
from GUI.renderer import Renderer
from simulation.world import LEVELS, World

class Pilot:
    """Stands in for a network: flaps by a fixed rule"""
    def __init__(self, rule):
        self.rule = rule

    def forward(self, state):
        return [[float(self.rule(state))]]

never = Pilot(lambda state: False)
always = Pilot(lambda state: True)
skilled = Pilot(lambda state: state[4] < 0.05)  # flap when close to the gap's bottom edge

def fly(world):
    while not world.done:
        world.step()
    return world

class WorldTest(unittest.TestCase):
    def test_floor_and_ceiling_kill(self):
        for pilot in (never, always):
            world = fly(World([pilot], seed=1))
            self.assertLess(world.frame, 100)
            self.assertEqual(world.agents[0].score, 0)

    def test_pillars_kill(self):
        # stay low when the first gap is high, and high when it is low
        for seed in range(10):
            gap_y = World([never], seed=seed).pillars[0].gap_y
            height = 0.5 if gap_y < 300 else -0.7
            world = fly(World([Pilot(lambda state: state[0] > height)], seed=seed))
            agent, pillar = world.agents[0], world.pillars[0]
            self.assertEqual((agent.score, agent.crashed_at), (0, world.frame))
            self.assertTrue(0 < agent.y < World.HEIGHT - agent.size)
            self.assertTrue(pillar.x < agent.x + agent.size <= pillar.x + World.SPEED)

    def test_every_course_can_be_finished(self):
        for level in range(1, len(LEVELS) + 1):
            for seed in range(10):
                world = fly(World([skilled], course_length=30, seed=seed, level=level))
                self.assertEqual(world.pillars[-1].gap_height, LEVELS[level - 1])
                self.assertTrue(world.finished, f"level {level}, course {seed} ended at {world.agents[0].score}")
                self.assertEqual(world.agents[0].score, 30)
                self.assertEqual(world.agents[0].progress, 1)

    def test_seed_decides_the_course(self):
        gaps = [[p.gap_y for p in World([never], seed=s).pillars] for s in (1, 1, 2)]
        self.assertEqual(gaps[0], gaps[1])
        self.assertNotEqual(gaps[0], gaps[2])

    def test_drawing_does_not_change_the_world(self):
        world = World([skilled], seed=1)
        before = (world.agents[0].y, [p.x for p in world.pillars])
        Renderer(pygame.Surface((World.WIDTH, World.HEIGHT))).draw(world)
        self.assertEqual(before, (world.agents[0].y, [p.x for p in world.pillars]))

class EvolutionTest(unittest.TestCase):
    def test_saved_network_acts_the_same(self):
        genes = np.random.default_rng(0).uniform(-1, 1, NeuralAgent.gene_count([5, 4, 3, 1]))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "network.npz")
            save_genes(path, [5, 4, 3, 1], genes, level=3)
            network, level = load_network(path)
        self.assertEqual(level, 3)
        np.testing.assert_array_equal(network.genes, genes)
        x = np.linspace(-1, 1, 5)
        np.testing.assert_array_equal(network.forward(x),
                                      NeuralAgent.from_genes([5, 4, 3, 1], genes).forward(x))

    def test_other_files_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "file")     # without .npz, the name has to stay as given
            save_genes(path, [5, 4, 3, 1], np.zeros(43))
            with open(path, "rb") as file:
                saved = file.read()
            for content in (b"", b"text", saved[:len(saved) // 2]):
                with open(path, "wb") as file:
                    file.write(content)
                self.assertRaises(ValueError, load_network, path)
            for layer_sizes, genes in (([5, 4, 3, 1], np.zeros(2)), ([3, 1], np.zeros(4))):
                save_genes(path, layer_sizes, genes)
                self.assertRaises(ValueError, load_network, path)

    def test_best_two_survive_unchanged(self):
        evolution = Evolution(population_size=11, course_length=3, seed=0)
        parents, agents = evolution.population, evolution.world.agents
        evolution.run_generation()
        best = np.argsort([-agent.progress for agent in agents], kind="stable")[:2]
        np.testing.assert_array_equal(evolution.population[:2], parents[best])
        np.testing.assert_array_equal(evolution.champion, parents[best[0]])
        self.assertEqual(evolution.population.shape, parents.shape)
        self.assertFalse(np.isin(evolution.population[2:], parents).all())

    def test_files_without_a_level_are_level_1(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "old.npz")
            np.savez(path, layer_sizes=[5, 4, 3, 1], genes=np.zeros(43))
            self.assertEqual(load_network(path)[1], 1)

    def test_levels(self):
        evolution = Evolution(population_size=10, course_length=3, seed=0)
        def end_generation(finishers):
            for i, agent in enumerate(evolution.world.agents):
                agent.progress = 1.0 if i < finishers else 0.5
            evolution.next_generation()
        end_generation(1)
        self.assertEqual((evolution.level, evolution.world.level), (1, 1))
        for level in range(2, len(LEVELS) + 1):
            end_generation(2)
            self.assertEqual((evolution.level, evolution.world.level), (level, level))
            self.assertFalse(evolution.learned)
        end_generation(2)
        self.assertEqual((evolution.level, evolution.learned), (len(LEVELS), True))
        self.assertEqual([h["level"] for h in evolution.history], [1, 1, 2, 3, 4, 5])

    def test_population_learns(self):
        # compare the first and the last generation on the same courses
        def mean_progress(genes):
            networks = [NeuralAgent.from_genes(evolution.layer_sizes, g) for g in genes]
            return np.mean([[agent.progress for agent in fly(World(networks, 10, seed)).agents] for seed in range(5)])

        evolution = Evolution(course_length=10, seed=1)
        before = mean_progress(evolution.population)
        while evolution.level < 3 and evolution.generation <= 60:
            evolution.run_generation()
        self.assertEqual(evolution.level, 3)    # with useless selection it stays at level 1
        self.assertGreater(mean_progress(evolution.population), 3 * before)

if __name__ == "__main__":
    unittest.main()
