import os
from pathlib import Path
import numpy as np
from AI.neural_agent import NeuralAgent
from simulation.world import LEVELS, World

LAYER_SIZES = [5, 4, 3, 1]
MODELS_FOLDER = Path(__file__).resolve().parents[2] / "models"

class Evolution:
    """
    Every agent's genes are the weights and biases of its network. Each generation flies
    a new random course; the share of the course completed is the agent's evaluation.
    When enough agents finish, the next generation moves up a level, to narrower gaps.
    """
    ELITES = 2              # 2 best genes survive unchanged
    SWAP_CHANCE = 0.6       # crossover: chance to swap a gene between two parents
    MUTATION_CHANCE = 0.3   # per gene
    MUTATION_AMOUNT = 2.0   # largest change of a mutated gene
    PASS_SHARE = 0.2        # share of agents that has to finish to pass a level

    def __init__(self, population_size=50, course_length=50, seed=None, layer_sizes=LAYER_SIZES):
        self.layer_sizes = list(layer_sizes)
        self.course_length = course_length
        self.rng = np.random.default_rng(seed)
        self.generation = 1
        self.level = 1
        self.learned = False    # True once the last level is passed
        self.history = []   # one dict per completed generation: generation, level, best, mean, score, finishers
        self.champion = None    # genes of the best agent of the last completed generation
        genes = self.rng.uniform(-1, 1, (population_size, NeuralAgent.gene_count(self.layer_sizes)))
        self._start_generation(genes)

    def _start_generation(self, genes):
        self.population = genes
        networks = [NeuralAgent.from_genes(self.layer_sizes, g) for g in genes]
        self.world = World(networks, self.course_length, seed=int(self.rng.integers(2**31)), level=self.level)

    def step(self):
        """Advance one frame, or start the next generation when this one is done (then returns True)"""
        if self.world.done:
            self.next_generation()
            return True
        self.world.step()
        return False

    def run_generation(self):
        while not self.step():
            pass

    def next_generation(self):
        evaluations = np.array([agent.progress for agent in self.world.agents])
        order = np.argsort(-evaluations, kind="stable")
        ranked, evaluations = self.population[order], evaluations[order]
        self.champion = ranked[0].copy()
        self.history.append({
            "generation": self.generation,
            "level": self.level,
            "best": float(evaluations[0]),
            "mean": float(evaluations.mean()),
            "score": max(agent.score for agent in self.world.agents),
            "finishers": int((evaluations >= 1).sum()),
        })
        if self.history[-1]["finishers"] >= self.PASS_SHARE * len(evaluations):
            if self.level < len(LEVELS):
                self.level += 1
            else:
                self.learned = True
        self.generation += 1
        self._start_generation(self._mutate(self._recombine(ranked, self._select(evaluations))))

    def _select(self, evaluations):
        """Remainder stochastic sampling: an agent twice as good as average gets two places"""
        fitness = evaluations / max(evaluations.mean(), 1e-9)
        places = fitness.astype(int) + (self.rng.random(len(fitness)) < fitness % 1)
        parents = np.repeat(np.arange(len(fitness)), places)
        return parents if len(parents) >= 2 else np.array([0, 1])

    def _recombine(self, ranked, parents):
        children = list(ranked[:self.ELITES])
        while len(children) < len(ranked):
            a, b = ranked[self.rng.choice(parents, 2, replace=False)]
            swap = self.rng.random(len(a)) < self.SWAP_CHANCE
            children += [np.where(swap, b, a), np.where(swap, a, b)]
        return np.array(children[:len(ranked)])

    def _mutate(self, genes):
        mutated = self.rng.random(genes.shape) < self.MUTATION_CHANCE
        mutated[:self.ELITES] = False
        return genes + mutated * self.rng.uniform(-self.MUTATION_AMOUNT, self.MUTATION_AMOUNT, genes.shape)


def save_genes(path, layer_sizes, genes, level=1):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as file:  # given a name, numpy would add .npz to it
        np.savez(file, layer_sizes=layer_sizes, genes=genes, level=level)

def load_network(path):
    """Returns the network and the level it flew. Raises OSError when the file cannot be read, ValueError when it is not a saved agent"""
    try:
        with open(path, "rb") as file, np.load(file) as data:
            network = NeuralAgent.from_genes(data["layer_sizes"].tolist(), data["genes"])
            level = int(data["level"]) if "level" in data else 1    # older files have no level
        network.forward(np.zeros(LAYER_SIZES[0]))
        LEVELS[level - 1]
        return network, level
    except OSError:
        raise
    except Exception as error:  # numpy raises many kinds for damaged files
        raise ValueError(f"{path} is not a saved agent") from error
