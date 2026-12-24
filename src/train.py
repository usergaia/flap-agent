"""Train without a window until all levels are passed, and save the champion: python src/train.py"""
import argparse
from AI.evolution import MODELS_FOLDER, Evolution, load_network, save_genes
from simulation.world import World

def finish_rate(network, level, courses=20, course_length=50):
    """Share of never-seen courses the network completes"""
    finished = 0
    for i in range(courses):
        world = World([network], course_length, seed=f"unseen-{i}", level=level)
        while not world.done:
            world.step()
        finished += world.finished
    return finished / courses

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=150, help="stop here even if levels are left")
    parser.add_argument("--population", type=int, default=50)
    parser.add_argument("--course-length", type=int, default=30, help="pillars per course")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", default=str(MODELS_FOLDER / "champion.npz"))
    args = parser.parse_args()
    if args.generations < 1 or args.course_length < 1 or args.population < 3:
        parser.error("needs at least 1 generation, 1 pillar and a population of 3")

    evolution = Evolution(args.population, args.course_length, args.seed)
    while not evolution.learned and evolution.generation <= args.generations:
        evolution.run_generation()
        h = evolution.history[-1]
        print(f"generation {h['generation']:3}  level {h['level']}  best {int(h['best'] * 100):3}%  mean {h['mean']:4.0%}  "
              f"pillars {h['score']:3}  finishers {h['finishers']}/{args.population}", flush=True)

    save_genes(args.out, evolution.layer_sizes, evolution.champion, h["level"])
    rate = finish_rate(*load_network(args.out))
    print(f"Saved {args.out}. It finishes {rate:.0%} of 20 unseen courses at level {h['level']}.")

if __name__ == "__main__":
    main()
