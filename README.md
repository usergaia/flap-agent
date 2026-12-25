# flap-agent

A simulation of evolution: 50 agents learn to fly through the gaps between pillars. Nobody shows them how.
Each agent is steered by a small neural network, and a genetic algorithm breeds better networks from generation
to generation.

![From random weights in generation 1 to all levels passed](docs/demo.gif)

## Quick start

Needs Python 3.11 or newer (tested with 3.12).

    python -m venv venv
    venv\Scripts\activate            (Linux and macOS: source venv/bin/activate)
    pip install -r requirements.txt
    python src/main.py

| Command | What it does |
|---|---|
| `python src/main.py` | Watch the evolution live |
| `python src/main.py --replay champion` | Watch a saved agent on random courses: a name from `models/`, or a path |
| `python src/train.py` | Train without a window (usually under a minute) and replace `models/champion.npz` |

## Reading the screen

![The live view](docs/screenshot.png)

- **Course:** orange is the leader, blue is alive, grey has crashed. The two lines show the gap edges the leader senses.
- **Most finishers:** the most agents that finished the course in one generation of this level. At 10 the next level starts.
- **Network:** circles are activations, lines are weights. Green is positive, red is negative, thicker is larger.
- **Fitness:** the share of the course completed, best and mean of each generation. The mean drops at a level-up,
  because the same weights now face a harder course.

**When the title turns green, all levels are passed:** press S to save the champion, then Q to quit.

| Key | |
|---|---|
| Space | Pause |
| Up / Down | Faster / slower, 1x to 16x |
| N | Skip to the end of the course, or on to the next one |
| A | Auto next on / off. When off, the end of each course stays on screen until you press N |
| D | Details on / off: activation values and the fitness chart |
| S | Save the best agent of the last completed generation to `models/` |
| Q | Quit |

## How it works

**Network.** Feedforward, 5-4-3-1, tanh in the hidden layers and a sigmoid output. 60 times per second it gets the
y position, the y velocity, the distance to the far edge of the next pillar and the offsets to the top and bottom of
its gap. Above 0.5 the agent flaps. There is no backpropagation: the 43 weights and biases are the agent's genes.

**Genetic algorithm.** Every generation flies a new random course, so agents can't memorize one.

| Step | |
|---|---|
| Fitness | Share of the course completed before crashing |
| Selection | Remainder stochastic sampling: twice the average fitness gives two places among the parents |
| Crossover | Two random parents swap each gene with a chance of 60% |
| Mutation | Each gene has a chance of 30% to change by up to ±2 |
| Elitism | The best two agents survive unchanged |

**Levels.** The gaps shrink from 200 to 180, 160, 140 and 120 px. All five levels usually take 30 to 90 generations.
The included champion finished 200 of 200 unseen courses on level 5.

## Project structure

    src/
      main.py           the window: live evolution and replay
      train.py          training without a window
      AI/               the neural network and the genetic algorithm
      simulation/       the game: agent, pillars, rules, levels
      GUI/              drawing the course and the panel
    models/             saved agents
    test/               python test/test_simulation.py, python test/test_view.py

`simulation/` knows nothing about the AI or the window, so the same rules run in training and on screen.

## Credit

The idea and the genetic algorithm follow [Applying_EANNs](https://github.com/ArztSamuel/Applying_EANNs) by
Samuel Arzt.

## License

[MIT](LICENSE)
