# Maze Runner: Training a Q-Learning Agent

A tabular Q-learning agent learns the shortest route (84 steps) through a 25x25 maze by trial and error.

## Files

| File | Purpose |
|---|---|
| `MazeRunner_qlearning.py` | Maze, agent, training and greedy evaluation |
| `maze_viz.py` | Before/after figure, learning curves, value heatmaps, policy and visit maps, GIF |
| `maze_experiments.py` | Experiments A-F (5 seeds per setting) |
| `maze_grid.py` | 41x41 maze used in experiment F |

## Installation and env

Requires Python 3 and activating venv

    python3 -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install numpy matplotlib pillow

## Execution

Run from the project folder.

| Command | Output |
|---|---|
|`source .venv/bin/activate`|enviroment
| `python MazeRunner_qlearning.py` | Results before and after training |
| `python maze_viz.py` | Four figures and `agent_walk.gif` in `figures/` |
| `python MazeExperiments.py all` | Experiments A-F, plots in `figures/`, `results/summary.csv` |
| `python MazeExperiments.py A` | One experiment group (A-F) |
| `python MazeExperiments.py report` | Rebuilds plots and summary from saved results |

The full experiment run takes several minutes. It saves after every seed, so running the same command again resumes it. Delete `results/` to start fresh after changing a setting.

## Demonstration

Untrained, the agent chooses randomly among tied zero Q-values and does not reach the goal within 500 steps. After 3000 training episodes (with $\alpha=0.5$, $\gamma=0.99$, and $\varepsilon$ decaying from $1.0$ to $0.05$ at rate $0.999$), it reaches the goal in 84 steps, the shortest possible path (returning $83 \times (-1) + 100 = +17$).

See `figures/fig1_before_after_path.png` for a side-by-side comparison and `figures/agent_walk.gif` for an animated walkthrough.

## Visualizations

Running `python maze_viz.py` and `python MazeExperiments.py all` generates the following outputs in `figures/`:

| Output | Description |
|---|---|
| `fig1_before_after_path.png` | Greedy path before training (random walk, >500 steps) vs. after training (84 steps) |
| `fig2_learning_curves.png` | Total reward, steps per episode (log scale), and rolling 50-episode success rate over 3000 episodes |
| `fig3_value_heatmaps.png` | Backward propagation of max Q-values across the maze after 10, 100, 1000, and 3000 episodes |
| `fig4_policy_and_visits.png` | Learned greedy policy arrows and log-scaled cell visit counts (episodes 1-100 vs. 1001-3000) |
| `agent_walk.gif` | Animated greedy traversal of the trained agent from `(1,1)` to `(23,23)` |
| `exp_A.png` - `exp_F.png` | Learning speed and convergence episode comparisons across hyperparameter ablations A-F |

## Technical Report & Key Findings

The full technical report (`Maze Runner Training a Q-Learning Agent.pdf`) details the Bellman update, reward design (`-1` per step, `+100` at goal), hyperparameter choices, and ablation results across 5 random seeds:

* **Baseline (`alpha=0.5`, `gamma=0.99`, `decay=0.999`):** Converged to the optimal 84-step path on 5/5 seeds in $64 \pm 4$ episodes.
* **Learning rate & discount:** Higher $\alpha$ converged faster in this deterministic grid ($56 \pm 4$ episodes at $\alpha=1.0$ vs. $638 \pm 23$ at $\alpha=0.05$). $\gamma=0.5$ failed to converge ($0/5$) because the goal reward vanished over an 84-step horizon.
* **Reward & initialization:** The `-1` step penalty and zero-initialized Q-table (optimistic initialization) drove fast exploration; sparse rewards (`0/+100`) or `Q_init = -100` slowed convergence to $436 \pm 84$ episodes, while adding Manhattan distance shaping accelerated it to $40 \pm 0$ episodes.
* **Generalization:** Because the Q-table is indexed by `(row, col)` without local wall features, a table trained on one 25x25 maze achieved `0/5` transfer on an unseen 25x25 layout.