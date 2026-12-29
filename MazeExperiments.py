"""
Section 4 experiments.

Usage:   python maze_experiments.py A          run one group (A..F)
         python maze_experiments.py all        run every group
         python maze_experiments.py report     make summary.csv + plots from saved results

Groups: A learning rate | B discount factor | C exploration | D reward structure
        E break-it experiments | F maze size and transfer
Every setting is run with 5 seeds. Results are saved in results/<group>.json
"""
import os
import sys
import json
import random
import csv
import time
from collections import deque
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import MazeRunner_qlearning as m

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
EVAL_EVERY = 10          # evaluate the greedy policy every 10 training episodes

# ---------------------------------------------------------------- mazes
M15 = """
111111111111111
101000000000001
101111101011111
101000101000001
101010111110101
100000000010101
111111111010001
100000001010101
101011111010101
101000001010001
101110101011101
100010100010001
101010111110101
101000000000101
111111111111111
"""


def MakeMaze(n, loops, seed):
    """Wilson's algorithm on an n x n cell graph + `loops` extra edges -> (2n+1)x(2n+1) grid."""
    rng = random.Random(seed)
    cells = [(r, c) for r in range(n) for c in range(n)]
    inTree = {rng.choice(cells)}
    edges = set()
    for first in cells:
        if first in inTree:
            continue
        nxt = {}
        u = first
        while u not in inTree:
            nb = [(u[0] + dr, u[1] + dc) for dr, dc in m.MOVES if 0 <= u[0] + dr < n and 0 <= u[1] + dc < n]
            nxt[u] = rng.choice(nb)
            u = nxt[u]
        u = first
        while u not in inTree:
            inTree.add(u)
            edges.add(frozenset((u, nxt[u])))
            u = nxt[u]
    extra = [frozenset(((r, c), (r + dr, c + dc))) for r in range(n) for c in range(n)
             for dr, dc in [(1, 0), (0, 1)] if r + dr < n and c + dc < n]
    extra = [e for e in extra if e not in edges]
    rng.shuffle(extra)
    edges |= set(extra[:loops])
    grid = np.ones((2 * n + 1, 2 * n + 1), dtype=int)
    for r in range(n):
        for c in range(n):
            grid[2 * r + 1][2 * c + 1] = 0
    for e in edges:
        (a, b), (c, d) = tuple(e)
        grid[a + c + 1][b + d + 1] = 0
    return grid


def Parse(text):
    return np.array([list(map(int, row)) for row in text.split()])


from maze_grid import GRID as G41, START as S41, GOAL as GL41

MAZES = {
    "15": (Parse(M15), (1, 1), (13, 13)),
    "25": (m.maze.copy(), (1, 1), (23, 23)),
    "25b": (MakeMaze(12, 6, 123), (1, 1), (23, 23)),      # a different 25x25 layout (for the transfer test)
    "41": (np.array(G41), S41, GL41),
}


def Shortest(mz, s, g):
    dist = {s: 0}
    q = deque([s])
    while q:
        r, c = q.popleft()
        for dr, dc in m.MOVES:
            nxt = (r + dr, c + dc)
            if mz[nxt[0]][nxt[1]] == 0 and nxt not in dist:
                dist[nxt] = dist[(r, c)] + 1
                q.append(nxt)
    return dist[g]


# ---------------------------------------------------------------- settings
BASE = dict(alpha=0.5, gamma=0.99, eps_start=1.0, eps_min=0.05, eps_decay=0.999,
            step=-1, goal=100, qinit=0.0, shaping=0.0, maze="25", evalMaze=None, episodes=3000)

NOEXPLORE = dict(eps_start=0.0, eps_min=0.0, eps_decay=1.0)

GROUPS = {
    "A": [("alpha=" + str(a), dict(alpha=a)) for a in [0.05, 0.1, 0.3, 0.5, 1.0]],
    "B": [("gamma=" + str(g), dict(gamma=g)) for g in [0.5, 0.8, 0.9, 0.95, 0.99, 1.0]],
    "C": [("decay=0.99", dict(eps_decay=0.99)),
          ("decay=0.995", dict(eps_decay=0.995)),
          ("decay=0.999 (base)", dict(eps_decay=0.999)),
          ("decay=0.9995", dict(eps_decay=0.9995)),
          ("floor=0", dict(eps_min=0.0)),
          ("floor=0.2", dict(eps_min=0.2)),
          ("no exploration", NOEXPLORE)],
    "D": [("step -1, goal +100 (base)", dict()),
          ("step 0, goal +100 (sparse)", dict(step=0)),
          ("step -1, goal 0", dict(goal=0)),
          ("step -20, goal +1000", dict(step=-20, goal=1000)),
          ("step -1, goal +10000", dict(goal=10000)),
          ("step -1 + distance bonus", dict(shaping=1.0))],
    "E": [("step 0, gamma=1.0", dict(step=0, gamma=1.0)),
          ("Q init -100", dict(qinit=-100.0)),
          ("Q init -100, no exploration", dict(qinit=-100.0, **NOEXPLORE))],
    "F": [("15x15 maze", dict(maze="15")),
          ("25x25 maze (base)", dict(maze="25")),
          ("41x41 maze", dict(maze="41")),
          ("train 25x25, test other 25x25", dict(maze="25", evalMaze="25b"))],
}

origStep = m.Step


def Manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def MakeStep(shaping):
    if shaping == 0:
        return origStep

    def ShapedStep(state, action):
        newstate, r, done = origStep(state, action)
        if not done:
            r += shaping * (Manhattan(state, m.GOAL) - Manhattan(newstate, m.GOAL))
        return newstate, r, done
    return ShapedStep


# ---------------------------------------------------------------- one run
validTable = {}


def SetValidTable(mz):
    """Speed trick only: precompute the valid moves of every open cell (same result as isActionValid)."""
    validTable.clear()
    for r in range(mz.shape[0]):
        for c in range(mz.shape[1]):
            if mz[r][c] == 0:
                validTable[(r, c)] = [a for a in range(4) if mz[r + m.MOVES[a][0]][c + m.MOVES[a][1]] == 0]


m.QAgent.ValidActions = lambda self, state: validTable[state]


def RunOne(cfg, seed):
    mz, s, g = MAZES[cfg["maze"]]
    m.maze, m.START, m.GOAL = mz, s, g
    m.STEP_REWARD, m.GOAL_REWARD = cfg["step"], cfg["goal"]
    m.Step = MakeStep(cfg["shaping"])
    opt = Shortest(mz, s, g)
    m.MAX_STEPS = 3000
    SetValidTable(mz)

    random.seed(seed)
    agent = m.QAgent(cfg["alpha"], cfg["gamma"], cfg["eps_start"], cfg["eps_min"], cfg["eps_decay"])
    agent.Q[:] = cfg["qinit"]

    steps, evals = [], []
    for block in range(cfg["episodes"] // EVAL_EVERY):
        r, st, su = m.TrainAgent(agent, EVAL_EVERY)
        steps += st
        path, ok = m.RunGreedy(agent, 4 * opt)
        evals.append(len(path) - 1 if ok else -1)

    # convergence: first checkpoint from which the greedy path is optimal at every later checkpoint
    conv = None
    if evals[-1] == opt:
        i = len(evals) - 1
        while i > 0 and evals[i - 1] == opt:
            i -= 1
        conv = (i + 1) * EVAL_EVERY

    path, ok = m.RunGreedy(agent, 4 * opt)
    out = dict(seed=seed, opt=opt, eps_to_opt=conv, train_steps=int(sum(steps)),
               final_len=(len(path) - 1 if ok else None), steps=[int(x) for x in steps])

    if cfg["evalMaze"]:                              # transfer test: same Q-table, different layout
        mz2, s2, g2 = MAZES[cfg["evalMaze"]]
        m.maze = mz2
        SetValidTable(mz2)                           # valid moves must come from the NEW maze
        path2, ok2 = m.RunGreedy(agent, 1000)
        out["transfer_ok"] = bool(ok2)
        out["transfer_len"] = len(path2) - 1 if ok2 else None
        out["transfer_opt"] = Shortest(mz2, s2, g2)
    m.Step = origStep
    return out


def RunGroup(name, budget=None):
    """Saves after every seed, so an interrupted run can be resumed by running the same command again.
    budget=None means no time limit (only needed in environments that kill long commands)."""
    start = time.time()
    path = os.path.join(RES, name + ".json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    for label, over in GROUPS[name]:
        cfg = dict(BASE)
        cfg.update(over)
        results.setdefault(label, [])
        for sd in SEEDS:
            if any(r["seed"] == sd for r in results[label]):
                continue
            if budget and time.time() - start > budget:
                print("paused - run the same command again to continue", flush=True)
                return False
            results[label].append(RunOne(cfg, sd))
            json.dump(results, open(path, "w"))
        conv = [r["eps_to_opt"] for r in results[label]]
        print(name, label, "converged at episodes:", conv, flush=True)
    print("group", name, "complete", flush=True)
    return True


# ---------------------------------------------------------------- report
def Load(name):
    path = os.path.join(RES, name + ".json")
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def PlotGroup(name, data):
    labels = list(data.keys())
    colors = plt.cm.tab10(np.arange(len(labels)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    for lab, col in zip(labels, colors):
        mean = np.mean([r["steps"] for r in data[lab]], axis=0)
        sm = np.convolve(mean, np.ones(20) / 20, mode="valid")
        ax1.plot(np.arange(len(sm)) + 20, sm, color=col, label=lab)
    ax1.set_yscale("log")
    ax1.set_xlabel("training episode")
    ax1.set_ylabel("steps per episode (mean of 5 seeds, smoothed)")
    ax1.legend(fontsize=8)
    ax1.set_title("Experiment " + name + ": learning speed")

    xs = np.arange(len(labels))
    means, stds, ticks = [], [], []
    for lab in labels:
        conv = [r["eps_to_opt"] for r in data[lab] if r["eps_to_opt"] is not None]
        means.append(np.mean(conv) if conv else 0)
        stds.append(np.std(conv) if conv else 0)
        ticks.append(lab + "\n(" + str(len(conv)) + "/" + str(len(data[lab])) + " converged)")
    ax2.bar(xs, means, yerr=stds, color=colors, capsize=3)
    for x, mn, lab in zip(xs, means, labels):
        if mn == 0:
            ax2.text(x, 5, "never", ha="center", fontsize=9, color="tab:red")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(ticks, rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("episodes until greedy path is optimal (converged seeds only)")
    ax2.set_title("Experiment " + name + ": convergence")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "exp_" + name + ".png"), dpi=140, bbox_inches="tight")
    plt.close()


def Report():
    rows = []
    for name in "ABCDEF":
        data = Load(name)
        if data is None:
            continue
        PlotGroup(name, data)
        for lab, runs in data.items():
            conv = [r["eps_to_opt"] for r in runs if r["eps_to_opt"] is not None]
            fl = [r["final_len"] for r in runs if r["final_len"] is not None]
            row = dict(group=name, setting=lab, optimal=runs[0]["opt"],
                       converged=str(len(conv)) + "/" + str(len(runs)),
                       episodes_to_optimal=(str(int(np.mean(conv))) + " +- " + str(int(np.std(conv)))) if conv else "never",
                       train_steps_mean=int(np.mean([r["train_steps"] for r in runs])),
                       final_path=(str(round(float(np.mean(fl)), 1))) if fl else "no path",
                       reached_goal=str(len(fl)) + "/" + str(len(runs)))
            if "transfer_ok" in runs[0]:
                row["transfer_reached_goal"] = str(sum(r["transfer_ok"] for r in runs)) + "/" + str(len(runs))
            rows.append(row)
    cols = ["group", "setting", "optimal", "converged", "episodes_to_optimal", "train_steps_mean",
            "final_path", "reached_goal", "transfer_reached_goal"]
    with open(os.path.join(RES, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    for r in rows:
        print(r["group"], "|", r["setting"].ljust(32), "|", r["converged"], "|", r["episodes_to_optimal"].ljust(11),
              "| steps", r["train_steps_mean"], "| final", r["final_path"], "| goal", r["reached_goal"],
              "| transfer", r.get("transfer_reached_goal", "-"))


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "report":
        Report()
    elif arg == "all":
        for g in "ABCDEF":
            RunGroup(g)
        Report()
    else:
        RunGroup(arg)
