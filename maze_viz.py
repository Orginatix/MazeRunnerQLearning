import os
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import MazeRunner_qlearning as m

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG, exist_ok=True)
random.seed(0)


def DrawMaze(ax, path=None, title=""):
    ax.imshow(m.maze, cmap="Greys", vmin=0, vmax=1.3)      # walls dark, free cells white
    if path is not None:
        ax.plot([p[1] for p in path], [p[0] for p in path], color="tab:orange", lw=2)
    ax.scatter(m.START[1], m.START[0], c="tab:green", s=90, zorder=3)
    ax.scatter(m.GOAL[1], m.GOAL[0], c="tab:red", s=130, marker="*", zorder=3)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def Smooth(x, w=50):
    return np.convolve(np.array(x, dtype=float), np.ones(w) / w, mode="valid")


def ValueMap(agent):
    """Best Q-value (over valid moves) for every open cell; walls are NaN."""
    vm = np.full(m.maze.shape, np.nan)
    for r in range(m.maze.shape[0]):
        for c in range(m.maze.shape[1]):
            if m.maze[r][c] == 0:
                vm[r][c] = max(agent.Q[(r, c)][a] for a in agent.ValidActions((r, c)))
    return vm


# ---- count how often each cell is entered during training ----
visits = np.zeros(m.maze.shape)
origStep = m.Step


def CountingStep(state, action):
    newstate, r, done = origStep(state, action)
    visits[newstate] += 1
    return newstate, r, done


m.Step = CountingStep

# ---- train in chunks so we can take snapshots along the way ----
agent = m.QAgent(alpha=0.5, gamma=0.99, eps_start=1.0, eps_min=0.05, eps_decay=0.999)
untrained = m.QAgent(alpha=0.5, gamma=0.99, eps_start=1.0, eps_min=0.05, eps_decay=0.999)

checkpoints = [10, 100, 1000, 3000]
rewards, steps, success = [], [], []
valueSnap, visitSnap = {}, {}
done_eps = 0
for cp in checkpoints:
    r, s, su = m.TrainAgent(agent, cp - done_eps)
    rewards += r
    steps += s
    success += su
    done_eps = cp
    valueSnap[cp] = ValueMap(agent)
    visitSnap[cp] = visits.copy()

m.Step = origStep      # stop counting for the demos below

# ---- Figure 1: before vs after training ----
pathBefore, okBefore = m.RunGreedy(untrained, 500)
pathAfter, okAfter = m.RunGreedy(agent)
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
DrawMaze(axes[0], pathBefore, "Before training: " + ("reached goal" if okBefore else "did not reach goal")
         + " in " + str(len(pathBefore) - 1) + " steps (random walk)")
DrawMaze(axes[1], pathAfter, "After training: " + ("reached goal" if okAfter else "did not reach goal")
         + " in " + str(len(pathAfter) - 1) + " steps")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig1_before_after_path.png"), dpi=150, bbox_inches="tight")
plt.close()

# ---- Figure 2: learning curves ----
w = 50
fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
x = np.arange(len(rewards))
axes[0].plot(x, rewards, color="tab:blue", alpha=0.2, lw=0.7)
axes[0].plot(x[w - 1:], Smooth(rewards, w), color="tab:blue")
axes[0].set_ylabel("total reward per episode")
axes[1].plot(x, steps, color="tab:orange", alpha=0.2, lw=0.7)
axes[1].plot(x[w - 1:], Smooth(steps, w), color="tab:orange")
axes[1].set_yscale("log")
axes[1].axhline(84, color="k", ls="--", lw=1)
axes[1].text(len(x) * 0.98, 80, "optimal = 84 steps", ha="right", va="top", fontsize=9)
axes[1].set_ylabel("steps per episode (log scale)")
axes[2].plot(x[w - 1:], Smooth(success, w), color="tab:green")
axes[2].set_ylabel("success rate (rolling " + str(w) + ")")
axes[2].set_xlabel("episode")
axes[2].set_ylim(0, 1.05)
axes[0].set_title("Learning curves (training, with exploration)")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig2_learning_curves.png"), dpi=150, bbox_inches="tight")
plt.close()

# ---- Figure 3: value heatmap snapshots ----
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
allv = np.concatenate([v[~np.isnan(v)] for v in valueSnap.values()])
cmap = plt.cm.viridis.copy()
cmap.set_bad("#333333")
for ax, cp in zip(axes, checkpoints):
    im = ax.imshow(valueSnap[cp], cmap=cmap, vmin=allv.min(), vmax=allv.max())
    ax.set_title("after " + str(cp) + " episodes", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axes, shrink=0.8, label="best Q-value in the cell")
fig.suptitle("How the goal's value spreads back through the maze")
plt.savefig(os.path.join(FIG, "fig3_value_heatmap_snapshots.png"), dpi=150, bbox_inches="tight")
plt.close()

# ---- Figure 4: learned policy + where the agent spent its time ----
fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
DrawMaze(axes[0], None, "Learned policy (best move in each visited cell)")
for r in range(m.maze.shape[0]):
    for c in range(m.maze.shape[1]):
        if m.maze[r][c] == 0 and visitSnap[3000][r][c] > 0:
            valid = agent.ValidActions((r, c))
            best = max(valid, key=lambda a: agent.Q[(r, c)][a])
            dr, dc = m.MOVES[best]
            axes[0].arrow(c - dc * 0.3, r - dr * 0.3, dc * 0.6, dr * 0.6,
                          head_width=0.28, color="tab:blue", length_includes_head=True)
cm2 = plt.cm.magma.copy()
cm2.set_bad("#dddddd")
early = visitSnap[100]
late = visitSnap[3000] - visitSnap[1000]
for ax, v, t in [(axes[1], early, "Visits during episodes 1-100"), (axes[2], late, "Visits during episodes 1001-3000")]:
    img = np.log10(v + 1)
    img[m.maze == 1] = np.nan
    ax.imshow(img, cmap=cm2)
    ax.set_title(t + " (log scale)", fontsize=10)
    ax.set_xlabel("grey = wall, black = never entered", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig4_policy_and_visits.png"), dpi=150, bbox_inches="tight")
plt.close()

# ---- Animation: the trained agent walking the maze ----
try:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    DrawMaze(ax, None, "Trained agent")
    trail, = ax.plot([], [], color="tab:orange", lw=2)
    dot, = ax.plot([], [], "o", color="tab:blue", ms=9, zorder=4)

    def Frame(i):
        trail.set_data([p[1] for p in pathAfter[:i + 1]], [p[0] for p in pathAfter[:i + 1]])
        dot.set_data([pathAfter[i][1]], [pathAfter[i][0]])
        ax.set_title("Trained agent: step " + str(i))
        return trail, dot

    anim = FuncAnimation(fig, Frame, frames=len(pathAfter), interval=60)
    anim.save(os.path.join(FIG, "agent_walk.gif"), writer=PillowWriter(fps=15))
    plt.close()
except Exception as e:
    print("animation skipped:", e)

print("saved figures to", FIG)
print("untrained greedy:", len(pathBefore) - 1, "steps, reached goal =", okBefore)
print("trained greedy:  ", len(pathAfter) - 1, "steps, reached goal =", okAfter)
