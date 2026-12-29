import numpy as np
import random


MazeStr = """
1111111111111111111111111
1000000000000010000000001
1111101110111110101110111
1000000010000000100000001
1011111011111010101110101
1000001010101010100000101
1010111110101010111011101
1010100000000010100010101
1111111110101010111010101
1000001000101000100000001
1011101111101110101110101
1010000000100010100010101
1011111110111010111110111
1010001000000010101000001
1010111111111111101110111
1000100000001010000010101
1010101111101011111011101
1010001000100010001000001
1010101010101010101011101
1010100010101010100010001
1110111010101011111010101
1000001010001000000000101
1011111111111010111110111
1000000000100010100000001
1111111111111111111111111
"""

# 0 = FREE; 1 = WALL
maze = np.array([list(map(int, row)) for row in MazeStr.split()])
START, GOAL = (1, 1), (23, 23)

# ---- reward structure and limits (change these for the experiments) ----
STEP_REWARD = -1      # immediate reward for every move that doesn't reach the goal
GOAL_REWARD = 100     # immediate reward for reaching the goal
MAX_STEPS = 3000      # cap per episode so a bad agent can't wander forever

# actions: 0 = up, 1 = right, 2 = down, 3 = left
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def isActionValid(state, dr, dc):
    newstate = (state[0] + dr, state[1] + dc)
    if maze[newstate[0]][newstate[1]] == 0:
        return 1
    else:
        return 0


class QAgent:
    def __init__(self, alpha, gamma, eps_start, eps_min, eps_decay):
        self.alpha = alpha          # learning rate
        self.gamma = gamma          # discount factor
        self.epsilon = eps_start
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.Q = np.zeros((maze.shape[0], maze.shape[1], 4))   # Q[row][col] -> 4 action values (up, right, down, left)

    def ValidActions(self, state):
        valid = []
        for a in range(4):
            if isActionValid(state, MOVES[a][0], MOVES[a][1]):
                valid.append(a)
        return valid

    def ChooseAction(self, state, explore=True):
        valid = self.ValidActions(state)
        if explore and random.random() < self.epsilon:      # exploration
            return random.choice(valid)
        # exploitation: best Q among valid moves only, ties broken randomly
        best = max(self.Q[state][a] for a in valid)
        bestActions = [a for a in valid if self.Q[state][a] == best]
        return random.choice(bestActions)

    def update(self, state, action, reward, nextstate, done):
        if done:
            target = reward          # goal is terminal: nothing comes after it
        else:
            maxNext = max(self.Q[nextstate][a] for a in self.ValidActions(nextstate))
            target = reward + self.gamma * maxNext
        CurrQval = self.Q[state][action]
        self.Q[state][action] = CurrQval + self.alpha * (target - CurrQval)

    def DecayEpsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


def Step(state, action):
    dr, dc = MOVES[action]
    newstate = (state[0] + dr, state[1] + dc)
    if newstate == GOAL:
        return newstate, GOAL_REWARD, True
    return newstate, STEP_REWARD, False


def TrainAgent(agent, episodeCount):
    rewards, steps, success = [], [], []
    for episode in range(episodeCount):
        state = START
        total = 0
        for t in range(MAX_STEPS):
            action = agent.ChooseAction(state)
            newstate, r, done = Step(state, action)
            agent.update(state, action, r, newstate, done)
            state = newstate
            total += r
            if done:
                break
        agent.DecayEpsilon()
        rewards.append(total)
        steps.append(t + 1)
        success.append(1 if done else 0)
    return rewards, steps, success


def RunGreedy(agent, maxSteps=MAX_STEPS):
    """Follow the agent's best moves (no exploration). Returns (path, reached_goal)."""
    state = START
    path = [state]
    done = False
    for t in range(maxSteps):
        action = agent.ChooseAction(state, explore=False)
        state, r, done = Step(state, action)
        path.append(state)
        if done:
            break
    return path, done


if __name__ == "__main__":
    random.seed(0)
    agent = QAgent(alpha=0.5, gamma=0.99, eps_start=1.0, eps_min=0.05, eps_decay=0.999)

    path, ok = RunGreedy(agent, maxSteps=500)
    print("before training: reached goal =", ok, "| steps =", len(path) - 1)

    rewards, steps, success = TrainAgent(agent, 3000)
    print("training success rate (last 500 episodes):", np.mean(success[-500:]))

    path, ok = RunGreedy(agent)
    print("after training:  reached goal =", ok, "| steps =", len(path) - 1, "(optimal is 84)")
