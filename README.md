# Finding the Fastest Lap: Deep Reinforcement Learning Meets F1

Reinforcement learning agents that learn **Formula 1 pit-stop strategy** — when to pit and which tire compound to fit — by treating a race as a sequential decision problem under uncertainty.

The core trade-off: fresh tires are fast but a pit stop costs ~25s in the pit lane, while worn tires bleed time every lap. We frame this as a Markov Decision Process and train RL agents to learn a *dynamic* policy that reacts to the live race state, rather than relying on the offline Monte Carlo simulations F1 teams traditionally use.

> Course final project (COMPSCI 687: Reinforcement Learning). Both environments were built from scratch — no off-the-shelf Gym domains.

## What's inside

The project spans two custom environments and a ladder of algorithms from tabular to deep RL.

**Phase 1 — Discrete tabular MDP** (`src/F1Env.py`)
A 1,440-state, 10-lap race solved with the classic tabular trio: **SARSA**, **Q-Learning**, and **first-visit Monte Carlo** (all with exploring starts). Used to validate learning dynamics in a clean, controlled setting.

**Phase 2 — Continuous-state MDP** (`src/F1_RL_cont_MDP.py`)
An 8-dimensional continuous-state, 50-lap race solved with deep RL: **DQN**, **Double DQN**, **one-step Actor-Critic**, and **PPO**. A more realistic, long-horizon domain with tire-wear physics, lap-time evolution, a safety-car flag, and a heuristic opponent.

## Problem formulation

| Component | Discrete (Phase 1) | Continuous (Phase 2) |
|---|---|---|
| **State** | 7-tuple, 1,440 states (lap, compound, tire condition, opponent tire, gap, pit count, mandatory-compound flag) | 8 continuous features (race progress, tire age, compound, gap, opponent tire age, safety-car flag, pit count, two-compound flag) |
| **Actions** | Stay / Pit-Soft / Pit-Medium | Stay / Pit-Soft / Pit-Medium / Pit-Hard |
| **Reward** | Per-lap time delta + large terminal win/loss bonus | Per-lap time delta + terminal win/loss bonus (cumulative reward tracks final race margin) |
| **Horizon** | 10 laps | 50 laps |
| **Opponent** | Stochastic heuristic | Fixed heuristic (pits ~lap 30) |

## Results

**Phase 2 — Continuous domain (100 evaluation races):**

| Algorithm | Win Rate | Avg. Gap | Avg. # Pits | Strategy learned |
|---|---|---|---|---|
| DQN | 100% | +12.41s | 1.0 | Late one-stop |
| **Double DQN** | **100%** | **+23.66s** | **2.0** | **Aggressive two-stop (best)** |
| Actor-Critic | 0% | −33.90s | 0.0 | Collapsed to "Stay" — never pits |
| PPO | 100% | +6.88s | 2.0 | Conservative two-stop |

**Headline finding:** Double DQN wins by the largest margin. Decoupling action *selection* from action *evaluation* reduces Q-value overestimation, giving more reliable values and better pit timing.

**Most instructive finding:** the one-step Actor-Critic *fails* — with no replay buffer, high-variance on-policy updates over a 50-lap horizon, it collapses to always selecting "Stay." A clean illustration of why stabilizing mechanisms (replay buffers, target networks, clipped objectives) matter in long-horizon noisy control.

**Phase 1 — Discrete domain:** all three tabular methods converge to an identical 2-stop sprint strategy and a 100% win rate against the heuristic opponent.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── src/
│   ├── F1_RL_cont_MDP.py    # Phase 2: continuous env + DQN/DDQN/Actor-Critic/PPO
│   └── F1Env.py             # Phase 1: discrete tabular env + SARSA/Q-Learning/MC
├── results/
│   └── policies/            # Learned tabular policies exported as CSV
│       ├── policy_sarsa.csv
│       ├── policy_qlearning.csv
│       └── policy_montecarlo.csv
└── report/
    └── project_report.pdf   # Full write-up
```

## Running it

```bash
pip install -r requirements.txt

# Phase 1 — tabular methods (SARSA, Q-Learning, Monte Carlo)
python src/F1Env.py

# Phase 2 — deep RL (DQN, Double DQN, Actor-Critic, PPO)
python src/F1_RL_cont_MDP.py
```

The deep RL agents are implemented from scratch in PyTorch (DQN, Double DQN, Actor-Critic); PPO is run via `stable-baselines3` for comparison.

## Tech stack

Python, PyTorch, NumPy, Gymnasium, Matplotlib, stable-baselines3.

## Team & contributions

A three-person collaborative project.

- **Pooja Rajeev** — Led the continuous 8-dimensional F1 environment (tire-wear modeling, lap-time calculation, opponent behavior, reward design). Implemented the deep RL agents in the continuous domain (DQN, Double DQN, one-step Actor-Critic), ran the large-scale experiments, and produced the learning-curve and action-frequency analysis.
- **Smitha Shashikumar Maganti** — Designed the discrete 1,440-state tabular MDP and implemented the tabular baselines (SARSA, Q-Learning, first-visit Monte Carlo).
- **Dhevdharsan Bhavani Satish Kumar** — Environment testing/debugging and the PPO training pipeline in the continuous domain.
