# Reinforcement Learning for Blackjack Strategy Optimization
# Project done by Vladalin Bosii & Vesela Baldeva, ACS302

## Overview
This project compares three Deep Reinforcement Learning (DRL) approaches for optimizing Blackjack-v1 gameplay:

1. **Baseline (DQN)** - Deep Q-Network using Gymnasium default rewards (+1 win, -1 loss, 0 draw). Serves as reference performance with sparse reward signal.

2. **Custom Reward (DQN)** - DQN with domain-specific reward shaping. Four reward components:
   - bonus_21 (+0.5): Reaching exactly 21
   - bonus_safe (+0.2): Standing at 17-20 (basic strategy)
   - penalty_bust (-0.5): Busting (doubled penalty)
   - bonus_high_risk (+0.3): Successful risky hits
   This provides denser learning signal than sparse defaults.

3. **Extension (PPO)** - Proximal Policy Optimization (on-policy) with custom rewards. Compared against DQN (off-policy) to evaluate algorithm choice impact.

## Training Setup

- **Environment**: Gymnasium Blackjack-v1 (3D discrete observation space)
- **Observation Processing**: BlackjackObservationWrapper converts tuple observations to normalized Box space for SB3 compatibility
- **Training**: 100,000 timesteps per model, 3 independent trials each
- **Evaluation**: 1000 deterministic episodes per model
- **Hyperparameters**: Stored in config/ YAML files

## Key Results

| Model | Win Rate | Mean Reward | Improvement |
|-------|----------|------------|-------------|
| Baseline DQN | 38.7% | -0.1210 | — |
| Custom Reward DQN | 40.9% | -0.0980 | +5.7% |
| PPO | 42.9% | -0.0710 | +10.9% |

- PPO achieves best performance: 10.9% relative win rate improvement, 70% reward improvement over baseline.
---

## Files

- train_baseline.py - Train baseline DQN (default rewards)
- train_custom_reward.py - Train DQN with reward shaping
- train_extension.py - Train PPO with custom rewards
- evaluate.py - Evaluate all 3 models on 1000 episodes
- utils.py - BlackjackObservationWrapper + CustomRewardWrapper
- config/ - Hyperparameter configs (YAML)

---

## Design Choices

- BlackjackObservationWrapper: Converts tuple (player_sum, dealer_card, usable_ace) to normalized numpy array for neural network input
- CustomRewardWrapper: Injects domain knowledge via four shaping components, balancing aggressive (bonus_21) vs conservative (bonus_safe) play
- PPO vs DQN: PPO's on-policy learning and clipping mechanism better suited for small state spaces and partial observability
- 3 trials: Ensures statistical robustness given stochastic environment

## Setup

### Prerequisites
- Python 3.12

### Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows
```
### Install dependencies
```bash
pip install -r requirements.txt
```

---

## Running
```bash
python src\train_baseline.py
```
```bash
python src\train_custom_reward.py
```
```bash
python src\train_extension.py
```
```bash
python src\evaluate.py
```
Time: 60-90 min (CPU)

---

## Notes

- Blackjack is stochastic; results vary between runs
- Theoretical optimal win rate: ~48-49% with perfect basic strategy
- All evaluation uses deterministic policy (argmax, no exploration)
