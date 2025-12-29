"""
Utility functions for the RL project.
Includes configuration loading, plotting, and analysis helpers.
"""

import yaml
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
import os
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.monitor import Monitor
import pandas as pd
from stable_baselines3 import PPO, DQN, A2C, SAC
from custom_env_wrapper import CustomRewardWrapper
import gymnasium as gym


def load_config(p: str) -> dict:
    """Load configuration from YAML file."""
    with open(p) as f:
        return yaml.safe_load(f)


def moving_average(values: np.ndarray, window: int = 100) -> np.ndarray:
    """
    Compute moving average of values with given window size.

    Args:
        values: Array of values to smooth
        window: Window size for moving average

    Returns:
        Smoothed values array
    """
    if len(values) < window:
        return values

    weights = np.repeat(1.0, window) / window
    return np.convolve(values, weights, 'valid')


def compute_metrics(rewards: np.ndarray, episode_lengths: Optional[np.ndarray] = None) -> Dict:
    """
    Compute performance metrics from rewards.

    Args:
        rewards: Array of episode rewards
        episode_lengths: Optional array of episode lengths

    Returns:
        Dictionary containing computed metrics
    """
    metrics = {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'max_reward': np.max(rewards),
        'min_reward': np.min(rewards),
        'median_reward': np.median(rewards),
        'final_100_mean': np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards),
        'final_100_std': np.std(rewards[-100:]) if len(rewards) >= 100 else np.std(rewards),
    }

    if episode_lengths is not None:
        metrics['mean_episode_length'] = np.mean(episode_lengths)
        metrics['std_episode_length'] = np.std(episode_lengths)

    # Convergence speed: timestep to reach 90% of max performance
    max_reward = np.max(rewards)
    threshold = 0.9 * max_reward
    convergence_idx = np.where(rewards >= threshold)[0]

    if len(convergence_idx) > 0:
        metrics['convergence_episode'] = convergence_idx[0]
    else:
        metrics['convergence_episode'] = len(rewards)

    return metrics



def ensure_dir(directory: str):
    """Create directory if it doesn't exist."""
    os.makedirs(directory, exist_ok=True)


def convert_numpy_to_python(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_to_python(item) for item in obj]
    return obj


class BlackjackObservationWrapper(gym.ObservationWrapper):
    """
    Converts Blackjack-v1 tuple observations into a flattened Box space
    for compatibility with SB3 MlpPolicy.

    Blackjack observation: (player_sum, dealer_card, usable_ace)
    - player_sum: 4-21
    - dealer_card: 1-11 (Ace is treated as 1)
    - usable_ace: 0 or 1

    We normalize these to [0, 1] range for better neural network training.
    """

    def __init__(self, env):
        super().__init__(env)
        # Replace tuple observation space with Box space (3 features, normalized to [0,1])
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(3,), dtype=np.float32)

    def observation(self, obs):
        """
        Convert tuple observation to normalized array.

        Args:
            obs: tuple of (player_sum, dealer_card, usable_ace)

        Returns:
            numpy array of shape (3,) with normalized values
        """
        player_sum, dealer_card, usable_ace = obs

        # Normalize player_sum to [0, 1]: range is 4-21
        normalized_player_sum = (player_sum - 4) / (21 - 4)

        # Normalize dealer_card to [0, 1]: range is 1-11
        normalized_dealer_card = (dealer_card - 1) / (11 - 1)

        # usable_ace is already 0 or 1
        normalized_usable_ace = float(usable_ace)

        return np.array([
            normalized_player_sum,
            normalized_dealer_card,
            normalized_usable_ace
        ], dtype=np.float32)


def get_algorithm(algo_name: str):
    """
    Get algorithm class from name.
    """
    algorithms = {
        'PPO': PPO,
        'DQN': DQN
    }

    if algo_name not in algorithms:
        raise ValueError(f"Unknown algorithm: {algo_name}. Available: {list(algorithms.keys())}")

    return algorithms[algo_name]


def get_hyperparameters(algo_name: str, config: dict) -> dict:
    """
    Extract algorithm-specific hyperparameters from config.

    Args:
        algo_name: Name of algorithm
        config: Configuration dictionary

    Returns:
        Dictionary of hyperparameters for the algorithm
    """
    h_cfg = config.get('hyperparameters', {})

    if algo_name == 'DQN':
        return {
            'learning_rate': h_cfg.get('learning_rate', 0.0001),
            'gamma': h_cfg.get('gamma', 0.99),
            'buffer_size': h_cfg.get('buffer_size', 50000),
            'learning_starts': h_cfg.get('learning_starts', 500),
            'target_update_interval': h_cfg.get('target_update_interval', 500),
            'exploration_fraction': h_cfg.get('exploration_fraction', 0.2),
            'exploration_initial_eps': h_cfg.get('exploration_initial_eps', 1.0),
            'exploration_final_eps': h_cfg.get('exploration_final_eps', 0.05),
        }

    elif algo_name == 'PPO':
        return {
            'learning_rate': h_cfg.get('learning_rate', 0.0003),
            'gamma': h_cfg.get('gamma', 0.99),
            'n_steps': h_cfg.get('n_steps', 2048),
            'batch_size': h_cfg.get('batch_size', 64),
            'n_epochs': h_cfg.get('n_epochs', 10),
            'ent_coef': h_cfg.get('ent_coef', 0.01),
            'vf_coef': h_cfg.get('vf_coef', 0.5),
            'clip_range': h_cfg.get('clip_range', 0.2),
        }

    else:
        return h_cfg


def create_training_env(env_id: str, log_dir: str, reward_config: Optional[dict] = None, use_custom_reward: bool = False):
    """
    Factory function for creating properly wrapped training environments.

    Applies BlackjackObservationWrapper to convert tuple observations to Box space.
    """

    env = gym.make(env_id)
    env = Monitor(env, log_dir, allow_early_resets=True)

    if use_custom_reward and reward_config:
        env = CustomRewardWrapper(env, reward_config)

    # Wrap Blackjack observations for SB3 compatibility
    env = BlackjackObservationWrapper(env)

    return env


def create_eval_env(env_id: str, log_dir: str, reward_config: Optional[dict] = None, use_custom_reward: bool = False):
    """
    Factory function for creating properly wrapped evaluation environments.
    """

    env = gym.make(env_id)
    env = Monitor(env, log_dir, allow_early_resets=True)

    if use_custom_reward and reward_config:
        env = CustomRewardWrapper(env, reward_config)

    # Wrap Blackjack observations for SB3 compatibility
    env = BlackjackObservationWrapper(env)

    return env


def analyze_default_reward(env_id: str = 'Blackjack-v1', episodes: int = 100) -> Dict:
    """
    Analyze default reward distribution of environment.
    """
    env = gym.make(env_id)
    rewards = []

    print(f"Analyzing default rewards for {env_id}...")

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        ep_reward = 0

        while not (done or truncated):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward

        rewards.append(ep_reward)

    env.close()

    stats = {
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards)),
        'min_reward': float(np.min(rewards)),
        'max_reward': float(np.max(rewards)),
        'median_reward': float(np.median(rewards)),
        'episodes_sampled': episodes
    }

    print(f"Default Reward Statistics:")
    print(f" Mean: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    print(f" Range: [{stats['min_reward']:.2f}, {stats['max_reward']:.2f}]")

    return stats
