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
from collections import defaultdict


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
    weights = np.repeat(1.0, window) / window
    return np.convolve(values, weights, 'valid')


def plot_training_curves(
        log_dirs: List[str],
        labels: List[str],
        title: str = "Training Curves",
        save_path: Optional[str] = None,
        window: int = 100
):
    """
    Plot training curves from multiple runs with mean and std.

    Args:
        log_dirs: List of directories containing monitor.csv files
        labels: Labels for each run
        title: Plot title
        save_path: Path to save the figure
        window: Window size for smoothing
    """
    plt.figure(figsize=(12, 6))

    for log_dir, label in zip(log_dirs, labels):
        try:
            x, y = ts2xy(load_results(log_dir), 'timesteps')
            if len(y) > window:
                y_smooth = moving_average(y, window)
                x_smooth = x[window - 1:]
                plt.plot(x_smooth, y_smooth, label=label, alpha=0.8)
            else:
                plt.plot(x, y, label=label, alpha=0.8)
        except Exception as e:
            print(f"Warning: Could not load results from {log_dir}: {e}")

    plt.xlabel('Timesteps')
    plt.ylabel('Episode Reward')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    plt.close()


def plot_multiple_runs(
        all_rewards: Dict[str, List[np.ndarray]],
        all_timesteps: Dict[str, List[np.ndarray]],
        title: str = "Training Comparison",
        save_path: Optional[str] = None,
        window: int = 100
):
    """
    Plot multiple runs with mean and standard deviation bands.

    Args:
        all_rewards: Dictionary mapping experiment names to lists of reward arrays
        all_timesteps: Dictionary mapping experiment names to lists of timestep arrays
        title: Plot title
        save_path: Path to save figure
        window: Smoothing window
    """
    plt.figure(figsize=(14, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_rewards)))

    for (name, rewards_list), color in zip(all_rewards.items(), colors):
        timesteps_list = all_timesteps[name]

        # Find common length
        min_len = min(len(r) for r in rewards_list)

        # Truncate and smooth
        smoothed_rewards = []
        for rewards in rewards_list:
            rewards = rewards[:min_len]
            if len(rewards) > window:
                smoothed = moving_average(rewards, window)
                smoothed_rewards.append(smoothed)
            else:
                smoothed_rewards.append(rewards)

        # Stack and compute statistics
        min_smooth_len = min(len(r) for r in smoothed_rewards)
        stacked = np.vstack([r[:min_smooth_len] for r in smoothed_rewards])
        mean_rewards = np.mean(stacked, axis=0)
        std_rewards = np.std(stacked, axis=0)

        # Get corresponding timesteps
        x = timesteps_list[0][:min_smooth_len]
        if len(x) > window:
            x = x[window - 1:window - 1 + len(mean_rewards)]

        plt.plot(x, mean_rewards, label=name, color=color, linewidth=2)
        plt.fill_between(x, mean_rewards - std_rewards, mean_rewards + std_rewards,
                         color=color, alpha=0.2)

    plt.xlabel('Timesteps', fontsize=12)
    plt.ylabel('Episode Reward', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {save_path}")

    plt.close()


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


def aggregate_metrics(metrics_list: List[Dict]) -> Dict:
    """
    Aggregate metrics from multiple runs.

    Args:
        metrics_list: List of metric dictionaries from individual runs

    Returns:
        Aggregated metrics with mean and std for each metric
    """
    aggregated = {}
    keys = metrics_list[0].keys()

    for key in keys:
        values = [m[key] for m in metrics_list]
        aggregated[f'{key}_mean'] = np.mean(values)
        aggregated[f'{key}_std'] = np.std(values)

    return aggregated


def load_monitor_data(log_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load data from monitor.csv file.

    Args:
        log_dir: Directory containing monitor.csv

    Returns:
        Tuple of (rewards, episode_lengths, timestamps)
    """
    monitor_file = os.path.join(log_dir, 'monitor.csv')
    if not os.path.exists(monitor_file):
        # Try to find monitor file in subdirectories
        for root, dirs, files in os.walk(log_dir):
            for f in files:
                if f.endswith('.monitor.csv'):
                    monitor_file = os.path.join(root, f)
                    break

    df = pd.read_csv(monitor_file, skiprows=1)
    return df['r'].values, df['l'].values, df['t'].values


def create_comparison_table(results: Dict[str, Dict], save_path: Optional[str] = None) -> pd.DataFrame:
    """
    Create a comparison table of results from different experiments.

    Args:
        results: Dictionary mapping experiment names to their metrics
        save_path: Optional path to save CSV

    Returns:
        DataFrame with comparison results
    """
    df = pd.DataFrame(results).T
    df = df.round(2)

    if save_path:
        df.to_csv(save_path)
        print(f"Saved comparison table to {save_path}")

    return df


def ensure_dir(directory: str):
    """Create directory if it doesn't exist."""
    os.makedirs(directory, exist_ok=True)


def get_algorithm_class(algo_name: str):
    """
    Get algorithm class from string name.

    Args:
        algo_name: Name of the algorithm (DQN, PPO, A2C, SAC)

    Returns:
        Algorithm class
    """

    algorithms = {
        'PPO': PPO,
        'DQN': DQN,
        'A2C': A2C,
        'SAC': SAC
    }

    if algo_name not in algorithms:
        raise ValueError(f"Unknown algorithm: {algo_name}. Available: {list(algorithms.keys())}")

    return algorithms[algo_name]