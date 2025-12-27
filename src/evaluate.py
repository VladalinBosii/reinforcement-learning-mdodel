"""
Evaluation script for RL agents trained on Blackjack-v1.
Compares baseline, custom reward, and extension models.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN, PPO

from utils import load_config, ensure_dir, convert_numpy_to_python
import gymnasium as gym


def evaluate_model(
    model_path: str,
    env_id: str = "Blackjack-v1",
    num_episodes: int = 100,
    deterministic: bool = True,
    render: bool = False
) -> Dict:
    """
    Evaluate a trained model on the environment.

    Args:
        model_path: Path to saved model (without .zip extension)
        env_id: Environment ID
        num_episodes: Number of episodes to evaluate
        deterministic: Whether to use deterministic actions
        render: Whether to render episodes

    Returns:
        Dictionary containing evaluation metrics
    """
    # Try to load model - detect algorithm from file or try both
    model = None
    try:
        model = DQN.load(model_path)
    except:
        try:
            model = PPO.load(model_path)
        except:
            print(f"Error: Could not load model from {model_path}")
            return None

    # Create environment
    from utils import BlackjackObservationWrapper
    env = gym.make(env_id)
    env = BlackjackObservationWrapper(env)

    episode_rewards = []
    episode_lengths = []
    win_count = 0
    loss_count = 0
    draw_count = 0
    actions_taken = []  # Track all actions

    print(f"Evaluating {num_episodes} episodes...")

    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        truncated = False

        while not (done or truncated):
            action, _states = model.predict(obs, deterministic=deterministic)
            actions_taken.append(int(action))

            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1

            if render:
                env.render()

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Count outcomes (Blackjack rewards: -1=loss, 0=draw, +1=win)
        if episode_reward > 0:
            win_count += 1
        elif episode_reward < 0:
            loss_count += 1
        else:
            draw_count += 1

    env.close()

    # Calculate action statistics
    hit_count = np.count_nonzero(actions_taken)  # action 1 = hit
    stand_count = len(actions_taken) - hit_count  # action 0 = stand
    total_actions = len(actions_taken)

    # Compute metrics
    metrics = {
        'num_episodes': num_episodes,
        'mean_episode_reward': float(np.mean(episode_rewards)),
        'std_episode_reward': float(np.std(episode_rewards)),
        'min_episode_reward': float(np.min(episode_rewards)),
        'max_episode_reward': float(np.max(episode_rewards)),
        'median_episode_reward': float(np.median(episode_rewards)),

        'mean_episode_length': float(np.mean(episode_lengths)),
        'std_episode_length': float(np.std(episode_lengths)),
        'min_episode_length': int(np.min(episode_lengths)),
        'max_episode_length': int(np.max(episode_lengths)),

        'win_count': int(win_count),
        'loss_count': int(loss_count),
        'draw_count': int(draw_count),
        'win_rate': float(win_count / num_episodes),
        'loss_rate': float(loss_count / num_episodes),
        'draw_rate': float(draw_count / num_episodes),

        'hit_count': int(hit_count),
        'stand_count': int(stand_count),
        'hit_percentage': float(hit_count / total_actions * 100) if total_actions > 0 else 0.0,
        'stand_percentage': float(stand_count / total_actions * 100) if total_actions > 0 else 0.0,
    }

    return metrics


def print_metrics(model_name: str, metrics: Dict):
    """Print formatted metrics for a model."""
    if metrics is None:
        print(f"{model_name}: FAILED TO EVALUATE")
        return

    print(f"\n{model_name}")
    print("-" * 60)
    print(f"Episodes: {metrics['num_episodes']}")
    print(f"\nReward Statistics:")
    print(f"  Mean: {metrics['mean_episode_reward']:.4f} ± {metrics['std_episode_reward']:.4f}")
    print(f"  Min: {metrics['min_episode_reward']:.4f}")
    print(f"  Max: {metrics['max_episode_reward']:.4f}")
    print(f"  Median: {metrics['median_episode_reward']:.4f}")

    print(f"\nEpisode Length:")
    print(f"  Mean: {metrics['mean_episode_length']:.2f} ± {metrics['std_episode_length']:.2f} steps")
    print(f"  Min: {metrics['min_episode_length']} steps")
    print(f"  Max: {metrics['max_episode_length']} steps")

    print(f"\nOutcomes:")
    print(f"  Wins: {metrics['win_count']} ({metrics['win_rate']*100:.1f}%)")
    print(f"  Losses: {metrics['loss_count']} ({metrics['loss_rate']*100:.1f}%)")
    print(f"  Draws: {metrics['draw_count']} ({metrics['draw_rate']*100:.1f}%)")

    print(f"\nActions:")
    print(f"  Hit: {metrics['hit_count']} ({metrics['hit_percentage']:.1f}%)")
    print(f"  Stand: {metrics['stand_count']} ({metrics['stand_percentage']:.1f}%)")


def plot_comparison(results: Dict[str, Dict], save_dir: str = "evaluation_results"):
    """Generate comparison plots."""
    ensure_dir(save_dir)

    names = list(results.keys())

    # Filter out None results
    names = [n for n in names if results[n] is not None]

    if len(names) == 0:
        print("No valid results to plot")
        return

    # Plot 1: Reward comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Mean rewards
    means = [results[n]['mean_episode_reward'] for n in names]
    stds = [results[n]['std_episode_reward'] for n in names]
    axes[0, 0].bar(names, means, yerr=stds, capsize=5, alpha=0.7)
    axes[0, 0].set_ylabel('Mean Episode Reward')
    axes[0, 0].set_title('Mean Reward Comparison')
    axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    axes[0, 0].grid(axis='y', alpha=0.3)

    # Win rates
    win_rates = [results[n]['win_rate'] * 100 for n in names]
    axes[0, 1].bar(names, win_rates, alpha=0.7, color='green')
    axes[0, 1].set_ylabel('Win Rate (%)')
    axes[0, 1].set_title('Win Rate Comparison')
    axes[0, 1].set_ylim([0, 100])
    axes[0, 1].grid(axis='y', alpha=0.3)

    # Outcome distribution
    x = np.arange(len(names))
    width = 0.25
    wins = [results[n]['win_rate'] * 100 for n in names]
    losses = [results[n]['loss_rate'] * 100 for n in names]
    draws = [results[n]['draw_rate'] * 100 for n in names]

    axes[1, 0].bar(x - width, wins, width, label='Wins', alpha=0.8)
    axes[1, 0].bar(x, losses, width, label='Losses', alpha=0.8)
    axes[1, 0].bar(x + width, draws, width, label='Draws', alpha=0.8)
    axes[1, 0].set_ylabel('Percentage (%)')
    axes[1, 0].set_title('Outcome Distribution')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(names)
    axes[1, 0].legend()
    axes[1, 0].set_ylim([0, 100])
    axes[1, 0].grid(axis='y', alpha=0.3)

    # Action distribution
    hits = [results[n]['hit_percentage'] for n in names]
    stands = [results[n]['stand_percentage'] for n in names]

    axes[1, 1].bar(x - width/2, hits, width, label='Hit', alpha=0.8)
    axes[1, 1].bar(x + width/2, stands, width, label='Stand', alpha=0.8)
    axes[1, 1].set_ylabel('Percentage (%)')
    axes[1, 1].set_title('Action Distribution')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(names)
    axes[1, 1].legend()
    axes[1, 1].set_ylim([0, 100])
    axes[1, 1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "comparison.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {plot_path}")
    plt.close()


def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained RL agents on Blackjack-v1"
    )
    parser.add_argument(
        '--baseline-model',
        type=str,
        default='results/baseline/DQN_trial1',
        help='Path to baseline model'
    )
    parser.add_argument(
        '--custom-model',
        type=str,
        default='results/custom_reward/DQN_trial1',
        help='Path to custom reward model'
    )
    parser.add_argument(
        '--extension-model',
        type=str,
        default='results/extension/PPO_trial1',
        help='Path to extension model'
    )
    parser.add_argument(
        '--num-episodes',
        type=int,
        default=100,
        help='Number of evaluation episodes per model'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='evaluation_results',
        help='Directory to save results'
    )

    args = parser.parse_args()

    print("\n" + "="*60)
    print("BLACKJACK-V1 AGENT EVALUATION")
    print("="*60)

    # Define models to evaluate
    model_paths = {
        'Baseline': args.baseline_model,
        'Custom Reward': args.custom_model,
        'Extension': args.extension_model,
    }

    # Evaluate all models
    results = {}
    for name, path in model_paths.items():
        print(f"\n{'='*60}")
        print(f"Evaluating: {name}")
        print(f"Model path: {path}")
        print(f"{'='*60}")

        metrics = evaluate_model(
            path,
            num_episodes=args.num_episodes,
            deterministic=True
        )
        results[name] = metrics

        if metrics:
            print_metrics(name, metrics)
        else:
            print(f"Failed to evaluate {name}")

    # Save results
    ensure_dir(args.output_dir)

    results_file = os.path.join(args.output_dir, "evaluation_results.json")
    with open(results_file, 'w') as f:
        json.dump(convert_numpy_to_python(results), f, indent=2)

    print(f"\nResults saved to {results_file}")

    # Generate plots
    plot_comparison(results, args.output_dir)

    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)


if __name__ == '__main__':
    main()
