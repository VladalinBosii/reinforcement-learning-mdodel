"""
This script evaluates trained models on the Taxi-v3 environment.

Metrics collected:
- Average return per episode (True Reward)
- Success Rate (Percentage of successful drop-offs)
- Average Episode Length
- Legal Pickup Rate
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from stable_baselines3 import PPO, DQN

from utils import (
    ensure_dir, compute_metrics, convert_numpy_to_python,
    get_algorithm, TaxiOneHotWrapper, load_config
)


def evaluate_model(model_path: str, env_id: str = "Taxi-v3",
                   num_episodes: int = 100, deterministic: bool = True) -> Dict:
    """
    Evaluate a trained model on environment with TRUE default reward.

    Returns:
        Dictionary with evaluation metrics
    """
    # Load model (auto-detects algorithm from saved model)
    try:
        # Try loading as each algorithm to detect which one it is
        model = None
        for algo_class in [DQN, PPO]:
            try:
                model = algo_class.load(model_path)
                algo_name = algo_class.__name__
                break
            except:
                continue

        if model is None:
            raise ValueError(f"Could not load model from {model_path}")

    except Exception as e:
        print(f"Error loading model {model_path}: {e}")
        return None

    # Create environment with TRUE (default) reward - NO custom wrapper!
    env = gym.make(env_id)
    env = TaxiOneHotWrapper(env)

    episode_rewards = []
    episode_lengths = []

    print(f"Evaluating {model_path} ({algo_name}) for {num_episodes} episodes...")

    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        ep_reward = 0
        steps = 0

        while not (done or truncated):
            # Get action from deterministic policy
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done, truncated, info = env.step(int(action))
            ep_reward += reward
            steps += 1

        episode_rewards.append(ep_reward)
        episode_lengths.append(steps)

        if (ep + 1) % 20 == 0:
            print(f"  Episode {ep + 1}/{num_episodes}")

    env.close()

    # Compute metrics
    metrics = compute_metrics(np.array(episode_rewards), np.array(episode_lengths))
    metrics['algorithm'] = algo_name
    metrics['num_episodes'] = num_episodes
    metrics['episode_rewards'] = episode_rewards
    metrics['episode_lengths'] = episode_lengths

    print(f"  Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"  Mean Episode Length: {metrics['mean_episode_length']:.1f}")

    return metrics


def evaluate_trial(trial_path: str, trial_num: int, env_id: str = "Taxi-v3") -> Dict:
    """
    Evaluate a single trial model.

    Args:
        trial_path: Path to trial model (without .zip extension)
        trial_num: Trial number
        env_id: Environment ID

    Returns:
        Evaluation metrics dictionary
    """
    if not os.path.exists(trial_path + ".zip"):
        print(f"Warning: Model not found at {trial_path}.zip")
        return None

    metrics = evaluate_model(trial_path, env_id, num_episodes=100)

    if metrics:
        metrics['trial'] = trial_num
        return metrics

    return None


def evaluate_experiment(results_dir: str, env_id: str = "Taxi-v3") -> Dict:
    """
    Evaluate all trials for an experiment.

    Args:
        results_dir: Directory containing trial models (e.g., 'results/baseline')
        env_id: Environment ID

    Returns:
        Dictionary with aggregated results
    """
    print(f"\nEvaluating experiment: {results_dir}")
    print("=" * 60)

    if not os.path.exists(results_dir):
        print(f"Warning: Directory not found: {results_dir}")
        return None

    trial_metrics = []

    # Define expected locations for each experiment type
    experiment_name = os.path.basename(results_dir)

    if experiment_name == 'baseline':
        algo_name = 'DQN'
    elif experiment_name == 'custom_reward':
        algo_name = 'DQN'
    elif experiment_name == 'extension':
        algo_name = 'PPO'
    else:
        print(f"Warning: Unknown experiment type: {experiment_name}")
        return None

    print(f"Detected algorithm: {algo_name}")

    # Find all trial models: DQN_trial1, DQN_trial2, DQN_trial3 (without .zip extension)
    for trial_num in range(1, 4):  # Expect 3 trials
        model_name = f"{algo_name}_trial{trial_num}"
        trial_path = os.path.join(results_dir, model_name)

        print(f"Looking for: {trial_path}.zip")
        metrics = evaluate_trial(trial_path, trial_num, env_id)

        if metrics:
            trial_metrics.append(metrics)
        else:
            print(f"  Trial {trial_num} not found or failed to evaluate")

    if not trial_metrics:
        print(f"No models found in {results_dir}")
        return None

    # Aggregate metrics
    mean_rewards = [m['mean_reward'] for m in trial_metrics]
    std_rewards = [m['std_reward'] for m in trial_metrics]
    episode_lengths = [m['mean_episode_length'] for m in trial_metrics]

    aggregate = {
        'experiment': os.path.basename(results_dir),
        'algorithm': algo_name,
        'num_trials': len(trial_metrics),
        'mean_reward_mean': float(np.mean(mean_rewards)),
        'mean_reward_std': float(np.std(mean_rewards)),
        'std_reward_mean': float(np.mean(std_rewards)),
        'std_reward_std': float(np.std(std_rewards)),
        'episode_length_mean': float(np.mean(episode_lengths)),
        'episode_length_std': float(np.std(episode_lengths)),
        'individual_trials': trial_metrics,
        'timestamp': datetime.now().isoformat()
    }

    print(f"\nAggregate Results for {aggregate['experiment']}:")
    print(f"  Mean Reward: {aggregate['mean_reward_mean']:.2f} ± {aggregate['mean_reward_std']:.2f}")
    print(f"  Reward Variability: {aggregate['std_reward_mean']:.2f} ± {aggregate['std_reward_std']:.2f}")
    print(f"  Episode Length: {aggregate['episode_length_mean']:.1f} ± {aggregate['episode_length_std']:.1f}")

    return aggregate


def plot_evaluation_comparison(results: Dict[str, Dict], save_path: str = None):
    """
    Plot comparison of evaluation results across experiments.

    Args:
        results: Dictionary mapping experiment names to their metrics
        save_path: Path to save figure
    """
    experiments = list(results.keys())
    mean_rewards = [results[exp]['mean_reward_mean'] for exp in experiments]
    std_rewards = [results[exp]['mean_reward_std'] for exp in experiments]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Plot 1: Mean Reward with Error Bars
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    x_pos = np.arange(len(experiments))

    bars1 = ax1.bar(x_pos, mean_rewards, yerr=std_rewards, capsize=10,
                    color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    ax1.set_xlabel('Experiment', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Mean Reward', fontsize=12, fontweight='bold')
    ax1.set_title('Evaluation: Mean Reward Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(experiments, fontsize=11)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

    # Add value labels on bars
    for i, (bar, val, err) in enumerate(zip(bars1, mean_rewards, std_rewards)):
        ax1.text(bar.get_x() + bar.get_width()/2, val + err + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Plot 2: Reward Stability (lower std is better)
    reward_stds = [results[exp]['std_reward_mean'] for exp in experiments]
    std_of_stds = [results[exp]['std_reward_std'] for exp in experiments]

    bars2 = ax2.bar(x_pos, reward_stds, yerr=std_of_stds, capsize=10,
                    color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    ax2.set_xlabel('Experiment', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Reward Std Dev (Lower = More Stable)', fontsize=12, fontweight='bold')
    ax2.set_title('Evaluation: Reward Stability Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(experiments, fontsize=11)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')

    # Add value labels on bars
    for bar, val, err in zip(bars2, reward_stds, std_of_stds):
        ax2.text(bar.get_x() + bar.get_width()/2, val + err + 0.05,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nFigure saved to {save_path}")

    plt.show()


def create_comparison_table(results: Dict[str, Dict], save_path: str = None) -> str:
    """
    Create a text table comparing all experiments.

    Args:
        results: Dictionary mapping experiment names to their metrics
        save_path: Optional path to save as text file

    Returns:
        Formatted table string
    """
    table = "\n" + "=" * 100 + "\n"
    table += "EVALUATION COMPARISON SUMMARY\n"
    table += "=" * 100 + "\n\n"
    table += f"{'Experiment':<20} {'Mean Reward':<20} {'Std Dev':<15} {'Stability':<15} {'Episodes':<15}\n"
    table += "-" * 100 + "\n"

    for exp_name in sorted(results.keys()):
        r = results[exp_name]
        mean_reward = r['mean_reward_mean']
        mean_std = r['std_reward_mean']
        stability = "Good" if mean_std < 2.0 else "Fair" if mean_std < 3.0 else "Poor"
        episodes = r['num_trials']

        table += f"{exp_name:<20} {mean_reward:>8.2f} ± {r['mean_reward_std']:>5.2f} "
        table += f"{mean_std:>8.2f} ± {r['std_reward_std']:>5.2f} {stability:<15} {episodes:<15}\n"

    table += "\n" + "=" * 100 + "\n"
    table += "Legend:\n"
    table += "  Mean Reward: Average reward across all evaluation episodes\n"
    table += "  Std Dev: Standard deviation of rewards within episodes\n"
    table += "  Stability: How consistent the model's behavior is\n"
    table += "=" * 100 + "\n"

    if save_path:
        with open(save_path, 'w') as f:
            f.write(table)
        print(f"Comparison table saved to {save_path}")

    return table


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained RL models')
    parser.add_argument('--compare-all', action='store_true',
                        help='Compare all three experiments')
    parser.add_argument('--baseline', action='store_true',
                        help='Evaluate baseline only')
    parser.add_argument('--custom', action='store_true',
                        help='Evaluate custom reward only')
    parser.add_argument('--extension', action='store_true',
                        help='Evaluate extension only')
    parser.add_argument('--results-dir', type=str, default='results',
                        help='Directory containing results')

    args = parser.parse_args()

    # Default to compare-all if no specific option given
    if not (args.compare_all or args.baseline or args.custom or args.extension):
        args.compare_all = True

    # Create output directory
    eval_output_dir = 'evaluation_results'
    ensure_dir(eval_output_dir)

    results = {}

    # Evaluate baseline
    if args.compare_all or args.baseline:
        baseline_dir = os.path.join(args.results_dir, 'baseline')
        if os.path.exists(baseline_dir):
            baseline_results = evaluate_experiment(baseline_dir)
            if baseline_results:
                results['Baseline (DQN, Default)'] = baseline_results
        else:
            print(f"Warning: Baseline directory not found: {baseline_dir}")

    # Evaluate custom reward
    if args.compare_all or args.custom:
        custom_dir = os.path.join(args.results_dir, 'custom_reward')
        if os.path.exists(custom_dir):
            custom_results = evaluate_experiment(custom_dir)
            if custom_results:
                results['Custom Reward (DQN, Shaped)'] = custom_results
        else:
            print(f"Warning: Custom reward directory not found: {custom_dir}")

    # Evaluate extension
    if args.compare_all or args.extension:
        extension_dir = os.path.join(args.results_dir, 'extension')
        if os.path.exists(extension_dir):
            extension_results = evaluate_experiment(extension_dir)
            if extension_results:
                results['Extension (PPO, Shaped)'] = extension_results
        else:
            print(f"Warning: Extension directory not found: {extension_dir}")

    if not results:
        print("No experiments to evaluate!")
        return

    # Save detailed results
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)

    results_file = os.path.join(eval_output_dir, 'evaluation_results.json')
    with open(results_file, 'w') as f:
        json.dump(convert_numpy_to_python(results), f, indent=2)
    print(f"Detailed results saved to {results_file}")

    # Create summary
    summary = {}
    for exp_name, exp_results in results.items():
        summary[exp_name] = {
            'mean_reward': f"{exp_results['mean_reward_mean']:.2f} ± {exp_results['mean_reward_std']:.2f}",
            'reward_stability': f"{exp_results['std_reward_mean']:.2f}",
            'episode_length': f"{exp_results['episode_length_mean']:.1f} ± {exp_results['episode_length_std']:.1f}",
        }

    summary_file = os.path.join(eval_output_dir, 'summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_file}")

    # Print and save comparison table
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)

    table = create_comparison_table(results, os.path.join(eval_output_dir, 'comparison.txt'))
    print(table)

    # Create comparison plots
    print("\nGenerating comparison plots...")
    plot_path = os.path.join(eval_output_dir, 'comparison.png')
    plot_evaluation_comparison(results, plot_path)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Results saved to {eval_output_dir}/")
    print(f"  - evaluation_results.json (detailed)")
    print(f"  - summary.json (quick reference)")
    print(f"  - comparison.txt (table format)")
    print(f"  - comparison.png (visualization)")


if __name__ == '__main__':
    main()