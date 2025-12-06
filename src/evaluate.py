"""
This script evaluates trained models on the Pendulum-v1 environment.

Metrics collected:
- Average return per episode
- Standard deviation of returns
- Episode length statistics
- Problem-specific metrics (angle from upright, angular velocity, action magnitude)

"""

import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C, SAC
from custom_env_wrapper import CustomRewardWrapper
from utils import load_config, ensure_dir
import numpy as np
import argparse
import json
import os
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import matplotlib.pyplot as plt


def get_algorithm_class(algo_name: str):
    """Get algorithm class from name."""
    algorithms = {
        'PPO': PPO,
        'DQN': DQN,
        'A2C': A2C,
        'SAC': SAC
    }
    for name, cls in algorithms.items():
        if name.lower() in algo_name.lower():
            return cls
    # Default to SAC
    return SAC


def evaluate(
        model_path: str,
        env_id: str,
        episodes: int = 10,
        use_custom_reward: bool = False,
        reward_cfg: dict = None,
        render: bool = False,
        verbose: bool = True
) -> Dict:
    """
    Evaluate a trained model on the environment.

    Args:
        model_path: Path to the saved model
        env_id: Environment ID
        episodes: Number of evaluation episodes
        use_custom_reward: Whether to use custom reward wrapper
        reward_cfg: Configuration for custom reward wrapper
        render: Whether to render the environment
        verbose: Whether to print progress

    Returns:
        Dictionary containing evaluation metrics
    """
    # Detect algorithm from model path
    AlgoClass = get_algorithm_class(model_path)

    # Load the model
    if verbose:
        print(f"Loading model from {model_path}...")
    model = AlgoClass.load(model_path)

    # Create environment
    if render:
        env = gym.make(env_id, render_mode='human')
    else:
        env = gym.make(env_id)

    # Apply custom reward wrapper if specified
    if use_custom_reward and reward_cfg:
        env = CustomRewardWrapper(env, reward_cfg)

    # Metrics storage
    episode_rewards = []
    episode_lengths = []

    # Problem-specific metrics for Pendulum
    avg_angles = []  # Average angle from upright
    avg_velocities = []  # Average angular velocity
    avg_actions = []  # Average action magnitude
    time_near_upright = []  # Fraction of time near upright position

    upright_threshold = 0.3  # radians (~17 degrees)

    if verbose:
        print(f"Evaluating for {episodes} episodes (deterministic=True)...")

    for ep in range(episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        finished = False

        # Episode-specific metrics
        ep_angles = []
        ep_velocities = []
        ep_actions = []

        while not finished:
            # Predict action WITHOUT exploration
            action, _states = model.predict(obs, deterministic=True)

            # Apply action to environment
            obs, reward, terminated, truncated, info = env.step(action)
            finished = terminated or truncated

            episode_reward += reward
            episode_length += 1

            # Collect problem-specific metrics
            # Pendulum state: [cos(theta), sin(theta), theta_dot]
            cos_theta = obs[0]
            sin_theta = obs[1]
            theta_dot = obs[2]

            # Compute angle from upright (upright is theta=0)
            theta = np.arctan2(sin_theta, cos_theta)
            ep_angles.append(abs(theta))
            ep_velocities.append(abs(theta_dot))
            ep_actions.append(abs(action[0]) if isinstance(action, np.ndarray) else abs(action))

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Compute episode-level problem-specific metrics
        avg_angles.append(np.mean(ep_angles))
        avg_velocities.append(np.mean(ep_velocities))
        avg_actions.append(np.mean(ep_actions))

        # Compute time near upright
        near_upright = sum(1 for a in ep_angles if a < upright_threshold) / len(ep_angles)
        time_near_upright.append(near_upright)

        if verbose:
            print(f"  Episode {ep + 1}: Reward = {episode_reward:.2f}, "
                  f"Length = {episode_length}, "
                  f"Time near upright = {near_upright:.1%}")

    env.close()

    # Compute aggregate metrics
    metrics = {
        'model_path': model_path,
        'environment': env_id,
        'episodes': episodes,
        'deterministic': True,

        # Return metrics
        'mean_return': float(np.mean(episode_rewards)),
        'std_return': float(np.std(episode_rewards)),
        'min_return': float(np.min(episode_rewards)),
        'max_return': float(np.max(episode_rewards)),
        'median_return': float(np.median(episode_rewards)),

        # Episode length metrics
        'mean_episode_length': float(np.mean(episode_lengths)),
        'std_episode_length': float(np.std(episode_lengths)),

        # Problem-specific metrics
        'mean_angle_from_upright': float(np.mean(avg_angles)),
        'std_angle_from_upright': float(np.std(avg_angles)),
        'mean_angular_velocity': float(np.mean(avg_velocities)),
        'std_angular_velocity': float(np.std(avg_velocities)),
        'mean_action_magnitude': float(np.mean(avg_actions)),
        'std_action_magnitude': float(np.std(avg_actions)),
        'mean_time_near_upright': float(np.mean(time_near_upright)),
        'std_time_near_upright': float(np.std(time_near_upright)),

        # Raw data for further analysis
        'episode_rewards': [float(r) for r in episode_rewards],
        'episode_lengths': [int(l) for l in episode_lengths],

        'timestamp': datetime.now().isoformat()
    }

    if verbose:
        print("EVALUATION RESULTS")
        print(f"Mean Return: {metrics['mean_return']:.2f} ± {metrics['std_return']:.2f}")
        print(f"Episode Length: {metrics['mean_episode_length']:.1f} ± {metrics['std_episode_length']:.1f}")
        print(
            f"Mean Angle from Upright: {np.degrees(metrics['mean_angle_from_upright']):.1f}° ± {np.degrees(metrics['std_angle_from_upright']):.1f}°")
        print(f"Mean Angular Velocity: {metrics['mean_angular_velocity']:.2f} ± {metrics['std_angular_velocity']:.2f}")
        print(f"Time Near Upright: {metrics['mean_time_near_upright']:.1%} ± {metrics['std_time_near_upright']:.1%}")

    return metrics


def evaluate_all_models(
        results_dir: str = "results",
        env_id: str = "Pendulum-v1",
        episodes: int = 10,
        output_dir: str = "evaluation_results"
) -> Dict:
    """
    Evaluate all trained models and create comparison.

    Args:
        results_dir: Directory containing trained models
        env_id: Environment ID
        episodes: Number of evaluation episodes per model
        output_dir: Directory to save evaluation results

    Returns:
        Dictionary containing all evaluation results
    """
    ensure_dir(output_dir)

    all_results = {}

    # Find all model files
    for exp_type in ['baseline', 'custom', 'extension']:
        exp_dir = os.path.join(results_dir, exp_type)
        if not os.path.exists(exp_dir):
            continue

        for filename in os.listdir(exp_dir):
            if filename.endswith('.zip'):
                model_path = os.path.join(exp_dir, filename)
                model_name = f"{exp_type}_{filename.replace('.zip', '')}"

                print(f"Evaluating: {model_name}")

                # Determine if custom reward should be used
                use_custom = exp_type in ['custom', 'extension']

                # Load reward config if custom
                reward_cfg = None
                if use_custom:
                    config_path = f"config/config_{exp_type}.yaml"
                    if os.path.exists(config_path):
                        cfg = load_config(config_path)
                        reward_cfg = cfg.get('reward_config', {})

                try:
                    metrics = evaluate(
                        model_path=model_path,
                        env_id=env_id,
                        episodes=episodes,
                        use_custom_reward=use_custom,
                        reward_cfg=reward_cfg,
                        verbose=True
                    )
                    all_results[model_name] = metrics
                except Exception as e:
                    print(f"Error evaluating {model_name}: {e}")

    # Save all results
    results_file = os.path.join(output_dir, "all_evaluations.json")
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to {results_file}")

    # Create comparison summary
    create_evaluation_summary(all_results, output_dir)

    return all_results


def create_evaluation_summary(results: Dict, output_dir: str):
    """
    Create summary tables and plots from evaluation results.

    Args:
        results: Dictionary of evaluation results
        output_dir: Directory to save outputs
    """
    if not results:
        print("No results to summarize.")
        return

    # Create summary table
    summary_data = []
    for name, metrics in results.items():
        summary_data.append({
            'Model': name,
            'Mean Return': f"{metrics['mean_return']:.2f} ± {metrics['std_return']:.2f}",
            'Time Near Upright': f"{metrics['mean_time_near_upright']:.1%}",
            'Mean Angle (deg)': f"{np.degrees(metrics['mean_angle_from_upright']):.1f}",
            'Mean |Action|': f"{metrics['mean_action_magnitude']:.2f}"
        })

    # Print summary
    print("EVALUATION SUMMARY")

    # Header
    headers = ['Model', 'Mean Return', 'Time Near Upright', 'Mean Angle (deg)', 'Mean |Action|']
    header_str = " | ".join(f"{h:^20}" for h in headers)
    print(header_str)
    print("-" * len(header_str))

    for row in summary_data:
        row_str = " | ".join(f"{row[h]:^20}" for h in headers)
        print(row_str)


    # Create comparison bar plot
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        names = list(results.keys())
        short_names = [n.split('_')[0] + '_' + '_'.join(n.split('_')[1:3]) for n in names]

        # Mean Return
        ax = axes[0, 0]
        returns = [results[n]['mean_return'] for n in names]
        return_stds = [results[n]['std_return'] for n in names]
        ax.bar(range(len(names)), returns, yerr=return_stds, capsize=5, color='steelblue', alpha=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(short_names, rotation=45, ha='right')
        ax.set_ylabel('Mean Return')
        ax.set_title('Mean Return Comparison')
        ax.grid(True, alpha=0.3)

        # Time Near Upright
        ax = axes[0, 1]
        times = [results[n]['mean_time_near_upright'] * 100 for n in names]
        time_stds = [results[n]['std_time_near_upright'] * 100 for n in names]
        ax.bar(range(len(names)), times, yerr=time_stds, capsize=5, color='forestgreen', alpha=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(short_names, rotation=45, ha='right')
        ax.set_ylabel('Time Near Upright (%)')
        ax.set_title('Stability Comparison')
        ax.grid(True, alpha=0.3)

        # Mean Angle
        ax = axes[1, 0]
        angles = [np.degrees(results[n]['mean_angle_from_upright']) for n in names]
        angle_stds = [np.degrees(results[n]['std_angle_from_upright']) for n in names]
        ax.bar(range(len(names)), angles, yerr=angle_stds, capsize=5, color='coral', alpha=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(short_names, rotation=45, ha='right')
        ax.set_ylabel('Mean Angle from Upright (°)')
        ax.set_title('Position Accuracy Comparison')
        ax.grid(True, alpha=0.3)

        # Mean Action Magnitude
        ax = axes[1, 1]
        actions = [results[n]['mean_action_magnitude'] for n in names]
        action_stds = [results[n]['std_action_magnitude'] for n in names]
        ax.bar(range(len(names)), actions, yerr=action_stds, capsize=5, color='purple', alpha=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(short_names, rotation=45, ha='right')
        ax.set_ylabel('Mean |Action|')
        ax.set_title('Control Effort Comparison')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'evaluation_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {plot_path}")
        plt.close()

    except Exception as e:
        print(f"Warning: Could not create comparison plot: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate trained models')
    parser.add_argument('--model', type=str, help='Path to model file')
    parser.add_argument('--env', type=str, default='Pendulum-v1', help='Environment ID')
    parser.add_argument('--episodes', type=int, default=10, help='Number of evaluation episodes')
    parser.add_argument('--custom-reward', action='store_true', help='Use custom reward wrapper')
    parser.add_argument('--render', action='store_true', help='Render environment')
    parser.add_argument('--compare-all', action='store_true', help='Evaluate all models and compare')
    parser.add_argument('--results-dir', type=str, default='results', help='Results directory')
    parser.add_argument('--output-dir', type=str, default='evaluation_results', help='Output directory')

    args = parser.parse_args()

    if args.compare_all:
        evaluate_all_models(
            results_dir=args.results_dir,
            env_id=args.env,
            episodes=args.episodes,
            output_dir=args.output_dir
        )
    elif args.model:
        # Load reward config if using custom reward
        reward_cfg = None
        if args.custom_reward:
            try:
                cfg = load_config('config/config_custom.yaml')
                reward_cfg = cfg.get('reward_config', {})
            except:
                pass

        metrics = evaluate(
            model_path=args.model,
            env_id=args.env,
            episodes=args.episodes,
            use_custom_reward=args.custom_reward,
            reward_cfg=reward_cfg,
            render=args.render,
            verbose=True
        )

        # Save individual evaluation
        output_file = f"evaluation_{os.path.basename(args.model).replace('.zip', '')}.json"
        with open(output_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Results saved to {output_file}")
    else:
        print("Please specify --model or --compare-all")
        parser.print_help()