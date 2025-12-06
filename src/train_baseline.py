"""
This script trains a SAC agent on the Pendulum-v1 environment using the default
reward function. It runs multiple trials for robustness and logs all metrics
for analysis.

Usage:
"""

from stable_baselines3 import PPO, DQN, A2C, SAC
import gymnasium as gym
from utils import load_config, ensure_dir, compute_metrics, moving_average
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.results_plotter import load_results, ts2xy
import os
import numpy as np
import argparse
import json
from datetime import datetime


def get_algorithm(algo_name: str):
    """Get algorithm class from name."""
    algorithms = {
        'PPO': PPO,
        'DQN': DQN,
        'A2C': A2C,
        'SAC': SAC
    }
    if algo_name not in algorithms:
        raise ValueError(f"Unknown algorithm: {algo_name}. Available: {list(algorithms.keys())}")
    return algorithms[algo_name]


def train_baseline(cfg_path: str = "config/config_baseline.yaml"):
    """
    Train baseline model on the environment with default rewards.

    Args:
        cfg_path: Path to configuration file
    """
    # Load configuration
    cfg = load_config(cfg_path)

    print("BASELINE TRAINING")
    print(f"Environment: {cfg['environment']}")
    print(f"Algorithm: {cfg['algorithm']}")
    print(f"Total timesteps: {cfg['timesteps']}")
    print(f"Number of trials: {cfg['num_trials']}")

    # Create directories
    log_base = cfg.get('log_dir', 'logs/baseline')
    results_base = cfg.get('results_dir', 'results/baseline')
    ensure_dir(log_base)
    ensure_dir(results_base)

    # Get algorithm class
    AlgoClass = get_algorithm(cfg['algorithm'])

    # Store results from all trials
    all_trial_metrics = []

    for trial in range(1, cfg['num_trials'] + 1):
        print(f"\n--- Trial {trial}/{cfg['num_trials']} ---")

        # Create directories for this trial
        trial_log_dir = f"{log_base}/{cfg['algorithm']}_trial{trial}"
        trial_checkpoint_dir = f"{trial_log_dir}/checkpoints"
        ensure_dir(trial_log_dir)
        ensure_dir(trial_checkpoint_dir)

        # Create environment with monitoring
        env = gym.make(cfg['environment'])
        env = Monitor(env, trial_log_dir, allow_early_resets=True)

        # Create evaluation environment
        eval_env = gym.make(cfg['environment'])
        eval_env = Monitor(eval_env, f"{trial_log_dir}/eval", allow_early_resets=True)

        # Get hyperparameters
        hyperparams = cfg.get('hyperparameters', {})

        # Create model
        model = AlgoClass(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=trial_log_dir,
            **hyperparams
        )

        # Create callbacks
        checkpoint_callback = CheckpointCallback(
            save_freq=cfg["checkpoint_freq"],
            save_path=trial_checkpoint_dir,
            name_prefix=f"{cfg['algorithm']}_baseline"
        )

        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=f"{trial_log_dir}/best_model",
            log_path=f"{trial_log_dir}/eval_results",
            eval_freq=cfg.get('eval_freq', 10000),
            n_eval_episodes=cfg.get('eval_episodes', 10),
            deterministic=True,
            render=False
        )

        # Train the model
        print(f"Training for {cfg['timesteps']} timesteps...")
        model.learn(
            total_timesteps=cfg["timesteps"],
            callback=[checkpoint_callback, eval_callback],
            progress_bar=True
        )

        # Save final model
        model_path = f"{results_base}/{cfg['algorithm']}_trial{trial}"
        model.save(model_path)
        print(f"Model saved to {model_path}")

        # Load training results and compute metrics
        try:
            x, y = ts2xy(load_results(trial_log_dir), 'timesteps')

            metrics = compute_metrics(y)
            metrics['trial'] = trial
            metrics['final_timestep'] = x[-1] if len(x) > 0 else 0
            all_trial_metrics.append(metrics)

            print(f"\nTrial {trial} Results:")
            print(f"  Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
            print(f"  Final 100 Mean: {metrics['final_100_mean']:.2f} ± {metrics['final_100_std']:.2f}")
            print(f"  Max Reward: {metrics['max_reward']:.2f}")
            print(f"  Convergence Episode: {metrics['convergence_episode']}")
        except Exception as e:
            print(f"Warning: Could not compute metrics for trial {trial}: {e}")

        # Clean up
        env.close()
        eval_env.close()

    # Aggregate results across trials
    print("AGGREGATE RESULTS (Baseline)")

    if all_trial_metrics:
        # Compute aggregate statistics
        mean_rewards = [m['mean_reward'] for m in all_trial_metrics]
        final_means = [m['final_100_mean'] for m in all_trial_metrics]
        convergence_eps = [m['convergence_episode'] for m in all_trial_metrics]

        aggregate_results = {
            'experiment': 'baseline',
            'environment': cfg['environment'],
            'algorithm': cfg['algorithm'],
            'timesteps': cfg['timesteps'],
            'num_trials': cfg['num_trials'],
            'mean_reward_across_trials': float(np.mean(mean_rewards)),
            'std_reward_across_trials': float(np.std(mean_rewards)),
            'final_100_mean_across_trials': float(np.mean(final_means)),
            'final_100_std_across_trials': float(np.std(final_means)),
            'convergence_episode_mean': float(np.mean(convergence_eps)),
            'convergence_episode_std': float(np.std(convergence_eps)),
            'individual_trials': all_trial_metrics,
            'timestamp': datetime.now().isoformat()
        }

        print(
            f"Mean Reward: {aggregate_results['mean_reward_across_trials']:.2f} ± {aggregate_results['std_reward_across_trials']:.2f}")
        print(
            f"Final 100 Mean: {aggregate_results['final_100_mean_across_trials']:.2f} ± {aggregate_results['final_100_std_across_trials']:.2f}")
        print(
            f"Convergence Episode: {aggregate_results['convergence_episode_mean']:.0f} ± {aggregate_results['convergence_episode_std']:.0f}")

        # Save aggregate results
        results_file = f"{results_base}/baseline_results.json"
        with open(results_file, 'w') as f:
            json.dump(aggregate_results, f, indent=2)
        print(f"\nResults saved to {results_file}")

    print("\nBaseline training complete!")
    return aggregate_results if all_trial_metrics else None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train baseline model')
    parser.add_argument('--config', type=str, default='config/config_baseline.yaml',
                        help='Path to configuration file')
    args = parser.parse_args()

    train_baseline(args.config)
