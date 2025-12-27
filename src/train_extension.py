"""
This script trains a PPO agent on the Blackjack-v1 environment.
PPO is more sample-efficient than DQN for simple environments like Blackjack.
It runs multiple trials for robustness and logs all metrics for analysis.
"""

import argparse
import json
from datetime import datetime

import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from torch import nn as torch_nn

from utils import (
    load_config, ensure_dir, compute_metrics, convert_numpy_to_python,
    get_algorithm, get_hyperparameters, create_training_env, create_eval_env
)


def get_policy_kwargs(config: dict):
    """
    Extract and build policy kwargs from config.
    """
    if 'policy_kwargs' not in config:
        return {}

    policy_cfg = config['policy_kwargs']
    policy_kwargs = {}

    # Copy network architecture
    if 'net_arch' in policy_cfg:
        policy_kwargs['net_arch'] = policy_cfg['net_arch']

    # Convert activation function string to torch activation
    if 'activation_fn' in policy_cfg:
        activation_name = policy_cfg['activation_fn'].lower()
        activation_map = {
            'relu': torch_nn.ReLU,
            'tanh': torch_nn.Tanh,
            'elu': torch_nn.ELU,
        }
        policy_kwargs['activation_fn'] = activation_map.get(activation_name, torch_nn.ReLU)

    # Copy other kwargs
    if 'normalize_images' in policy_cfg:
        policy_kwargs['normalize_images'] = policy_cfg['normalize_images']

    return policy_kwargs


def train_extension(cfg_path: str = "config/config_extension.yaml"):
    """
    Train model with PPO algorithm on the environment.

    Args:
        cfg_path: Path to configuration file
    """
    # Load configuration
    cfg = load_config(cfg_path)

    print("="*60)
    print("EXTENSION TRAINING (PPO Algorithm)")
    print("="*60)
    print(f"Environment: {cfg['environment']}")
    print(f"Algorithm: {cfg['algorithm']}")
    print(f"Total timesteps: {cfg['timesteps']}")
    print(f"Number of trials: {cfg['num_trials']}")

    # Print architecture
    policy_cfg = cfg.get('policy_kwargs', {})
    if 'net_arch' in policy_cfg:
        print(f"Network Architecture: {policy_cfg['net_arch']}")
    if 'activation_fn' in policy_cfg:
        print(f"Activation Function: {policy_cfg['activation_fn']}")

    print("="*60)

    # Create directories
    log_base = cfg.get('log_dir', 'logs/extension')
    results_base = cfg.get('results_dir', 'results/extension')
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

        # Create environments
        env = create_training_env(
            cfg['environment'],
            trial_log_dir,
            reward_config=None,
            use_custom_reward=False
        )

        eval_env = create_eval_env(
            cfg['environment'],
            f"{trial_log_dir}/eval",
            reward_config=None,
            use_custom_reward=False
        )

        # Get algorithm-specific hyperparameters
        hyperparams = get_hyperparameters(cfg['algorithm'], cfg)

        # Get policy kwargs
        policy_kwargs = get_policy_kwargs(cfg)

        # Create model
        model = AlgoClass(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=trial_log_dir,
            seed=cfg.get('seed', 42) + trial,
            policy_kwargs=policy_kwargs,
            **hyperparams
        )

        # Create callbacks
        checkpoint_callback = CheckpointCallback(
            save_freq=cfg.get("checkpoint_freq", 5000),
            save_path=trial_checkpoint_dir,
            name_prefix=f"{cfg['algorithm']}_extension"
        )

        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=f"{trial_log_dir}/best_model",
            log_path=f"{trial_log_dir}/eval_results",
            eval_freq=cfg.get('eval_freq', 5000),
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
            print(f" Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
            print(f" Final 100 Mean: {metrics['final_100_mean']:.2f} ± {metrics['final_100_std']:.2f}")
            print(f" Max Reward: {metrics['max_reward']:.2f}")
            print(f" Convergence Episode: {metrics['convergence_episode']}")
        except Exception as e:
            print(f"Warning: Could not compute metrics for trial {trial}: {e}")

        # Clean up
        env.close()
        eval_env.close()

    # Aggregate results across trials
    print("\n" + "="*60)
    print("AGGREGATE RESULTS (Extension - PPO)")
    print("="*60)

    if all_trial_metrics:
        # Compute aggregate statistics
        mean_rewards = [m['mean_reward'] for m in all_trial_metrics]
        final_means = [m['final_100_mean'] for m in all_trial_metrics]
        convergence_eps = [m['convergence_episode'] for m in all_trial_metrics]

        aggregate_results = {
            'experiment': 'extension',
            'environment': cfg['environment'],
            'algorithm': cfg['algorithm'],
            'timesteps': cfg['timesteps'],
            'num_trials': cfg['num_trials'],
            'policy_kwargs': cfg.get('policy_kwargs', {}),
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
        results_file = f"{results_base}/extension_results.json"
        with open(results_file, 'w') as f:
            json.dump(convert_numpy_to_python(aggregate_results), f, indent=2)

        print(f"\nResults saved to {results_file}")
        print("\nExtension training complete!")
        return aggregate_results
    else:
        print("No successful trials!")
        return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train extension model')
    parser.add_argument('--config', type=str, default='config/config_extension.yaml',
                        help='Path to configuration file')
    args = parser.parse_args()

    train_extension(args.config)
