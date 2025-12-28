import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN, PPO
import json
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from utils import BlackjackObservationWrapper

BEST_MODELS = {
    'baseline': {
        'path': 'results/baseline/DQN_trial3',
        'algorithm': DQN,
        'trial': 3,
    },
    'custom_reward': {
        'path': 'results/custom_reward/DQN_trial1',
        'algorithm': DQN,
        'trial': 1,
    },
    'extension': {
        'path': 'results/extension/PPO_trial2',
        'algorithm': PPO,
        'trial': 2,
    }
}

NUM_EVAL_EPISODES = 1000


def evaluate_model(model_name, model_config, num_episodes=NUM_EVAL_EPISODES):
    """
    Load a trained model and evaluate it based on game outcomes and performance metrics.
    """
    print(f"\n{'=' * 60}")
    print(f"Evaluating {model_name.upper()} (Trial {model_config['trial']})")
    print(f"{'=' * 60}")
    print(f"Model path: {model_config['path']}")
    print(f"Evaluation episodes: {num_episodes}")

    # Create environment with DEFAULT rewards
    env = gym.make('Blackjack-v1')
    env = BlackjackObservationWrapper(env)

    # Load model
    try:
        model = model_config['algorithm'].load(model_config['path'])
        print(f"✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None

    # Track outcomes and episode data
    wins = 0
    losses = 0
    draws = 0
    episode_rewards = []
    episode_lengths = []

    print(f"\nRunning {num_episodes} episodes...")
    for episode in range(num_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1

        # Record metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Classify outcome based on final reward
        if reward == 1.0:
            wins += 1
        elif reward == -1.0:
            losses += 1
        else:  # reward == 0.0
            draws += 1

        # Progress indicator
        if (episode + 1) % 100 == 0:
            print(f"  Completed {episode + 1}/{num_episodes} episodes")

    env.close()

    # Compute metrics
    win_rate = wins / num_episodes * 100
    loss_rate = losses / num_episodes * 100
    draw_rate = draws / num_episodes * 100
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_episode_length = np.mean(episode_lengths)
    std_episode_length = np.std(episode_lengths)

    metrics = {
        'model_name': model_name,
        'trial': model_config['trial'],
        'num_eval_episodes': num_episodes,
        'wins': wins,
        'losses': losses,
        'draws': draws,
        'win_rate': win_rate,
        'loss_rate': loss_rate,
        'draw_rate': draw_rate,
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'mean_episode_length': mean_episode_length,
        'std_episode_length': std_episode_length,
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
    }

    # Print results
    print(f"\n{'=' * 60}")
    print(f"EVALUATION RESULTS - {model_name.upper()}")
    print(f"{'=' * 60}")
    print(f"Game Outcomes:")
    print(f"  Wins:    {wins:5d} ({win_rate:6.2f}%)")
    print(f"  Losses:  {losses:5d} ({loss_rate:6.2f}%)")
    print(f"  Draws:   {draws:5d} ({draw_rate:6.2f}%)")
    print(f"  Total:   {num_episodes:5d}")
    print(f"\nPerformance Metrics:")
    print(f"  Mean Reward:         {mean_reward:7.4f} ± {std_reward:.4f}")
    print(f"  Mean Episode Length: {mean_episode_length:7.2f} ± {std_episode_length:.2f}")

    return metrics


def plot_win_rate_comparison(all_results, save_path='eval_plots/win_rate_comparison.png'):
    """Plot win rate comparison across models."""
    models = list(all_results.keys())
    win_rates = [all_results[m]['win_rate'] for m in models]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(models, win_rates, color=['#2180A8', '#32B8C6', '#A86040'], alpha=0.7, edgecolor='black')

    # Add value labels on bars
    for bar, rate in zip(bars, win_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

    ax.set_ylabel('Win Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Win Rate Comparison - 1000 Episodes', fontsize=13, fontweight='bold')
    ax.set_ylim(0, 50)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def plot_outcome_distribution(all_results, save_path='eval_plots/outcome_distribution.png'):
    """Plot stacked bar chart of win/loss/draw distribution."""
    models = list(all_results.keys())
    wins = [all_results[m]['wins'] for m in models]
    losses = [all_results[m]['losses'] for m in models]
    draws = [all_results[m]['draws'] for m in models]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(models))
    width = 0.5

    ax.bar(x, wins, width, label='Wins', color='#4CAF50', alpha=0.8)
    ax.bar(x, losses, width, bottom=wins, label='Losses', color='#F44336', alpha=0.8)
    ax.bar(x, draws, width, bottom=np.array(wins) + np.array(losses), label='Draws', color='#FFC107', alpha=0.8)

    ax.set_ylabel('Number of Episodes', fontsize=12, fontweight='bold')
    ax.set_title('Outcome Distribution (1000 Episodes)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # Add percentage labels
    for i, model in enumerate(models):
        total = NUM_EVAL_EPISODES
        y_pos = 1020  # Just above the bars
        ax.text(i, wins[i] / 2, f'{wins[i]}', ha='center', va='center', fontweight='bold', color='white')
        ax.text(i, wins[i] + losses[i] / 2, f'{losses[i]}', ha='center', va='center', fontweight='bold', color='white')
        ax.text(i, wins[i] + losses[i] + draws[i] / 2, f'{draws[i]}', ha='center', va='center', fontweight='bold',
                color='white')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def plot_performance_metrics(all_results, save_path='eval_plots/performance_metrics.png'):
    """Plot mean reward and episode length comparison."""
    models = list(all_results.keys())
    mean_rewards = [all_results[m]['mean_reward'] for m in models]
    std_rewards = [all_results[m]['std_reward'] for m in models]
    mean_lengths = [all_results[m]['mean_episode_length'] for m in models]
    std_lengths = [all_results[m]['std_episode_length'] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Mean Reward
    x = np.arange(len(models))
    width = 0.5
    bars1 = ax1.bar(x, mean_rewards, width, color=['#2180A8', '#32B8C6', '#A86040'], alpha=0.7, edgecolor='black')
    ax1.errorbar(x, mean_rewards, yerr=std_rewards, fmt='none', ecolor='black', capsize=5, capthick=2)

    ax1.set_ylabel('Mean Reward', fontsize=11, fontweight='bold')
    ax1.set_title('Mean Episode Reward', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')

    for bar, reward in zip(bars1, mean_rewards):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{reward:.4f}', ha='center', va='bottom', fontsize=9)

    # Mean Episode Length
    bars2 = ax2.bar(x, mean_lengths, width, color=['#2180A8', '#32B8C6', '#A86040'], alpha=0.7, edgecolor='black')
    ax2.errorbar(x, mean_lengths, yerr=std_lengths, fmt='none', ecolor='black', capsize=5, capthick=2)

    ax2.set_ylabel('Average Episode Length', fontsize=11, fontweight='bold')
    ax2.set_title('Mean Episode Length (Actions)', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')

    for bar, length in zip(bars2, mean_lengths):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{length:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def plot_summary_comparison(all_results, save_path='eval_plots/summary_comparison.png'):
    """Create a comprehensive summary visualization."""
    models = list(all_results.keys())

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Comprehensive Model Evaluation Summary', fontsize=14, fontweight='bold')

    # Plot 1: Win Rate
    ax = axes[0, 0]
    win_rates = [all_results[m]['win_rate'] for m in models]
    ax.bar(models, win_rates, color=['#2180A8', '#32B8C6', '#A86040'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Win Rate (%)', fontweight='bold')
    ax.set_title('Win Rate Comparison', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for i, rate in enumerate(win_rates):
        ax.text(i, rate + 0.5, f'{rate:.1f}%', ha='center', fontweight='bold')

    # Plot 2: Mean Reward
    ax = axes[0, 1]
    mean_rewards = [all_results[m]['mean_reward'] for m in models]
    std_rewards = [all_results[m]['std_reward'] for m in models]
    ax.bar(models, mean_rewards, color=['#2180A8', '#32B8C6', '#A86040'], alpha=0.7, edgecolor='black')
    ax.errorbar(range(len(models)), mean_rewards, yerr=std_rewards, fmt='none', ecolor='black', capsize=5)
    ax.set_ylabel('Mean Reward', fontweight='bold')
    ax.set_title('Mean Episode Reward', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # Plot 3: Episode Length
    ax = axes[1, 0]
    mean_lengths = [all_results[m]['mean_episode_length'] for m in models]
    ax.bar(models, mean_lengths, color=['#2180A8', '#32B8C6', '#A86040'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Avg Episode Length', fontweight='bold')
    ax.set_title('Mean Episode Length', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for i, length in enumerate(mean_lengths):
        ax.text(i, length + 0.02, f'{length:.2f}', ha='center', fontweight='bold')

    # Plot 4: Outcome Percentages
    ax = axes[1, 1]
    win_pcts = [all_results[m]['win_rate'] for m in models]
    loss_pcts = [all_results[m]['loss_rate'] for m in models]
    draw_pcts = [all_results[m]['draw_rate'] for m in models]

    x = np.arange(len(models))
    width = 0.6
    ax.bar(x, win_pcts, width, label='Win %', color='#4CAF50', alpha=0.8)
    ax.bar(x, loss_pcts, width, bottom=win_pcts, label='Loss %', color='#F44336', alpha=0.8)
    ax.bar(x, draw_pcts, width, bottom=np.array(win_pcts) + np.array(loss_pcts),
           label='Draw %', color='#FFC107', alpha=0.8)

    ax.set_ylabel('Percentage (%)', fontweight='bold')
    ax.set_title('Outcome Distribution (%)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def create_summary_table(all_results, save_path='eval_plots/summary_table.csv'):
    """Create a summary table for report inclusion."""
    data = []
    for model_name, metrics in all_results.items():
        data.append({
            'Model': model_name.replace('_', ' ').title(),
            'Win Rate (%)': f"{metrics['win_rate']:.2f}",
            'Loss Rate (%)': f"{metrics['loss_rate']:.2f}",
            'Draw Rate (%)': f"{metrics['draw_rate']:.2f}",
            'Mean Reward': f"{metrics['mean_reward']:.4f} ± {metrics['std_reward']:.4f}",
            'Avg Episode Length': f"{metrics['mean_episode_length']:.2f} ± {metrics['std_episode_length']:.2f}",
            'Episodes': metrics['num_eval_episodes']
        })

    df = pd.DataFrame(data)
    df.to_csv(save_path, index=False)
    print(f"✓ Saved: {save_path}")

    print("\n" + "=" * 100)
    print("SUMMARY TABLE")
    print("=" * 100)
    print(df.to_string(index=False))
    print("=" * 100)

    return df


def main():
    """Run evaluation on all three models."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION - GAME OUTCOME COMPARISON")
    print("=" * 60)
    print(f"Timestamp: {datetime.now().isoformat()}")

    all_results = {}

    # Evaluate each model
    for model_name, model_config in BEST_MODELS.items():
        metrics = evaluate_model(model_name, model_config)
        if metrics:
            all_results[model_name] = metrics

    # Comparative analysis
    print("\n" + "=" * 60)
    print("COMPARATIVE SUMMARY")
    print("=" * 60)

    if all_results:
        # Find best model by win rate
        best_model = max(all_results.items(), key=lambda x: x[1]['win_rate'])

        print(f"\n✓ BEST MODEL: {best_model[0].upper()}")
        print(f"  Win Rate: {best_model[1]['win_rate']:.2f}%")
        print(f"  Mean Reward: {best_model[1]['mean_reward']:.4f}")
        print(f"  Mean Episode Length: {best_model[1]['mean_episode_length']:.2f}")

        # Ranking by win rate
        print(f"\nRanking by win rate (higher is better):")
        sorted_results = sorted(all_results.items(), key=lambda x: x[1]['win_rate'], reverse=True)
        for rank, (name, metrics) in enumerate(sorted_results, 1):
            print(
                f"  {rank}. {name:20s} → wins: {metrics['wins']:4d} ({metrics['win_rate']:6.2f}%), reward: {metrics['mean_reward']:7.4f}")

        # Comparative table in console
        print(f"\n{'Model':<20} {'Win%':<10} {'Loss%':<10} {'Draw%':<10} {'Mean Reward':<20} {'Avg Episode Len':<15}")
        print("-" * 85)
        for name, metrics in sorted_results:
            print(
                f"{name:<20} {metrics['win_rate']:<10.2f} {metrics['loss_rate']:<10.2f} {metrics['draw_rate']:<10.2f} "
                f"{metrics['mean_reward']:<20.4f} {metrics['mean_episode_length']:<15.2f}")

        # Generate visualizations
        print("\n" + "=" * 60)
        print("GENERATING VISUALIZATIONS")
        print("=" * 60)

        import os
        os.makedirs('eval_plots', exist_ok=True)

        plot_win_rate_comparison(all_results)
        plot_outcome_distribution(all_results)
        plot_performance_metrics(all_results)
        plot_summary_comparison(all_results)
        create_summary_table(all_results)

        # Save results
        output_file = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, 'w') as f:
            json_results = {
                'timestamp': datetime.now().isoformat(),
                'evaluation_type': 'GAME_OUTCOME_COMPARISON',
                'num_eval_episodes': NUM_EVAL_EPISODES,
                'results': {k: {
                    'wins': int(v['wins']),
                    'losses': int(v['losses']),
                    'draws': int(v['draws']),
                    'win_rate': float(v['win_rate']),
                    'loss_rate': float(v['loss_rate']),
                    'draw_rate': float(v['draw_rate']),
                    'mean_reward': float(v['mean_reward']),
                    'std_reward': float(v['std_reward']),
                    'mean_episode_length': float(v['mean_episode_length']),
                    'std_episode_length': float(v['std_episode_length']),
                } for k, v in all_results.items()}
            }
            json.dump(json_results, f, indent=2)

        print(f"\n✓ Results saved to {output_file}")


if __name__ == '__main__':
    main()
