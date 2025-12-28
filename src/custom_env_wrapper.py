"""
Custom reward wrapper for Blackjack-v1 environment.
Implements reward shaping to incentivize specific behaviors.
"""

import gymnasium as gym
import numpy as np


class CustomRewardWrapper(gym.Wrapper):
    """
    Wraps Blackjack-v1 environment with custom reward shaping.

    Default Blackjack rewards: {-1: loss, 0: draw, +1: win}

    Custom rewards encourage:
    - Getting to 21 without busting (bonus_21)
    - Safe play (not exceeding 17+ without good reason)
    - Risky plays when justified (high dealer card)
    """

    def __init__(self, env, reward_config: dict = None):
        super().__init__(env)
        self.reward_config = reward_config or {}

        # Reward bonuses
        self.bonus_21 = self.reward_config.get('bonus_21', 0.5)
        self.bonus_safe = self.reward_config.get('bonus_safe', 0.2)
        self.penalty_bust = self.reward_config.get('penalty_bust', -0.5)
        self.bonus_high_risk = self.reward_config.get('bonus_high_risk', 0.3)

        # Store previous state for detecting busts
        self.prev_player_sum = None
        self.prev_usable_ace = None
        self.episode_busted = False

    def reset(self, **kwargs):
        """Reset environment and state tracking."""
        obs, info = self.env.reset(**kwargs)
        player_sum, dealer_card, usable_ace = obs
        self.prev_player_sum = player_sum
        self.prev_usable_ace = usable_ace
        self.episode_busted = False
        return obs, info

    def step(self, action):

        obs, reward, terminated, truncated, info = self.env.step(action)
        player_sum, dealer_card, usable_ace = obs
        shaped_reward = float(reward)

        if terminated and reward == -1 and action == 1:  # Hit action led to loss
            # This is likely a bust
            shaped_reward += self.penalty_bust
            self.episode_busted = True

        # Reward for reaching exactly 21 without busting
        if player_sum == 21 and not self.episode_busted:
            shaped_reward += self.bonus_21

        # Reward for safe play: reaching 17+ (natural stopping point)
        if 17 <= player_sum <= 20 and action == 0:
            shaped_reward += self.bonus_safe

        # Bonus for risky plays that paid off (hit on high hand when dealer has weak card)
        if action == 1 and player_sum >= 17:
            if reward == 1:
                shaped_reward += self.bonus_high_risk

        # Update previous state
        self.prev_player_sum = player_sum
        self.prev_usable_ace = usable_ace

        return obs, shaped_reward, terminated, truncated, info
