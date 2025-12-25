"""
Custom reward wrapper for Taxi-v3 environment.
Implements correct state decoding and reward shaping.
"""

import gymnasium as gym
import numpy as np

# Reward constants for Taxi-v3
# These are the actual rewards from the environment
TAXI_STEP_REWARD = -1  # Default step penalty
TAXI_DROPOFF_SUCCESS = 20  # Successful passenger dropoff
TAXI_ILLEGAL_PICKUP = -10  # Attempting pickup where no passenger
TAXI_ILLEGAL_DROPOFF = -10  # Attempting dropoff at wrong location

class CustomRewardWrapper(gym.Wrapper):
    """
    Wraps Taxi-v3 environment with custom reward shaping.
    Correctly decodes the discrete state into (row, col, pass_loc, dest_idx).
    """

    def __init__(self, env, reward_config: dict = None):
        super().__init__(env)
        self.reward_config = reward_config or {}
        self.bonus_pickup = self.reward_config.get('bonus_pickup', 10.0)
        self.bonus_dropoff = self.reward_config.get('bonus_dropoff', 20.0)
        self.proximity_weight = self.reward_config.get('proximity_weight', 1.5)
        self.prev_distance = None
        self.prev_pass_loc = None

        self.locations = [(0, 0), (0, 4), (4, 0), (4, 3)]

    def _decode_state(self, state):
        """
        Correctly decodes the Taxi-v3 integer state (0-499).
        """
        dest_idx = state % 4
        state //= 4
        pass_loc = state % 5
        state //= 5
        taxi_col = state % 5
        taxi_row = state // 5
        return taxi_row, taxi_col, pass_loc, dest_idx

    def _get_distance_to_target(self, taxi_row, taxi_col, pass_loc, dest_idx):
        """Calculates Manhattan distance to current objective."""
        if pass_loc < 4:
            target_row, target_col = self.locations[pass_loc]
        else:
            target_row, target_col = self.locations[dest_idx]

        return abs(taxi_row - target_row) + abs(taxi_col - target_col)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        r, c, p, d = self._decode_state(obs)
        self.prev_distance = self._get_distance_to_target(r, c, p, d)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # 1. Start with the default environment reward
        custom_reward = reward

        # 2. Add Potential-Based Shaping
        r, c, p, d = self._decode_state(obs)
        curr_distance = self._get_distance_to_target(r, c, p, d)

        if self.prev_distance is not None:
            # Reward for reducing distance (moving closer)
            # Penalize for increasing distance (moving away)
            dist_change = self.prev_distance - curr_distance
            custom_reward += dist_change * self.proximity_weight

        self.prev_distance = curr_distance

        if action == 4:  # Pickup action
            if self.prev_pass_loc is not None and self.prev_pass_loc < 4 and p == 4:
                custom_reward += self.bonus_pickup
        if action == 5:  # Dropoff action
            if reward == TAXI_DROPOFF_SUCCESS:
                custom_reward += self.bonus_dropoff

        self.prev_pass_loc = p

        return obs, custom_reward, terminated, truncated, info