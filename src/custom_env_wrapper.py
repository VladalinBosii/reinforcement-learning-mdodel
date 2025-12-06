"""
This script implements a custom reward function for the Pendulum-v1 environment.
The default reward in Pendulum-v1 is: -(theta^2 + 0.1*theta_dot^2 + 0.001*action^2)
where theta is the angle from upright position.

This custom reward function aims to:
1. Provide stronger incentives for being close to upright
2. Penalize high angular velocities more (for stability)
3. Add bonuses for maintaining stable upright position
4. Encourage smoother control actions
"""

import gymnasium as gym
from gymnasium import RewardWrapper
import numpy as np


class CustomRewardWrapper(RewardWrapper):
    """
    Custom reward wrapper for the Pendulum-v1 environment.

    Design Rationale:
    -----------------
    The default Pendulum-v1 reward is: -(theta^2 + 0.1*theta_dot^2 + 0.001*action^2)

    This can lead to:
    - Slow convergence because the reward signal is relatively sparse
    - Oscillatory behavior as the agent doesn't get enough penalty for high velocities
    - Suboptimal control smoothness

    This custom reward addresses these issues by:
    1. Adding a bonus for being close to upright (within threshold)
    2. Applying stronger velocity penalties when far from upright
    3. Including an action smoothness term
    4. Providing progressive rewards based on angle proximity

    This creates a richer reward landscape that guides the agent more effectively
    toward the desired behavior: swing up and balance with minimal oscillation.
    """

    def __init__(self, env: gym.Env, cfg: dict = None):
        """
        Initialize the custom reward wrapper.

        Args:
            env: The environment to wrap
            cfg: Configuration dictionary (optional)
        """
        super().__init__(env)
        self.cfg = cfg or {}

        # Reward shaping parameters (can be overridden via cfg)
        self.upright_bonus = self.cfg.get('upright_bonus', 2.0)
        self.upright_threshold = self.cfg.get('upright_threshold', 0.3)  # radians (~17 degrees)
        self.velocity_penalty_scale = self.cfg.get('velocity_penalty_scale', 0.2)
        self.action_penalty_scale = self.cfg.get('action_penalty_scale', 0.005)
        self.stability_bonus = self.cfg.get('stability_bonus', 1.0)
        self.stability_vel_threshold = self.cfg.get('stability_vel_threshold', 0.5)

        # Track previous action for smoothness bonus
        self.prev_action = None
        self.action_smoothness_scale = self.cfg.get('action_smoothness_scale', 0.002)

        # Cumulative steps near upright (for stability tracking)
        self.steps_upright = 0
        self.consecutive_upright_bonus_scale = self.cfg.get('consecutive_upright_bonus_scale', 0.01)

    def reward(self, reward: float) -> float:
        """
        Compute custom reward based on the environment state.

        The reward parameter is the default reward from the environment.
        We modify it to create a richer learning signal.

        Args:
            reward: Default reward from environment

        Returns:
            Modified reward value
        """
        # Get current state information
        # Pendulum observation: [cos(theta), sin(theta), theta_dot]
        obs = self.env.unwrapped.state  # [theta, theta_dot]
        theta = obs[0]  # angle from upright
        theta_dot = obs[1]  # angular velocity

        # Normalize theta to [-pi, pi]
        theta_normalized = ((theta + np.pi) % (2 * np.pi)) - np.pi
        abs_theta = abs(theta_normalized)

        # Start with base reward (normalized to be less negative)
        # Default reward range is approximately [-16.27, 0]
        # We shift it to make learning easier
        custom_reward = reward / 16.27  # Normalize to roughly [-1, 0]

        # 1. Upright bonus: Extra reward for being close to upright
        if abs_theta < self.upright_threshold:
            # Proportional bonus based on how close to perfectly upright
            upright_factor = 1.0 - (abs_theta / self.upright_threshold)
            custom_reward += self.upright_bonus * upright_factor
            self.steps_upright += 1
        else:
            self.steps_upright = 0

        # 2. Progressive angle reward: Smoother reward based on angle
        # This helps during swing-up phase
        angle_progress = (np.pi - abs_theta) / np.pi  # 0 when at bottom, 1 when upright
        custom_reward += angle_progress * 0.5

        # 3. Velocity penalty: Stronger penalty for high velocities when near upright
        # This encourages stable balancing rather than oscillation
        if abs_theta < np.pi / 2:  # Upper half
            velocity_penalty = self.velocity_penalty_scale * (theta_dot ** 2)
            custom_reward -= velocity_penalty

        # 4. Stability bonus: Reward for being upright AND having low velocity
        if abs_theta < self.upright_threshold and abs(theta_dot) < self.stability_vel_threshold:
            custom_reward += self.stability_bonus

            # Extra bonus for consecutive stable steps
            custom_reward += self.steps_upright * self.consecutive_upright_bonus_scale

        # 5. Action smoothness: Penalize large changes in action
        if self.prev_action is not None:
            action = self.env.unwrapped.last_u  # Get current action
            if action is not None:
                action_change = abs(action - self.prev_action)
                custom_reward -= self.action_smoothness_scale * (action_change ** 2)

        # Store current action for next step
        try:
            self.prev_action = self.env.unwrapped.last_u
        except:
            pass

        return float(custom_reward)

    def reset(self, **kwargs):
        """Reset the wrapper state along with the environment."""
        self.prev_action = None
        self.steps_upright = 0
        return self.env.reset(**kwargs)
