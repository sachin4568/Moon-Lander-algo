import numpy as np
import random


class LunarLanderEnvironment:
    def __init__(self, screen_width=800, screen_height=600):
        # Physics constants
        self.GRAVITY = 1.62  # Moon's gravity (m/s^2)
        self.MAX_VELOCITY = 5.0  # Maximum safe landing velocity
        self.INITIAL_FUEL = 1000  # Starting fuel amount
        self.FUEL_CONSUMPTION_RATE = 1  # Fuel used per thrust

        # Screen and visualization setup
        self.screen_width = screen_width
        self.screen_height = screen_height

        # Landing zone properties
        self.landing_zone_width = 100
        self.landing_zone_x = self.screen_width / 2

        # Performance tracking
        self.episode_rewards = []
        self.success_rate = []
        self.trajectory = []  # Store positions for trajectory trail

        # Lander initial state
        self.reset()

    def reset(self):
        """Reset the lander to initial state."""
        # Starting position (near top of screen with randomization)
        self.x = self.screen_width / 2 + random.uniform(-100, 100)
        self.y = 50

        # Initial velocities
        self.vertical_velocity = 0
        self.horizontal_velocity = random.uniform(-2, 2)

        # Fuel and state tracking
        self.fuel = self.INITIAL_FUEL
        self.time_steps = 0

        # Reset trajectory
        self.trajectory = [(self.x, self.y)]

        # Reset thrust visualization flags
        self.thrusting_main = False
        self.thrusting_left = False
        self.thrusting_right = False

        return self._get_state()

    def _get_state(self):
        """
        Returns the current state of the lander.
        State includes:
        - Normalized vertical position
        - Vertical velocity
        - Horizontal velocity
        - Remaining fuel (normalized)
        """
        # Enhanced state representation
        return np.array([
            self.y / self.screen_height,  # Vertical position
            self.vertical_velocity / self.MAX_VELOCITY,  # Vertical velocity
            self.horizontal_velocity / self.MAX_VELOCITY,  # Horizontal velocity
            self.fuel / self.INITIAL_FUEL,  # Remaining fuel
            (self.x - self.landing_zone_x) / (self.screen_width / 2),  # Horizontal distance to landing zone
            self.x / self.screen_width  # Normalized horizontal position
        ])

    def step(self, action):
        """
        Execute a single step in the environment.
        Actions: 0 (no thrust), 1 (left thrust), 2 (right thrust), 3 (main thrust)
        """
        # Reset thrusting flags
        self.thrusting_main = False
        self.thrusting_left = False
        self.thrusting_right = False

        # Apply gravity
        self.vertical_velocity += self.GRAVITY * 0.1

        # Apply thrust based on action
        thrust_power = 3.0
        if action == 1 and self.fuel > 0:  # Left thrust
            self.horizontal_velocity += thrust_power * 0.1
            self.fuel -= self.FUEL_CONSUMPTION_RATE
            self.thrusting_left = True
        elif action == 2 and self.fuel > 0:  # Right thrust
            self.horizontal_velocity -= thrust_power * 0.1
            self.fuel -= self.FUEL_CONSUMPTION_RATE
            self.thrusting_right = True
        elif action == 3 and self.fuel > 0:  # Main thrust
            self.vertical_velocity -= thrust_power * 0.15  # Slightly increased effectiveness
            self.fuel -= self.FUEL_CONSUMPTION_RATE
            self.thrusting_main = True

        # Update position
        self.x += self.horizontal_velocity
        self.y += self.vertical_velocity

        # Store position for trajectory
        self.trajectory.append((self.x, self.y))
        # Limit trajectory length to prevent performance issues
        if len(self.trajectory) > 50:
            self.trajectory.pop(0)

        # Calculate reward
        reward = self._calculate_reward(action)

        # Check termination conditions
        done = self._check_termination()

        self.time_steps += 1

        return self._get_state(), reward, done

    def _calculate_reward(self, action):
        """Enhanced reward shaping for better learning"""
        # Base reward is negative to encourage efficiency
        reward = -0.1

        # Distance-based reward component
        landing_x = self.screen_width / 2
        distance_to_center = abs(self.x - landing_x)
        normalized_distance = distance_to_center / (self.screen_width / 2)
        reward -= 0.1 * normalized_distance  # Penalize being far from landing zone

        # Orientation reward (encourages keeping lander upright)
        reward += 0.05 * (1.0 - abs(self.horizontal_velocity) / self.MAX_VELOCITY)

        # Fuel efficiency reward
        if action == 0:  # Reward for not using fuel when appropriate
            reward += 0.01

        # Terminal rewards are handled in _check_termination
        return reward

    def _check_termination(self):
        """Check if episode should terminate and calculate terminal rewards"""
        done = False
        landing_zone_width = self.landing_zone_width
        landing_x = self.landing_zone_x

        # Out of bounds
        if (self.x < 0 or self.x > self.screen_width or
                self.y > self.screen_height):
            done = True
            reward = -100

        # Landing conditions
        elif self.y >= self.screen_height - 50:
            if (landing_x - landing_zone_width / 2 < self.x < landing_x + landing_zone_width / 2):
                # Successful soft landing
                if (abs(self.vertical_velocity) <= self.MAX_VELOCITY and
                        abs(self.horizontal_velocity) <= self.MAX_VELOCITY):
                    # More detailed reward based on landing quality
                    velocity_factor = 1.0 - (abs(self.vertical_velocity) / self.MAX_VELOCITY)
                    position_factor = 1.0 - (abs(self.x - landing_x) / (landing_zone_width / 2))
                    fuel_factor = self.fuel / self.INITIAL_FUEL  # Reward fuel efficiency

                    reward = 100 + 50 * velocity_factor + 25 * position_factor + 25 * fuel_factor
                    done = True
                else:
                    # Hard landing
                    reward = -50
                    done = True
            else:
                # Missed landing zone - reward based on how close it got
                dist_to_landing_zone = min(
                    abs(self.x - (landing_x - landing_zone_width / 2)),
                    abs(self.x - (landing_x + landing_zone_width / 2))
                )
                norm_dist = min(1.0, dist_to_landing_zone / (self.screen_width / 4))
                reward = -75 + 25 * (1 - norm_dist)  # Less penalty if closer to landing zone
                done = True
        else:
            # Not done yet
            return False

        # If we reach here, episode is done
        if done:
            self.episode_rewards.append(reward)
            return True

        return False