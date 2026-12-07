"""2D drone that flies to a target point.

The same equations are re-implemented in drone_demo/src/main.cpp, so the policy
trained here sees identical physics on the microcontroller.
"""
import numpy as np
import gymnasium as gym

G = 9.81          # gravity [m/s^2]
DT = 0.05         # time step [s]
ANG_ACC = 30.0    # angular acceleration at full differential thrust [rad/s^2]
ANG_DRAG = 2.0    # angular damping [1/s]
DRAG = 0.5        # linear drag [1/s]
X_LIMIT, Y_LIMIT, ANGLE_LIMIT = 2.3, 1.8, 1.4  # episode ends outside these


def physics_step(s, action):
    """s = [x, y, vx, vy, theta, omega]; action = two rotor commands in [-1, 1] (left, right)."""
    x, y, vx, vy, th, w = s
    u = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0      # rotor thrusts in [0, 1]; 0.5 each = hover
    thrust = G * (u[0] + u[1])
    ax = -thrust * np.sin(th) - DRAG * vx
    ay = thrust * np.cos(th) - G - DRAG * vy
    aw = ANG_ACC * (u[1] - u[0]) - ANG_DRAG * w
    vx += ax * DT
    vy += ay * DT
    w += aw * DT
    return np.array([x + vx * DT, y + vy * DT, vx, vy, th + w * DT, w])


def observe(s, target):
    x, y, vx, vy, th, w = s
    return np.array([(target[0] - x) / 2, (target[1] - y) / 2, vx / 3, vy / 3,
                     np.sin(th), np.cos(th), w / 5], dtype=np.float32)


class DroneEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.rng = np.random.default_rng()

    def _random_point(self):
        return self.rng.uniform([-1.6, -1.1], [1.6, 1.1])

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        x, y = self._random_point()
        self.s = np.array([x, y, *self.rng.uniform(-1, 1, 2), self.rng.uniform(-0.5, 0.5), self.rng.uniform(-1, 1)])
        self.target = self._random_point()
        return observe(self.s, self.target), {}

    def step(self, action):
        self.s = physics_step(self.s, np.asarray(action, dtype=np.float64))
        if self.rng.random() < 0.01:               # the target sometimes jumps, like a finger tap
            self.target = self._random_point()
        x, y, vx, vy, th, w = self.s
        dist = np.hypot(self.target[0] - x, self.target[1] - y)
        reward = np.exp(-dist) + 0.5 * (1 - min(dist, 4.0) / 4.0) - 0.05 * abs(th) - 0.01 * abs(w)
        terminated = bool(abs(x) > X_LIMIT or abs(y) > Y_LIMIT or abs(th) > ANGLE_LIMIT)
        if terminated:
            reward -= 5.0
        return observe(self.s, self.target), float(reward), terminated, False, {}


# RLtools reads the episode length (200 steps = 10 s) from the registered spec.
gym.register(id="Drone2D-v0", entry_point=DroneEnv, max_episode_steps=200)
