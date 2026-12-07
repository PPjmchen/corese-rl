"""Train the drone policy with RLtools (SAC) and export it as a C++ header.

Usage: python train.py [output_path]   (default: checkpoint.h)
"""
import sys
import numpy as np
import gymnasium as gym
from rltools import SAC
from drone_env import physics_step, observe  # importing also registers "Drone2D-v0"

STEP_LIMIT = 100_000
output_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoint.h"

sac = SAC(lambda: gym.make("Drone2D-v0"), STEP_LIMIT=STEP_LIMIT,
          evaluation_interval=10_000, num_evaluation_episodes=20)
state = sac.State(0)  # seed
finished = False
while not finished:
    finished = state.step()

# Test flight with the trained policy: start low on the left, target high on the right.
s = np.array([-1.5, -1.0, 0.0, 0.0, 0.0, 0.0])
target = np.array([1.5, 1.0])
for i in range(100):
    s = physics_step(s, state.action(observe(s, target)))
    if i % 10 == 9:
        print(f"t={(i + 1) * 0.05:.1f}s  distance to target = {np.hypot(*(target - s[:2])):.3f} m")

# Export the weights, plus one input/output pair so the microcontroller can check itself.
test_obs = np.array([0.5, -0.3, 0.2, -0.1, 0.1, 0.995, 0.3], dtype=np.float32)
test_action = state.action(test_obs)
as_c = lambda a: ", ".join(f"{float(v):.9g}f" for v in a)
with open(output_path, "w") as f:
    f.write(state.export_policy())
    f.write(f"\nnamespace policy_test{{\n"
            f"    const float observation[] = {{{as_c(test_obs)}}};\n"
            f"    const float action[] = {{{as_c(test_action)}}};\n}}\n")
print("Wrote", output_path)
