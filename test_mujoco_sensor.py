"""Test MuJoCo sensor simulator."""
import sys
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
from rl_environment.mujoco_sensor import MuJoCoSensorSimulator, WINDOW_SIZE

print("1. Creating MuJoCo sensor simulator...", flush=True)
sim = MuJoCoSensorSimulator(window_size=WINDOW_SIZE)

print("2. Generating samples for each class...", flush=True)
for cls in range(4):
    print(f"   Generating class {cls}...", flush=True)
    features = sim.generate_window(cls, seed=42)
    print(f"   Class {cls}: {features}", flush=True)

print("3. Done!", flush=True)
