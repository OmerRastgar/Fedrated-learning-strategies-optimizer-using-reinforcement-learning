"""
MuJoCo sensor wrapper - maintains same interface as sensor.py.

This module provides the same API as the original sensor.py but uses
MuJoCo physics simulation for realistic sensor data generation.

Use this by importing from sensor_mujoco instead of sensor:
    from rl_environment.sensor_mujoco import make_dataset, make_client_datasets
"""

import numpy as np
from rl_environment.mujoco_sensor import (
    MuJoCoSensorSimulator,
    WINDOW_SIZE,
    generate_samples,
    make_dataset as _make_dataset_mujoco,
    make_client_datasets as _make_client_datasets_mujoco,
    _derive_client_noise,
)

# Re-export constants
CLASS_NAMES = ["STILL", "WALKING", "SHAKING", "TAPPING"]
N_CLASSES = len(CLASS_NAMES)
INPUT_DIM = 9


class MuJoCoSensorWrapper:
    """
    Wrapper that provides the same interface as the original sensor module.
    
    This allows the FL pipeline to use MuJoCo without changing any code.
    """
    
    def __init__(self, window_size: int = WINDOW_SIZE, noise_config: dict = None):
        self.window_size = window_size
        self.noise_config = noise_config
        self._simulator = None
    
    def _get_simulator(self) -> MuJoCoSensorSimulator:
        """Lazy initialization of MuJoCo simulator."""
        if self._simulator is None:
            self._simulator = MuJoCoSensorSimulator(
                window_size=self.window_size,
                noise_config=self.noise_config
            )
        return self._simulator
    
    def generate_samples(self, class_idx: int, n_samples: int, 
                        rng: np.random.Generator) -> np.ndarray:
        """Generate samples for a given class."""
        simulator = self._get_simulator()
        features = []
        for _ in range(n_samples):
            seed = int(rng.integers(0, 2**31))
            features.append(simulator.generate_window(class_idx, seed=seed))
        return np.array(features, dtype=np.float32)
    
    def make_dataset(self, samples_per_class: int = 40, seed: int = 0,
                    test_ratio: float = 0.2) -> tuple:
        """Build train/test split."""
        return _make_dataset_mujoco(
            samples_per_class=samples_per_class,
            seed=seed,
            test_ratio=test_ratio,
            window_size=self.window_size,
            noise_config=self.noise_config
        )
    
    def make_client_datasets(self, n_clients: int = 4, samples_per_class: int = 40,
                           seed: int = 0, iid: bool = True,
                           label_noise: float = 0.05) -> list:
        """Generate per-client datasets with unique sensor characteristics."""
        return _make_client_datasets_mujoco(
            n_clients=n_clients,
            samples_per_class=samples_per_class,
            seed=seed,
            iid=iid,
            window_size=self.window_size,
            label_noise=label_noise
        )


# Default wrapper instance (can be replaced with custom config)
_default_wrapper = None


def get_default_wrapper() -> MuJoCoSensorWrapper:
    """Get or create default wrapper instance."""
    global _default_wrapper
    if _default_wrapper is None:
        _default_wrapper = MuJoCoSensorWrapper()
    return _default_wrapper


def generate_samples(class_idx: int, n_samples: int, 
                    rng: np.random.Generator) -> np.ndarray:
    """Module-level function matching sensor.py interface."""
    return get_default_wrapper().generate_samples(class_idx, n_samples, rng)


def make_dataset(samples_per_class: int = 40, seed: int = 0,
                test_ratio: float = 0.2) -> tuple:
    """Module-level function matching sensor.py interface."""
    return get_default_wrapper().make_dataset(samples_per_class, seed, test_ratio)


def make_client_datasets(n_clients: int = 4, samples_per_class: int = 40,
                        seed: int = 0, iid: bool = True) -> list:
    """Module-level function matching sensor.py interface."""
    return get_default_wrapper().make_client_datasets(n_clients, samples_per_class, seed, iid)
