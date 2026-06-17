"""
Sensor profile interface and concrete implementations.

SensorProfile is dependency-injected into FederatedLearningEnv.
Swap profiles to change the FL scenario without touching the environment.
"""

from abc import ABC, abstractmethod
import numpy as np


class SensorProfile(ABC):
    """Abstract contract for all sensor data generators."""

    @property
    @abstractmethod
    def sensor_type_id(self) -> int:
        """Integer ID in [0, N_SENSOR_TYPES − 1]."""

    @property
    @abstractmethod
    def input_dim(self) -> int:
        """Raw feature dimension of one data sample."""

    @property
    @abstractmethod
    def target_accuracy(self) -> float:
        """Minimum acceptable global model accuracy for this sensor."""

    @property
    @abstractmethod
    def n_clients(self) -> int:
        """Total number of simulated FL clients for this profile."""

    @abstractmethod
    def reset_generator(self, seed: int | None = None) -> None:
        """Reset the internal RNG. Must be called in env.reset()."""

    @abstractmethod
    def get_client_data_stats(self) -> dict:
        """
        Return per-client data statistics for heterogeneity modelling.
        Expected keys: {'n_samples': list[int], 'class_dist': list[np.ndarray]}
        """


# ── MPU6050 IMU sensor (MuJoCo-based) ───────────────────────────────────────

class MPU6050Profile(SensorProfile):
    """
    MuJoCo-based signal generator for the MPU6050 6-axis IMU.
    
    Uses real physics simulation with configurable sensor noise.
    """

    CLASSES = ["STILL", "WALKING", "SHAKING", "TAPPING"]

    def __init__(self, n_clients: int = 4, samples_per_class: int = 40,
                 window_size: int = 50, label_noise: float = 0.05):
        self._n_clients = n_clients
        self._samples_per_class = samples_per_class
        self._window_size = window_size
        self._label_noise = label_noise
        self._rng = np.random.default_rng(0)
        
        # Lazy-load MuJoCo simulator
        self._simulator = None
    
    def _get_simulator(self):
        """Lazy initialization of MuJoCo simulator."""
        if self._simulator is None:
            from rl_environment.mujoco_sensor import MuJoCoSensorSimulator
            self._simulator = MuJoCoSensorSimulator(
                window_size=self._window_size,
                noise_config=None  # Uses default minimal noise
            )
        return self._simulator

    @property
    def sensor_type_id(self) -> int:
        return 0

    @property
    def input_dim(self) -> int:
        return 9

    @property
    def target_accuracy(self) -> float:
        return 0.90

    @property
    def n_clients(self) -> int:
        return self._n_clients

    def reset_generator(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def get_client_data_stats(self) -> dict:
        n_samples = [self._samples_per_class + int(self._rng.integers(-10, 10))
                     for _ in range(self._n_clients)]
        class_dist = [self._rng.dirichlet(np.ones(len(self.CLASSES)) * 2.0)
                      for _ in range(self._n_clients)]
        return {"n_samples": n_samples, "class_dist": class_dist}


# ── Gas sensor (MQ-series / BME680) ──────────────────────────────────────────

class GasSensorProfile(SensorProfile):
    """
    Seeded signal generator for gas/environmental sensors.
    Classes: NORMAL, CO_LEAK, GAS_LEAK, SMOKE
    Input:   6 features — co_ppm, ch4_ppm, voc_ppb, temp_c, humidity_pct, rate_of_change
    """

    CLASSES = ["NORMAL", "CO_LEAK", "GAS_LEAK", "SMOKE"]

    def __init__(self, n_clients: int = 4, samples_per_class: int = 40):
        self._n_clients = n_clients
        self._samples_per_class = samples_per_class
        self._rng = np.random.default_rng(0)

    @property
    def sensor_type_id(self) -> int:
        return 1

    @property
    def input_dim(self) -> int:
        return 6

    @property
    def target_accuracy(self) -> float:
        return 0.92

    @property
    def n_clients(self) -> int:
        return self._n_clients

    def reset_generator(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def get_client_data_stats(self) -> dict:
        n_samples = [self._samples_per_class + int(self._rng.integers(-5, 5))
                     for _ in range(self._n_clients)]
        class_dist = [self._rng.dirichlet(np.ones(len(self.CLASSES)) * 2.0)
                      for _ in range(self._n_clients)]
        return {"n_samples": n_samples, "class_dist": class_dist}
