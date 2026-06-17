"""
MuJoCo-based sensor simulator for MPU6050 IMU.

Uses real physics simulation with configurable sensor noise.
Replaces synthetic signal generator with physically realistic data.

Classes: STILL=0, WALKING=1, SHAKING=2, TAPPING=3
Features (9): accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z,
              accel_magnitude, jerk_magnitude, zero_crossing_rate
"""

import numpy as np
import mujoco
import os
from pathlib import Path

CLASS_NAMES = ["STILL", "WALKING", "SHAKING", "TAPPING"]
N_CLASSES = len(CLASS_NAMES)
INPUT_DIM = 9

# Default configuration
WINDOW_SIZE = 100  # timesteps per sample window (increased for better motion)
FS = 100.0  # sampling frequency (Hz)
DT = 1.0 / FS  # timestep duration


class MuJoCoSensorSimulator:
    """
    MuJoCo-based IMU sensor simulator with configurable noise.
    
    Generates physically realistic sensor data for activity recognition.
    """
    
    def __init__(self, window_size: int = WINDOW_SIZE, noise_config: dict = None):
        """
        Initialize MuJoCo simulator.
        
        Args:
            window_size: Number of timesteps per feature window
            noise_config: Sensor noise parameters (None = minimal noise)
        """
        self.window_size = window_size
        self.noise_config = noise_config or self._default_noise_config()
        
        # Load MuJoCo model
        model_path = Path(__file__).parent / "mujoco_models" / "imu_sensor.xml"
        if not model_path.exists():
            raise FileNotFoundError(f"MuJoCo model not found: {model_path}")
        
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        
        # Get sensor indices
        self.accel_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "accel")
        self.quat_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "quat")
        
        # Get actuator indices
        self.shoulder_x_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "shoulder_x_act")
        self.shoulder_y_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "shoulder_y_act")
        self.elbow_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "elbow_act")
        
        # Get joint indices for direct control
        self.root_x_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root_x")
        self.root_y_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root_y")
        self.root_z_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root_z")
        self.root_rx_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root_rx")
        self.root_ry_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root_ry")
        self.root_rz_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root_rz")
        
        # Cache joint addresses
        self._cache_joint_addresses()
        
        # Previous quaternion for gyro calculation
        self._prev_quat = None
    
    def _cache_joint_addresses(self):
        """Cache joint qpos addresses for fast access."""
        self.joint_addrs = {}
        for i in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name:
                self.joint_addrs[name] = self.model.jnt_qposadr[i]
    
    def _default_noise_config(self) -> dict:
        """Minimal noise configuration (nearly clean physics)."""
        return {
            "accel_bias": np.zeros(3),
            "gyro_bias": np.zeros(3),
            "accel_scale": np.ones(3),
            "gyro_scale": np.ones(3),
            "cross_coupling": 0.0,
            "noise_std": 0.001,  # minimal white noise
            "drift_amplitude": 0.0,
        }
    
    def _reset_simulation(self, seed: int = 0):
        """Reset MuJoCo simulation to initial state."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.time = 0.0
        
        # Set initial position (standing upright)
        self.data.qpos[self.joint_addrs["root_z"]] = 0.5
        
        # Seed the random number generator for reproducibility
        self._rng = np.random.default_rng(seed)
        
        # Reset previous quaternion for gyro calculation
        self._prev_quat = None
    
    def _apply_activity(self, class_idx: int, t: float):
        """
        Apply activity-specific control signals.
        
        Args:
            class_idx: Activity class (0=STILL, 1=WALKING, 2=SHAKING, 3=TAPPING)
            t: Current time in seconds
        """
        if class_idx == 0:  # STILL
            # No actuation, just standing
            self.data.ctrl[:] = 0.0
            
        elif class_idx == 1:  # WALKING
            # Sinusoidal arm swing (simulating walking motion)
            freq = 2.0  # Hz
            self.data.ctrl[self.shoulder_x_id] = 0.5 * np.sin(2 * np.pi * freq * t)
            self.data.ctrl[self.shoulder_y_id] = 0.2 * np.sin(2 * np.pi * freq * t + np.pi/4)
            self.data.ctrl[self.elbow_id] = 0.3 * np.sin(2 * np.pi * freq * t)
            
            # Vertical bounce
            self.data.qpos[self.joint_addrs["root_z"]] = 0.5 + 0.05 * np.sin(2 * np.pi * freq * 2 * t)
            
            # Small random perturbations for realism
            self.data.qfrc_applied[self.root_x_id] = self._rng.normal(0, 0.05)
            self.data.qfrc_applied[self.root_y_id] = self._rng.normal(0, 0.05)
            
        elif class_idx == 2:  # SHAKING
            # Random perturbations (simulating shaking)
            shake_freq = 8.0  # Hz (fast shaking)
            shake_amp = 0.4
            
            # Random phase shifts for each axis
            self.data.ctrl[self.shoulder_x_id] = shake_amp * np.sin(2 * np.pi * shake_freq * t + 
                                                                     self._rng.uniform(0, 2*np.pi))
            self.data.ctrl[self.shoulder_y_id] = shake_amp * np.sin(2 * np.pi * shake_freq * t + 
                                                                     self._rng.uniform(0, 2*np.pi))
            self.data.ctrl[self.elbow_id] = shake_amp * 0.5 * np.sin(2 * np.pi * shake_freq * t)
            
            # Add random forces to torso
            self.data.qfrc_applied[self.root_x_id] = self._rng.normal(0, 0.5)
            self.data.qfrc_applied[self.root_y_id] = self._rng.normal(0, 0.5)
            self.data.qfrc_applied[self.root_rz_id] = self._rng.normal(0, 0.1)
            
        elif class_idx == 3:  # TAPPING
            # Mostly still with occasional sharp impulses
            self.data.ctrl[:] = 0.0
            
            # Tap impulses (sharp force for short duration)
            tap_times = [0.1, 0.3, 0.5]  # tap at these times (seconds)
            for tap_t in tap_times:
                if abs(t - tap_t) < 0.02:  # 20ms tap duration
                    self.data.qfrc_applied[self.root_x_id] = self._rng.normal(0, 2.0)
                    self.data.qfrc_applied[self.root_y_id] = self._rng.normal(0, 2.0)
                    self.data.qfrc_applied[self.root_z_id] = self._rng.normal(0, 1.0)
    
    def _read_sensors(self) -> tuple:
        """
        Read accelerometer and gyroscope data from MuJoCo.
        
        MuJoCo's accelerometer measures proper acceleration (excluding gravity).
        We need to add gravity in the body frame to get the total acceleration
        that a real IMU would measure.
        
        Gyroscope is calculated from quaternion changes (angular velocity).
        
        Returns:
            (accel, gyro) as numpy arrays
        """
        # Get accelerometer (proper acceleration, excluding gravity)
        accel_start = self.model.sensor_adr[self.accel_sensor_id]
        accel_proper = self.data.sensordata[accel_start:accel_start + 3].copy()
        
        # Get quaternion for orientation
        quat_start = self.model.sensor_adr[self.quat_sensor_id]
        quat = self.data.sensordata[quat_start:quat_start + 4].copy()
        
        # Calculate gravity in body frame
        rot_mat = np.zeros(9)
        mujoco.mju_quat2Mat(rot_mat, quat)
        rot_mat = rot_mat.reshape(3, 3)
        gravity_world = np.array([0, 0, -9.81])
        gravity_body = rot_mat.T @ gravity_world
        
        # Total acceleration = proper acceleration + gravity (in body frame)
        accel_total = accel_proper - gravity_body  # Subtract because MuJoCo uses -g convention
        
        # Calculate angular velocity from quaternion change
        gyro = np.zeros(3)
        if self._prev_quat is not None:
            # Quaternion difference
            dq = np.zeros(4)
            mujoco.mju_mulQuat(dq, quat, self._prev_quat)
            
            # Convert to axis-angle (approximate angular velocity)
            angle = 2 * np.arccos(np.clip(dq[0], -1, 1))
            if angle > 1e-6:
                axis = dq[1:4] / np.sin(angle / 2)
                gyro = axis * angle / DT
        
        self._prev_quat = quat.copy()
        
        return accel_total, gyro
    
    def _apply_noise(self, accel: np.ndarray, gyro: np.ndarray) -> tuple:
        """
        Apply sensor noise model to raw sensor data.
        
        Args:
            accel: Raw accelerometer reading (3,)
            gyro: Raw gyroscope reading (3,)
            
        Returns:
            (accel_noisy, gyro_noisy)
        """
        cfg = self.noise_config
        
        # Apply scale error and bias
        accel = accel * cfg["accel_scale"] + cfg["accel_bias"]
        gyro = gyro * cfg["gyro_scale"] + cfg["gyro_bias"]
        
        # Cross-axis coupling (gyro affected by accel)
        gyro += cfg["cross_coupling"] * accel
        
        # Add white noise
        accel += self._rng.normal(0, cfg["noise_std"], 3)
        gyro += self._rng.normal(0, cfg["noise_std"], 3)
        
        # Add slow drift (temperature effect)
        if cfg["drift_amplitude"] > 0:
            t = self.data.time
            drift = cfg["drift_amplitude"] * np.sin(2 * np.pi * 0.01 * t)
            accel += drift
            gyro += drift * 0.5
        
        return accel, gyro
    
    def _compute_window_features(self, accel_window: np.ndarray, gyro_window: np.ndarray) -> np.ndarray:
        """
        Extract 9 features from a window of sensor readings.
        
        Args:
            accel_window: (window_size, 3) accelerometer readings
            gyro_window: (window_size, 3) gyroscope readings
            
        Returns:
            (9,) feature vector
        """
        # Accelerometer features (mean per axis)
        accel_x = accel_window[:, 0].mean()
        accel_y = accel_window[:, 1].mean()
        accel_z = accel_window[:, 2].mean()
        
        # Gyroscope features (std per axis - motion intensity)
        gyro_x = gyro_window[:, 0].std()
        gyro_y = gyro_window[:, 1].std()
        gyro_z = gyro_window[:, 2].std()
        
        # Accelerometer magnitude (RMS)
        accel_mag = np.sqrt(np.mean(np.sum(accel_window**2, axis=1)))
        
        # Jerk magnitude (95th percentile of derivative)
        jerk = np.diff(accel_window, axis=0)
        jerk_mag = np.percentile(np.linalg.norm(jerk, axis=1), 95)
        
        # Zero crossing rate (periodicity indicator)
        zcr = np.mean(np.diff(np.sign(accel_window[:, 0])) != 0)
        
        return np.array([accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z,
                         accel_mag, jerk_mag, zcr], dtype=np.float32)
    
    def generate_window(self, class_idx: int, seed: int = 0) -> np.ndarray:
        """
        Generate one window of sensor data for a given activity class.
        
        Args:
            class_idx: Activity class (0-3)
            seed: Random seed for reproducibility
            
        Returns:
            (9,) feature vector
        """
        self._reset_simulation(seed)
        
        accel_window = np.zeros((self.window_size, 3))
        gyro_window = np.zeros((self.window_size, 3))
        
        # Simulate for window_size timesteps
        for i in range(self.window_size):
            t = i * DT
            
            # Apply activity-specific control
            self._apply_activity(class_idx, t)
            
            # Step physics simulation
            mujoco.mj_step(self.model, self.data)
            
            # Read sensors
            accel, gyro = self._read_sensors()
            
            # Apply noise
            accel, gyro = self._apply_noise(accel, gyro)
            
            accel_window[i] = accel
            gyro_window[i] = gyro
        
        # Extract features from window
        return self._compute_window_features(accel_window, gyro_window)


def generate_samples(class_idx: int, n_samples: int, rng: np.random.Generator,
                     noise_config: dict = None, window_size: int = WINDOW_SIZE) -> np.ndarray:
    """
    Generate n_samples feature vectors for a given activity class.
    
    Args:
        class_idx: Activity class (0-3)
        n_samples: Number of samples to generate
        rng: Random number generator (for seed derivation)
        noise_config: Sensor noise parameters (None = minimal noise)
        window_size: Timesteps per window
        
    Returns:
        (n_samples, 9) feature array
    """
    simulator = MuJoCoSensorSimulator(window_size=window_size, noise_config=noise_config)
    
    features = []
    for i in range(n_samples):
        # Derive seed from rng for reproducibility
        seed = int(rng.integers(0, 2**31))
        features.append(simulator.generate_window(class_idx, seed=seed))
    
    return np.array(features, dtype=np.float32)


def make_dataset(samples_per_class: int = 40, seed: int = 0,
                 test_ratio: float = 0.2, window_size: int = WINDOW_SIZE,
                 noise_config: dict = None) -> tuple:
    """
    Build a fixed train/test split with MuJoCo sensor data.
    
    Args:
        samples_per_class: Number of samples per class
        seed: Random seed for reproducibility
        test_ratio: Fraction of data for testing
        window_size: Timesteps per window
        noise_config: Sensor noise parameters
        
    Returns:
        X_train, y_train, X_test, y_test
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    
    for cls in range(N_CLASSES):
        samples = generate_samples(cls, samples_per_class, rng, 
                                   noise_config=noise_config, window_size=window_size)
        X.append(samples)
        y.extend([cls] * samples_per_class)
    
    X = np.vstack(X).astype(np.float32)
    y = np.array(y, dtype=np.int32)
    
    # Shuffle
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]
    
    # Split
    split = int(len(y) * (1 - test_ratio))
    return X[:split], y[:split], X[split:], y[split:]


def make_client_datasets(n_clients: int = 4, samples_per_class: int = 40,
                         seed: int = 0, iid: bool = True,
                         window_size: int = WINDOW_SIZE,
                         label_noise: float = 0.05) -> list:
    """
    Generate per-client datasets with unique sensor characteristics.
    
    Each client has unique sensor artifacts (bias, drift, etc.)
    
    Args:
        n_clients: Number of clients
        samples_per_class: Samples per class per client
        seed: Random seed for reproducibility
        iid: If True, distribute data uniformly; if False, use Dirichlet split
        window_size: Timesteps per window
        label_noise: Fraction of labels to flip (simulates annotation errors)
        
    Returns:
        List of (X_client, y_client) tuples
    """
    rng = np.random.default_rng(seed)
    X_all, y_all = [], []
    
    # Generate data with per-client noise characteristics
    for cls in range(N_CLASSES):
        for client_idx in range(n_clients):
            # Derive unique noise config for each client
            client_seed = seed + client_idx * 1000 + cls
            noise_config = _derive_client_noise(client_seed, client_idx)
            
            # Generate samples for this client
            client_rng = np.random.default_rng(client_seed)
            samples = generate_samples(cls, samples_per_class, client_rng,
                                       noise_config=noise_config, window_size=window_size)
            X_all.append(samples)
            y_all.extend([cls] * samples_per_class)
    
    X_all = np.vstack(X_all).astype(np.float32)
    y_all = np.array(y_all, dtype=np.int32)
    
    # Apply label noise
    if label_noise > 0:
        flip_mask = rng.random(len(y_all)) < label_noise
        y_all[flip_mask] = rng.choice(N_CLASSES, size=flip_mask.sum())
    
    # Distribute to clients
    if iid:
        # Uniform random split
        idx = rng.permutation(len(y_all))
        X_all, y_all = X_all[idx], y_all[idx]
        chunks = np.array_split(np.arange(len(y_all)), n_clients)
        return [(X_all[c], y_all[c]) for c in chunks]
    else:
        # Non-IID: Dirichlet partition
        alpha = 0.5
        client_data = [[] for _ in range(n_clients)]
        for cls in range(N_CLASSES):
            cls_idx = np.where(y_all == cls)[0]
            rng.shuffle(cls_idx)
            proportions = rng.dirichlet(np.ones(n_clients) * alpha)
            proportions = (proportions * len(cls_idx)).astype(int)
            proportions[-1] = len(cls_idx) - proportions[:-1].sum()
            start = 0
            for c, count in enumerate(proportions):
                client_data[c].extend(cls_idx[start:start + count].tolist())
                start += count
        
        result = []
        for indices in client_data:
            if not indices:
                result.append((np.zeros((0, INPUT_DIM), np.float32), np.zeros(0, np.int32)))
            else:
                result.append((X_all[indices], y_all[indices]))
        return result


def _derive_client_noise(seed: int, client_idx: int) -> dict:
    """
    Derive unique sensor noise configuration for a client.
    
    Simulates different sensor installations with varying characteristics.
    Higher noise levels for more realistic challenge.
    """
    rng = np.random.default_rng(seed)
    
    return {
        "accel_bias": rng.normal(0, 0.08, 3),  # ±0.08g bias (increased)
        "gyro_bias": rng.normal(0, 0.03, 3),  # ±0.03 rad/s bias (increased)
        "accel_scale": 1.0 + rng.normal(0, 0.05, 3),  # ±5% scale error (increased)
        "gyro_scale": 1.0 + rng.normal(0, 0.08, 3),  # ±8% scale error (increased)
        "cross_coupling": rng.uniform(0.02, 0.10),  # 2-10% cross-axis coupling (increased)
        "noise_std": rng.uniform(0.01, 0.05),  # 0.01-0.05g noise (increased)
        "drift_amplitude": rng.uniform(0, 0.03),  # 0-0.03g drift (increased)
    }
