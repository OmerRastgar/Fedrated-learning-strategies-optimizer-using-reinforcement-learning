"""
Train a PPO agent to optimise FL strategy selection using the real FL pipeline.

Usage:
  cd <project_root>
  python -m rl_environment.train_rl
  python -m rl_environment.train_rl --timesteps 200000 --train-strategy nesterov
  python -m rl_environment.train_rl --iid false --n-envs 8 --ent-coef 0.05

Exploration controls
--------------------
--ent-coef        Starting entropy coefficient. Higher = more random exploration.
                  Default 0.05 (higher than vanilla PPO's 0.01 — needed for the
                  large action space).

--ent-coef-end    Final entropy coefficient after decay. Default 0.002.
                  Entropy decays linearly from --ent-coef to this value over
                  the first --explore-frac fraction of training, then stays fixed.

--explore-frac    Fraction of total timesteps spent in the high-entropy exploration
                  phase. Default 0.4 (first 40% of training).
                  Set to 0.0 to disable decay (fixed entropy throughout).

Why this matters
----------------
With 500k+ action combos, a fixed low entropy means the agent can latch onto the
first decent strategy it finds (e.g. fedavg+adam) and never discover that
scaffold+nesterov is much better. The decaying entropy schedule forces broad
exploration early and focused exploitation later.
"""

import argparse
import os
import numpy as np

# import registry first so argparse choices list is always in sync
from rl_environment.training import TRAINING_STRATEGIES

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback, StopTrainingOnRewardThreshold, BaseCallback
)

from rl_environment.sensor_profiles import MPU6050Profile
from rl_environment.fl_env import FederatedLearningEnv
from rl_environment.fl_runner import FLRunner

parser = argparse.ArgumentParser()
parser.add_argument("--timesteps",    type=int,   default=100_000)
parser.add_argument("--rounds",       type=int,   default=30)
parser.add_argument("--n-clients",    type=int,   default=4)
parser.add_argument("--samples",      type=int,   default=40)
parser.add_argument(
    "--train-strategy",
    type=str,
    default="adam",
    choices=list(TRAINING_STRATEGIES.keys()),
    metavar="STRATEGY",
    help=f"Local training optimiser. Choices: {list(TRAINING_STRATEGIES.keys())}",
)
parser.add_argument("--iid",          type=str,   default="true", choices=["true", "false"])
parser.add_argument("--seed",         type=int,   default=42)
parser.add_argument("--n-envs",       type=int,   default=4,
                    help="Parallel environment workers (CPU cores used)")
parser.add_argument("--ent-coef",     type=float, default=0.05,
                    help="Starting entropy coef — higher = more exploration (default 0.05)")
parser.add_argument("--ent-coef-end", type=float, default=0.002,
                    help="Final entropy coef after decay (default 0.002)")
parser.add_argument("--explore-frac", type=float, default=0.4,
                    help="Fraction of timesteps for high-entropy phase (default 0.4)")
parser.add_argument("--render",       action="store_true")
args = parser.parse_args()


# ── Entropy decay callback ────────────────────────────────────────────────────

class EntropyDecayCallback(BaseCallback):
    """
    Linearly decays ent_coef from start_val → end_val over the first
    explore_frac * total_timesteps steps, then holds at end_val.

    This ensures the agent explores broadly early (before it can get
    stuck on a local optimum) and exploits confidently late.
    """

    def __init__(self, start_val: float, end_val: float,
                 explore_frac: float, total_timesteps: int, verbose: int = 0):
        super().__init__(verbose)
        self.start_val       = start_val
        self.end_val         = end_val
        self.explore_steps   = int(explore_frac * total_timesteps)

    def _on_step(self) -> bool:
        t = self.num_timesteps
        if self.explore_steps > 0 and t < self.explore_steps:
            frac = t / self.explore_steps
            new_ent = self.start_val + frac * (self.end_val - self.start_val)
        else:
            new_ent = self.end_val
        self.model.ent_coef = float(new_ent)
        if self.verbose and t % 10_000 == 0:
            print(f"  [EntropyDecay] step={t}  ent_coef={new_ent:.4f}")
        return True

# ── env factory ───────────────────────────────────────────────────────────────

def make_env(seed: int):
    """Factory returning a callable that builds one env instance."""
    def _init():
        profile = MPU6050Profile(n_clients=args.n_clients, samples_per_class=args.samples)
        runner  = FLRunner(
            n_clients         = args.n_clients,
            samples_per_class = args.samples,
            seed              = seed,
            iid               = (args.iid == "true"),
            train_strategy    = args.train_strategy,
        )
        return FederatedLearningEnv(
            sensor_profile = profile,
            fl_runner      = runner.run,
            max_rounds     = args.rounds,
            render_mode    = "human" if args.render else None,
        )
    return _init

# ── sanity check single env first ────────────────────────────────────────────
single_env = make_env(args.seed)()
check_env(single_env, warn=True)
single_env.close()
print(f"\nEnvironment OK")
print(f"  sensor         : MPU6050  ({args.n_clients} clients, {args.samples} samples/class)")
print(f"  train_strategy : {args.train_strategy}")
print(f"  iid            : {args.iid}")
print(f"  rounds/episode : {args.rounds}")
print(f"  parallel envs  : {args.n_envs}")

# ── build vectorised env ──────────────────────────────────────────────────────
if args.n_envs > 1:
    train_env = SubprocVecEnv([make_env(args.seed + i) for i in range(args.n_envs)])
else:
    train_env = DummyVecEnv([make_env(args.seed)])

# VecNormalize tracks running mean/std of observations for balanced gradients
train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

# separate eval env (not normalised via VecNormalize so we see raw rewards)
eval_runner  = FLRunner(
    n_clients=args.n_clients, samples_per_class=args.samples,
    seed=args.seed + 1000, iid=(args.iid == "true"), train_strategy=args.train_strategy,
)
eval_profile = MPU6050Profile(n_clients=args.n_clients, samples_per_class=args.samples)
eval_env     = FederatedLearningEnv(
    sensor_profile=eval_profile, fl_runner=eval_runner.run, max_rounds=args.rounds
)

# ── callbacks ─────────────────────────────────────────────────────────────────
os.makedirs("rl_environment/models", exist_ok=True)
tag = f"{args.train_strategy}_{'iid' if args.iid == 'true' else 'noniid'}_n{args.n_envs}"

stop_cb = StopTrainingOnRewardThreshold(reward_threshold=1.5, verbose=1)
eval_cb = EvalCallback(
    eval_env,
    best_model_save_path = f"rl_environment/models/{tag}_best",
    log_path             = f"rl_environment/logs/{tag}",
    eval_freq            = max(5_000 // args.n_envs, 1),
    n_eval_episodes      = 5,
    deterministic        = True,
    callback_on_new_best = stop_cb,
    verbose              = 1,
)

# ── train ─────────────────────────────────────────────────────────────────────
model = PPO(
    "MlpPolicy",
    train_env,
    verbose         = 1,
    seed            = args.seed,
    n_steps         = 512,
    batch_size      = 64,
    n_epochs        = 10,
    clip_range      = 0.2,
    ent_coef        = args.ent_coef,   # starts high, decayed by callback
    tensorboard_log = "rl_environment/logs/",
)

# entropy decay — broad exploration early, focused exploitation late
entropy_cb = EntropyDecayCallback(
    start_val       = args.ent_coef,
    end_val         = args.ent_coef_end,
    explore_frac    = args.explore_frac,
    total_timesteps = args.timesteps,
    verbose         = 1,
)

print(f"\nExploration schedule:")
print(f"  ent_coef {args.ent_coef} → {args.ent_coef_end} "
      f"over first {args.explore_frac*100:.0f}% of training "
      f"({int(args.explore_frac * args.timesteps):,} steps)")
print(f"\nTraining PPO ({tag}) for {args.timesteps:,} timesteps...\n")
model.learn(
    total_timesteps = args.timesteps,
    callback        = [eval_cb, entropy_cb],
    progress_bar    = True,
)

# ── save final model + normalisation stats ────────────────────────────────────
save_path  = f"rl_environment/models/ppo_fl_{tag}"
stats_path = f"{save_path}_vecnorm.pkl"
model.save(save_path)
train_env.save(stats_path)
print(f"\nModel saved      → {save_path}.zip")
print(f"VecNorm stats    → {stats_path}")

# ── eval on raw env ───────────────────────────────────────────────────────────
print("\nEvaluation (10 episodes, deterministic policy):")
total_rewards, final_accs, round_counts = [], [], []

for ep in range(10):
    eval_runner.reset(seed=ep)
    obs, _ = eval_env.reset(seed=ep)
    ep_reward, done = 0.0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        ep_reward += reward
        done = terminated or truncated
    total_rewards.append(ep_reward)
    final_accs.append(info["accuracy"])
    round_counts.append(info["round"])
    print(f"  ep {ep+1:2d}: reward={ep_reward:+.3f}  acc={info['accuracy']:.3f}"
          f"  rounds={info['round']}  algo={info['config']['algo']}"
          f"  train={info['config'].get('train_strategy','?')}"
          f"  lr={info['config']['lr']}")

print(f"\n  mean reward : {np.mean(total_rewards):.3f} ± {np.std(total_rewards):.3f}")
print(f"  mean acc    : {np.mean(final_accs):.3f}")
print(f"  mean rounds : {np.mean(round_counts):.1f}")

train_env.close()
eval_env.close()
