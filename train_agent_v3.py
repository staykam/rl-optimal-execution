"""
train_agent_v3.py — PPO training for V3 optimal execution.

Key changes vs V2:
- Discrete(11) action space, Categorical policy → no clipping artifacts
- Wall-time episode horizons (W in seconds) via the V3 env
- ent_coef = 0 for diagnosis (re-enable to 1e-3 once train/std stabilizes)
- reward_scale = 1e-2 (was 1.0 — way too large for $-scale rewards)
- n_steps = 4096 (was 2048) — longer rollouts reduce GAE variance under γ=1
- gae_lambda = 0.97 (was 0.95) — slightly higher with γ=1
- All callbacks rewritten for the new info dict keys

Usage:
    # Single run:
    python train_agent_v3.py --seed 42 --wall-seconds 300

    # W&B sweep:
    wandb agent <SWEEP_ID>
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import os
import re
import sys
import time
import gc
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import psutil

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback, CheckpointCallback,
)
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

import wandb
from wandb.integration.sb3 import WandbCallback

sys.path.insert(0, str(Path(__file__).parent))
from constants import (
    AGENT_DIR_V3, TB_DIR,
    DEFAULT_HYPERPARAMS, DEFAULT_INITIAL_INVENTORY, TARGET_TOTAL_STEPS,
    SEEDS, WANDB_PROJECT, SPLITS, ALL_FEATURE_NAMES,
    WALL_TIME_HORIZONS_SEC, N_DISCRETE_ACTIONS,
)
from optimal_execution_env_v3 import make_env
from lob_feature_extractor import LOBActorCriticPolicy, build_policy_kwargs


# ============================================================
# 1. CALLBACKS
# ============================================================
class FinancialMetricsCallback(BaseCallback):
    """Per-episode IS and action distribution to W&B/TB."""
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._ep_is = None
        self._ep_actions: List[List[int]] = []
        self.episode_count = 0

    def _on_training_start(self) -> None:
        n_envs = self.training_env.num_envs
        self._ep_is = [0.0] * n_envs
        self._ep_actions = [[] for _ in range(n_envs)]

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        actions = self.locals.get("actions", None)

        for env_idx, (info, done) in enumerate(zip(infos, dones)):
            self._ep_is[env_idx] += float(info.get("implementation_shortfall_step", 0.0))
            if actions is not None:
                a = int(np.asarray(actions[env_idx]).item())
                self._ep_actions[env_idx].append(a)
            if done:
                self.episode_count += 1
                self.logger.record(
                    "finance/episodic_implementation_shortfall",
                    self._ep_is[env_idx],
                )
                self.logger.record(
                    "finance/terminal_penalty_applied",
                    float(info.get("terminal_penalty_applied", False)),
                )
                # action histogram (normalized)
                if self._ep_actions[env_idx]:
                    a_arr = np.array(self._ep_actions[env_idx])
                    for k in range(N_DISCRETE_ACTIONS):
                        frac = float(np.mean(a_arr == k))
                        self.logger.record(f"actions/freq_a{k}", frac)
                    self.logger.record("actions/mean", float(a_arr.mean()))
                self._ep_is[env_idx] = 0.0
                self._ep_actions[env_idx] = []
        return True


class WeightAnalysisCallback(BaseCallback):
    """Periodically log per-feature L2 norms of the first linear layer to W&B."""
    def __init__(self, feature_names: List[str], log_freq: int = 10_000, verbose: int = 0):
        super().__init__(verbose)
        self.feature_names = feature_names
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self.log_freq != 0:
            return True
        try:
            fe = self.model.policy.features_extractor
            first_linear = next(
                (m for m in fe.net if isinstance(m, nn.Linear)), None
            )
            if first_linear is None:
                return True
            W = first_linear.weight.data.detach().cpu().numpy()
            importance = np.linalg.norm(W, axis=0)
            if wandb.run is not None:
                data = [[n, float(v)] for n, v in zip(self.feature_names, importance)]
                table = wandb.Table(data=data, columns=["feature", "l2_norm"])
                wandb.log({
                    "weights/feature_importance": wandb.plot.bar(
                        table, "feature", "l2_norm",
                        title="Per-Feature L2 Norm (first layer)"
                    )
                }, step=self.num_timesteps)
        except Exception as e:
            if self.verbose:
                print(f"[WeightAnalysis] {e}")
        return True


class HPCEtaCallback(BaseCallback):
    def __init__(self, total_timesteps: int, log_freq: int = 10_000, verbose: int = 0):
        super().__init__(verbose)
        self.target_total = total_timesteps
        self.log_freq = log_freq
        self.start_time: Optional[float] = None
        self.initial_steps = 0

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        self.initial_steps = self.num_timesteps
        print(f"[HPC] Training started. Target: {self.target_total:,}")
        sys.stdout.flush()

    def _on_step(self) -> bool:
        if self.num_timesteps % self.log_freq == 0:
            assert self.start_time is not None
            elapsed = time.time() - self.start_time
            steps_done = self.num_timesteps - self.initial_steps
            if steps_done > 0:
                fps = steps_done / elapsed
                remaining = max(0, self.target_total - self.num_timesteps)
                eta_s = remaining / max(fps, 1e-9)
                pct = (self.num_timesteps / self.target_total) * 100
                print(
                    f"[HPC] {self.num_timesteps:,}/{self.target_total:,} "
                    f"({pct:.1f}%) {fps:.0f} it/s "
                    f"ETA {int(eta_s//3600)}h{int((eta_s%3600)//60):02d}m"
                )
                sys.stdout.flush()
        return True


class MemorySafeguardCallback(BaseCallback):
    """Force GC and (optionally) sleep if RAM exceeds threshold."""
    def __init__(self, max_percent: float = 90.0, sleep_s: int = 60, verbose: int = 0):
        super().__init__(verbose)
        self.max_percent = max_percent
        self.sleep_s = sleep_s

    def _on_step(self) -> bool:
        if self.num_timesteps % 5000 == 0:
            mem = psutil.virtual_memory()
            if mem.percent > self.max_percent:
                print(f"[RAM] {mem.percent:.1f}% — gc.collect()")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mem2 = psutil.virtual_memory()
                if mem2.percent > self.max_percent:
                    print(f"[RAM] still {mem2.percent:.1f}% — sleeping {self.sleep_s}s")
                    sys.stdout.flush()
                    time.sleep(self.sleep_s)
        return True


class GammaAssertion(BaseCallback):
    def _on_training_start(self) -> None:
        assert self.model.gamma == 1.0, (
            f"gamma={self.model.gamma} but must be 1.0 for undiscounted IS"
        )
        print("[Check] ✓ gamma = 1.0")

    def _on_step(self) -> bool:
        # No-op; the check only fires once at training start.
        # Required because BaseCallback._on_step is abstract.
        return True


# ============================================================
# 2. ENVIRONMENT FACTORY
# ============================================================
def make_training_env(
    tickers: List[str],
    wall_time_seconds: float,
    initial_inventory: int = DEFAULT_INITIAL_INVENTORY,
    seed: int = 42,
    normalize_reward: bool = True,
) -> DummyVecEnv:
    """Vectorized env with one sub-env per training ticker.

    If ``normalize_reward=True``, wraps in ``VecNormalize`` so that PPO sees
    a running-standardized reward signal. This is a standard variance-reduction
    technique (analogous to a control variate over time) and is critical here
    because the per-step reward is dominated by martingale price-move noise.

    Note: VecNormalize stats must be saved and reloaded if you want consistent
    behaviour across resumed runs — see ``save_vecnormalize_stats`` below.
    """
    def _build(t: str, env_idx: int):
        def _init():
            env = make_env(
                ticker=t,
                wall_time_seconds=wall_time_seconds,
                is_train=True,
                train_end_date=SPLITS.train_end_date,
                initial_inventory=initial_inventory,
                rng_seed=seed * 1000 + env_idx,
            )
            return Monitor(env)
        return _init

    vec = DummyVecEnv([_build(t, i) for i, t in enumerate(tickers)])

    if normalize_reward:
        # norm_obs=False — our LOBFeatureExtractor already standardizes features
        # norm_reward=True — divide r_t by running-std estimate
        # clip_reward=10.0 — clip post-normalization to ±10σ (PPO sanity)
        # gamma=1.0 — match the model's discount factor for return calculation
        vec = VecNormalize(
            vec,
            norm_obs=False,
            norm_reward=True,
            clip_reward=10.0,
            gamma=1.0,
        )
        print(f"  Vec env ready ({len(tickers)} sub-envs, W={wall_time_seconds}s, "
              f"reward normalized)")
    else:
        print(f"  Vec env ready ({len(tickers)} sub-envs, W={wall_time_seconds}s, "
              f"raw rewards)")
    return vec


# ============================================================
# 3. MAIN TRAINING
# ============================================================
def run_training(
    hyperparams: Optional[Dict] = None,
    seed: int = 42,
    wall_time_seconds: float = 300.0,
    total_timesteps: int = TARGET_TOTAL_STEPS,
    resume_from_checkpoint: bool = True,
    extra_callbacks: Optional[List[BaseCallback]] = None,
) -> str:
    hp = {**DEFAULT_HYPERPARAMS}
    if hyperparams:
        hp.update(hyperparams)
    hp["gamma"] = 1.0  # enforce

    run_name = (
        f"PPO_V3_W{int(wall_time_seconds)}_s{seed}"
        f"_lr{hp['learning_rate']}_bs{hp['batch_size']}"
        f"_ent{hp['ent_coef']}"
    )
    save_dir = AGENT_DIR_V3 / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}\n  {run_name}\n{'='*60}")

    # Pick up CLI override for reward normalization
    import constants as _c
    normalize_reward = getattr(_c, "NORMALIZE_REWARD_AT_TRAIN_TIME", True)

    env = make_training_env(
        tickers=SPLITS.train_tickers,
        wall_time_seconds=wall_time_seconds,
        seed=seed,
        normalize_reward=normalize_reward,
    )

    policy_kwargs = build_policy_kwargs(
        features_dim=hp["features_dim"],
        dropout_actor=hp["dropout_actor"],
        dropout_critic=hp["dropout_critic"],
        weight_decay=hp["weight_decay"],
    )

    # Resume?
    checkpoint_path: Optional[Path] = None
    if resume_from_checkpoint:
        ckpts = list(save_dir.glob("ppo_ckpt_*_steps.zip"))
        if ckpts:
            latest = max(
                ckpts,
                key=lambda p: int(re.search(r"_(\d+)_steps", p.name).group(1))
            )
            checkpoint_path = latest.with_suffix("")
            print(f"  Resuming from {latest.name}")

    if checkpoint_path and checkpoint_path.with_suffix(".zip").exists():
        model = PPO.load(
            str(checkpoint_path),
            env=env,
            custom_objects={
                "learning_rate": hp["learning_rate"],
                "clip_range": hp["clip_range"],
                "gamma": 1.0,
                "batch_size": hp["batch_size"],
                "ent_coef": hp["ent_coef"],
                "seed": seed,
            },
        )
        reset_num_timesteps = False
    else:
        model = PPO(
            LOBActorCriticPolicy,
            env=env,
            learning_rate=hp["learning_rate"],
            n_steps=hp["n_steps"],
            batch_size=hp["batch_size"],
            n_epochs=hp["n_epochs"],
            gamma=hp["gamma"],
            gae_lambda=hp["gae_lambda"],
            clip_range=hp["clip_range"],
            ent_coef=hp["ent_coef"],
            vf_coef=hp["vf_coef"],
            max_grad_norm=hp["max_grad_norm"],
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(TB_DIR),
            verbose=0,
            seed=seed,
            device="auto",
        )
        reset_num_timesteps = True

    if wandb.run is not None:
        wandb.watch(model.policy, log="all", log_freq=5000)

    callbacks: List[BaseCallback] = [
        GammaAssertion(),
        FinancialMetricsCallback(),
        WeightAnalysisCallback(feature_names=ALL_FEATURE_NAMES, log_freq=10_000),
        HPCEtaCallback(total_timesteps=total_timesteps, log_freq=500),
        MemorySafeguardCallback(max_percent=90.0, sleep_s=60),
        CheckpointCallback(save_freq=50_000, save_path=str(save_dir), name_prefix="ppo_ckpt"),
    ]
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    print(f"  Training for {total_timesteps:,} steps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        reset_num_timesteps=reset_num_timesteps,
        progress_bar=False,
    )

    final_path = save_dir / f"{run_name}_Final"
    model.save(str(final_path))

    # Save VecNormalize statistics (running mean/std for reward) so they can
    # be reloaded for continued training or to verify reward scale.
    if isinstance(env, VecNormalize):
        vn_path = save_dir / f"{run_name}_vecnorm.pkl"
        env.save(str(vn_path))
        print(f"  ✓ Saved VecNormalize stats to {vn_path.name}")

    print(f"  ✓ Saved {final_path}.zip")
    env.close()
    return str(final_path)


# ============================================================
# 4. ENTRY POINTS
# ============================================================

def run_single_experiment(seed: int = 42, wall_time_seconds: float = 300.0,
                          resume: bool = True, wandb_resume_id: str = None):
    import constants as _c
    total_steps = _c.TARGET_TOTAL_STEPS

    wandb_kwargs = dict(
        project=WANDB_PROJECT,
        name=f"V3_PPO_W{int(wall_time_seconds)}_s{seed}",
        config={
            **DEFAULT_HYPERPARAMS,
            "seed": seed,
            "wall_time_seconds": wall_time_seconds,
            "initial_inventory": DEFAULT_INITIAL_INVENTORY,
            "total_timesteps": total_steps,
        },
        sync_tensorboard=True,
        monitor_gym=True,
    )
    if wandb_resume_id:
        wandb_kwargs.update(id=wandb_resume_id, resume="must")

    run = wandb.init(**wandb_kwargs)
    wandb_cb = WandbCallback(
        model_save_path=str(AGENT_DIR_V3 / f"wandb/{run.id}"),
        verbose=2,
    )
    try:
        run_training(
            hyperparams=dict(wandb.config),
            seed=seed,
            wall_time_seconds=wall_time_seconds,
            total_timesteps=total_steps,
            resume_from_checkpoint=resume,
            extra_callbacks=[wandb_cb],
        )
    finally:
        run.finish()

def run_sweep_agent():
    """Entry point called by `wandb agent <SWEEP_ID>`."""
    run = wandb.init(project=WANDB_PROJECT, sync_tensorboard=True, monitor_gym=True)
    cfg = dict(wandb.config)
    seed = cfg.pop("seed", 42)
    W = float(cfg.pop("wall_time_seconds", 300.0))
    wandb_cb = WandbCallback(
        model_save_path=str(AGENT_DIR_V3 / f"wandb/{run.id}"),
        verbose=2,
    )
    try:
        run_training(
            hyperparams=cfg,
            seed=seed,
            wall_time_seconds=W,
            extra_callbacks=[wandb_cb],
        )
    finally:
        run.finish()


def run_full_matrix():
    for seed in SEEDS:
        for W in WALL_TIME_HORIZONS_SEC:
            print(f"\n### seed={seed}, W={W}s ###")
            run_single_experiment(seed=seed, wall_time_seconds=W)
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["single", "matrix", "sweep"], default="single")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wall-seconds", type=float, default=300.0)
    p.add_argument("--total-steps", type=int, default=None,
                   help="Override TARGET_TOTAL_STEPS. Use 2_000_000 for "
                        "diagnostic runs (~2-3h with FAISS), 10_000_000 for "
                        "final runs.")
    p.add_argument("--ent-coef", type=float, default=None,
                   help="Override entropy coefficient. Useful values: 0.0 for "
                        "diagnostic, 1e-3 to 5e-3 for exploration encouragement.")
    p.add_argument("--no-normalize-reward", action="store_true",
                   help="Disable VecNormalize reward standardization (default: on). "
                        "Standardization is the dominant variance-reduction win "
                        "given martingale-dominated per-step rewards.")
    p.add_argument("--no-resume", action="store_true",
                   help="Do not load previous checkpoints; start training from scratch.")
    p.add_argument("--wandb-resume-id", type=str, default=None,
                   help="If set, resume the named W&B run instead of starting a new one. "
                    "Use the 8-char run id from the W&B URL, e.g. 'lir16vzc'.")
    args = p.parse_args()

    
    import constants as _c

    
    if args.total_steps is not None:
        _c.TARGET_TOTAL_STEPS = args.total_steps
    if args.ent_coef is not None:
        _c.DEFAULT_HYPERPARAMS["ent_coef"] = args.ent_coef


    _c.NORMALIZE_REWARD_AT_TRAIN_TIME = not args.no_normalize_reward
    if args.mode == "single":
        run_single_experiment(
            seed=args.seed,
            wall_time_seconds=args.wall_seconds,
            resume=not args.no_resume,
            wandb_resume_id=args.wandb_resume_id,
        )
    elif args.mode == "matrix":
        run_full_matrix()
    elif args.mode == "sweep":
        run_sweep_agent()
            