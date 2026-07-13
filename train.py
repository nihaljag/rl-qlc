"""Training entry point — PPO (Phase 1) or RecurrentPPO+LSTM (Phase 2 prep).

Examples:
    # Phase 1 smoke training in simulation
    python train.py --timesteps 50000 --pe-cycles 100

    # With RMA-claims-weighted rewards
    python train.py --timesteps 50000 --pe-cycles 100 --claims data/example_claims.csv

    # Phase 2 prep: LSTM policy (needs sb3-contrib)
    python train.py --timesteps 200000 --pe-cycles 100 --use-lstm
"""

import argparse
import os
from datetime import datetime

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from ssd_rl.callbacks import FailureTrackingCallback
from ssd_rl.config import SSDEnvConfig
from ssd_rl.env import SSDWorstCaseEnv
from ssd_rl.failure_logger import FailureLogger


def build_env(args, reward_weights, logger=None, log_dir=None):
    cfg = SSDEnvConfig(
        pe_cycle_count=args.pe_cycles,
        max_steps_per_episode=args.episode_steps,
    )
    env = SSDWorstCaseEnv(config=cfg, reward_weights=reward_weights,
                          failure_logger=logger or FailureLogger())
    return Monitor(env, log_dir)


def main(args):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(args.logdir, run_id)
    os.makedirs(log_dir, exist_ok=True)

    reward_weights = None
    if args.claims:
        from ssd_rl.claims import derive_reward_weights, load_claims
        claims = load_claims(args.claims)
        reward_weights = derive_reward_weights(claims)
        print(f"[train] Loaded {len(claims)} claims; field-weighted rewards:")
        for k, v in sorted(reward_weights.items(), key=lambda kv: -kv[1]):
            print(f"    {k:<26} {v:8.1f}")

    failure_logger = FailureLogger(verbose=args.verbose_failures)
    train_env = DummyVecEnv([lambda: build_env(args, reward_weights, failure_logger, log_dir)])
    eval_env = DummyVecEnv([lambda: build_env(args, reward_weights)])

    common = dict(
        env=train_env, learning_rate=3e-4, n_steps=512, batch_size=64,
        n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
        verbose=1, tensorboard_log=log_dir, seed=args.seed,
    )
    if args.use_lstm:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO(
            policy="MlpLstmPolicy",
            policy_kwargs=dict(lstm_hidden_size=128, n_lstm_layers=1,
                               shared_lstm=False, enable_critic_lstm=True,
                               net_arch=dict(pi=[64, 32], vf=[64, 32])),
            **common,
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            policy_kwargs=dict(net_arch=dict(pi=[128, 64], vf=[128, 64])),
            **common,
        )

    callbacks = [
        FailureTrackingCallback(),
        CheckpointCallback(save_freq=10_000, save_path=os.path.join(log_dir, "checkpoints"),
                           name_prefix="ssd_ppo"),
        EvalCallback(eval_env, best_model_save_path=os.path.join(log_dir, "best"),
                     log_path=log_dir, eval_freq=5_000, n_eval_episodes=3, verbose=1),
    ]

    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=True)
    model.save(os.path.join(log_dir, "final_model"))
    failure_logger.summary()
    failure_logger.save_trajectories(os.path.join(log_dir, "failure_trajectories.json"))
    train_env.close()
    eval_env.close()
    print(f"Done. Artifacts in {log_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timesteps", type=int, default=50_000)
    p.add_argument("--episode-steps", type=int, default=100)
    p.add_argument("--pe-cycles", type=int, default=0,
                   help="P/E cycle checkpoint the drive starts each episode at")
    p.add_argument("--claims", type=str, default=None,
                   help="Path to RMA claims CSV for field-impact reward weighting")
    p.add_argument("--use-lstm", action="store_true", help="RecurrentPPO + LSTM policy")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", type=str, default="./runs")
    p.add_argument("--verbose-failures", action="store_true")
    main(p.parse_args())
