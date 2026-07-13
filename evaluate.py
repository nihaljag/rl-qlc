"""Compare a trained policy against a random baseline on failure discovery.

This measures the Phase 1 exit criterion #3: the agent must discover more
unique failure types (and more Domain B/D criticals) than random search at an
equal step budget.

    python evaluate.py --model runs/<run>/final_model --pe-cycles 100 --episodes 30
"""

import argparse
from collections import Counter

import numpy as np

from ssd_rl.config import SSDEnvConfig
from ssd_rl.env import SSDWorstCaseEnv
from ssd_rl.rewards import FAILURE_DOMAIN


def rollout_episodes(policy_fn, cfg, n_episodes, seed0=0):
    unique = set()
    counts = Counter()
    steps = 0
    for ep in range(n_episodes):
        env = SSDWorstCaseEnv(cfg)
        obs, _ = env.reset(seed=seed0 + ep)
        done = False
        while not done:
            a = policy_fn(obs)
            obs, _, term, trunc, info = env.step(a)
            steps += 1
            for f in info["failures"]:
                unique.add(f)
                counts[f] += 1
            done = term or trunc
    return unique, counts, steps


def main(args):
    cfg = SSDEnvConfig(pe_cycle_count=args.pe_cycles,
                       max_steps_per_episode=args.episode_steps)

    rng = np.random.default_rng(0)
    rand_unique, rand_counts, rand_steps = rollout_episodes(
        lambda obs: int(rng.integers(0, 32)), cfg, args.episodes)

    results = {"random": (rand_unique, rand_counts, rand_steps)}

    if args.model:
        from stable_baselines3 import PPO
        model = PPO.load(args.model)
        results["trained"] = rollout_episodes(
            lambda obs: int(model.predict(obs, deterministic=False)[0]),
            cfg, args.episodes)

    for name, (unique, counts, steps) in results.items():
        crit = sum(counts[f] for f in counts
                   if FAILURE_DOMAIN.get(f) == "B" or f == "UECC_CORRUPTION")
        print(f"\n== {name} policy — {args.episodes} episodes, {steps} steps ==")
        print(f"  unique failure types : {len(unique)}  {sorted(unique)}")
        print(f"  critical/protocol hits: {crit}")
        print(f"  discovery per 1k steps: {1000 * len(unique) / max(steps, 1):.2f}")
        for f, c in counts.most_common():
            print(f"    {f:<28} {c:>4}x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default=None, help="Path to saved PPO model")
    p.add_argument("--pe-cycles", type=int, default=100)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--episode-steps", type=int, default=100)
    main(p.parse_args())
