"""Reproduce the fixed-action control for the December exploration report."""
import json
from statistics import mean
from types import SimpleNamespace

import ale_py
import gymnasium as gym
import numpy as np

from yane.benchmarks.auto_gym import _action_decoder, _episode


def main():
    gym.register_envs(ale_py)
    for name in ("ALE/Pong-v5", "ALE/Breakout-v5", "CartPole-v1"):
        opts = {"obs_type": "grayscale"} if name.startswith("ALE/") else {}
        env = gym.make(name, **opts)
        try:
            n, decode = _action_decoder(env.action_space)
            outputs = np.eye(n).tolist()
            for seed in (13, 29, 47):
                train, *test = map(int, np.random.default_rng(seed).choice(2**31, 13, replace=False))

                def evaluate(episode_seed, index):
                    genome = SimpleNamespace(reset=lambda: None, forward=lambda _: outputs[index])
                    return _episode(env, episode_seed, 1600, lambda _: None, decode, genome,
                                    exploration_rate=0.1)

                scores = [evaluate(train, action) for action in range(n)]
                index = scores.index(max(scores))
                rewards = [evaluate(s, index) for s in test]
                print(json.dumps({
                    "env": name, "seed": seed, "train_seed": train, "test_seeds": test,
                    "fixed_action": index + int(env.action_space.start), "scores": scores,
                    "holdout": rewards, "holdout_mean": mean(rewards),
                }), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
