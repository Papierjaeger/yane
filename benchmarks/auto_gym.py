"""Measure YANE's unmodified auto_train on raw Gymnasium rewards, headlessly.

Run from the checkout's parent, e.g.
python -m yane.benchmarks.auto_gym CartPole-v1 ALE/Pong-v5 --train-seconds 10
"""
from __future__ import annotations

import argparse
import json
import math
import time
from importlib.metadata import PackageNotFoundError, version
from statistics import mean

import numpy as np


def _positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _positive_float(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return n


def _observation_encoder(space, pixel_sampling="center"):
    from gymnasium import spaces
    from gymnasium.spaces.utils import flatdim, flatten

    # Keep the same input dimensions for both pixel sampling methods.
    if (isinstance(space, spaces.Box) and space.dtype == np.uint8
            and (len(space.shape) == 2 or
                 (len(space.shape) == 3 and space.shape[2] in (1, 3, 4)))):
        h, w = space.shape[:2]
        nh, nw = min(h, 14), min(w, 16)
        if pixel_sampling == "area":
            row_edges = np.arange(nh + 1) * h // nh
            col_edges = np.arange(nw + 1) * w // nw
            cell_scale = 255.0 * np.diff(row_edges)[:, None] * np.diff(col_edges)[None, :]

            def encode_area(obs):
                pixels = np.asarray(obs)
                if pixels.ndim == 3:
                    pixels = pixels[..., :3].mean(axis=-1)
                row_sums = np.add.reduceat(pixels, row_edges[:-1], axis=0)
                cell_sums = np.add.reduceat(row_sums, col_edges[:-1], axis=1)
                return (cell_sums / cell_scale).ravel().tolist()

            return nh * nw, encode_area

        rows = (np.arange(nh) * h + h // 2) // nh
        cols = (np.arange(nw) * w + w // 2) // nw

        def encode(obs):
            sampled = np.asarray(obs)[rows[:, None], cols[None, :]]
            if sampled.ndim == 3:
                sampled = sampled[..., :3].mean(axis=-1)
            return (sampled.ravel() / 255.0).tolist()

        return nh * nw, encode

    if not space.is_np_flattenable:
        raise ValueError(f"unsupported observation space: {space!r}")
    return flatdim(space), lambda obs: flatten(space, obs).astype(float).tolist()


def _action_decoder(space):
    from gymnasium import spaces

    def finite(outputs):
        return np.nan_to_num(np.asarray(outputs, dtype=float), nan=0.0)

    if isinstance(space, spaces.Discrete):
        return int(space.n), lambda out: int(space.start) + int(np.argmax(finite(out)))

    if isinstance(space, spaces.Box) and np.all(np.isfinite(space.low)) and np.all(np.isfinite(space.high)):
        # YANE output nodes start with sigmoid activation; clip mutated outputs.
        def decode(out):
            fraction = np.clip(finite(out).reshape(space.shape), 0.0, 1.0)
            return (space.low + fraction * (space.high - space.low)).astype(space.dtype)

        return int(np.prod(space.shape)), decode

    raise ValueError(f"unsupported action space: {space!r}")


def _episode(env, seed, max_steps, encode, decode, genome=None):
    obs, _ = env.reset(seed=seed)
    if genome is None:
        env.action_space.seed(seed)
    else:
        genome.reset()
    total = 0.0
    for _ in range(max_steps):
        action = (env.action_space.sample() if genome is None
                  else decode(genome.forward(encode(obs))))
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        if terminated or truncated:
            break
    return total


def run_case(env_id, seed, *, train_seconds, max_steps, holdouts, warmup, pixel_sampling="center"):
    """Compare the learned policy and a random policy on the same held-out seeds."""
    import gymnasium as gym
    from yane import NeuroEvolution

    opts = {}
    if env_id.startswith("ALE/"):
        import ale_py
        gym.register_envs(ale_py)
        opts["obs_type"] = "grayscale"

    env = gym.make(env_id, **opts)
    try:
        n_inputs, encode = _observation_encoder(env.observation_space, pixel_sampling)
        n_outputs, decode = _action_decoder(env.action_space)
        rng = np.random.default_rng(seed)
        train_seed, *test_seeds = map(int, rng.choice(2**31, holdouts + 1, replace=False))
        candidate = NeuroEvolution(seed=seed)
        # auto_train estimates an iteration budget; enforce a wall budget during
        # training, too. Profiling and held-out evaluation are measured separately
        # from this limit, and the current evaluation is allowed to finish.
        candidate.set_budget(total_time=train_seconds)
        tick = time.perf_counter()
        fitness_calls = 0

        def evaluate(genome):
            nonlocal fitness_calls
            fitness_calls += 1
            return _episode(env, train_seed, max_steps, encode, decode, genome)

        result = candidate.auto_train(
            evaluate, n_inputs=n_inputs, n_outputs=n_outputs,
            max_time_seconds=train_seconds, problem_name=env_id.replace("/", "_"),
            n_warmup=warmup,
        )
        auto_seconds = time.perf_counter() - tick
        if result.best_genome is None:
            raise RuntimeError("auto_train returned no evaluated genome")
        learned = [_episode(env, s, max_steps, encode, decode, result.best_genome) for s in test_seeds]
        random = [_episode(env, s, max_steps, encode, decode) for s in test_seeds]
        return {
            "env": env_id, "seed": seed, "inputs": n_inputs, "outputs": n_outputs,
            "train_episode_seed": train_seed, "holdout_seeds": test_seeds,
            "train_fitness": result.final_fitness,
            "heldout_rewards": learned, "random_rewards": random,
            "heldout_mean": mean(learned), "random_mean": mean(random),
            "stop_reason": candidate.stop_reason, "auto_seconds": auto_seconds,
            "fitness_calls": fitness_calls,
        }
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("env", nargs="+", help="Gymnasium environment IDs")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--train-seconds", type=_positive_float, default=10.0)
    parser.add_argument("--max-steps", type=_positive_int, default=500)
    parser.add_argument("--holdouts", type=_positive_int, default=5)
    parser.add_argument("--warmup", type=_positive_int, default=20)
    parser.add_argument("--pixel-sampling", choices=("center", "area"), default="center")
    args = parser.parse_args(argv)
    if any(seed < 0 for seed in args.seeds):
        parser.error("seeds must be nonnegative")
    if args.warmup < 5:
        parser.error("warmup must be at least 5")
    versions = {}
    for package in ("gymnasium", "ale-py", "numpy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    budget = dict(train_seconds=args.train_seconds, max_steps=args.max_steps,
                  holdouts=args.holdouts, warmup=args.warmup, pixel_sampling=args.pixel_sampling)
    failures = 0
    for env in args.env:
        for seed in args.seeds:
            try:
                row = run_case(env, seed, **budget)
            except Exception as exc:
                failures += 1
                row = {"env": env, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps({**row, "budget": budget, "versions": versions}), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
