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


def _episode(env, seed, max_steps, encode, decode, genome=None, *, trace=None,
             exploration_rate=0.0, sample_ties=False, steps_out=None):
    obs, _ = env.reset(seed=seed)
    if genome is None:
        env.action_space.seed(seed)
    else:
        genome.reset()
    exploration = (np.random.default_rng(seed ^ 0xD150) if genome is not None
                   and exploration_rate > 0 else None)
    if exploration is not None:
        env.action_space.seed(seed)
    tie_rng = np.random.default_rng(seed ^ 0xD151) if genome is not None and sample_ties else None
    total = 0.0
    previous = None
    if trace is not None:
        trace.update(action_counts={}, action_switches=0, positive_steps=0,
                     negative_steps=0, first_positive_step=None, top_score_ties=0)
    for step in range(1, max_steps + 1):
        if genome is None:
            action = env.action_space.sample()
        else:
            outputs = genome.forward(encode(obs))
            action = decode(outputs)
            if tie_rng is not None:
                maximum = max(outputs)
                tied = [i for i, value in enumerate(outputs) if value == maximum]
                if len(tied) > 1:
                    if trace is not None:
                        trace["top_score_ties"] += 1
                    action = int(env.action_space.start) + tied[int(tie_rng.integers(len(tied)))]
            elif trace is not None:
                maximum = max(outputs)
                trace["top_score_ties"] += sum(value == maximum for value in outputs) > 1
            if exploration is not None and exploration.random() < exploration_rate:
                action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        if trace is not None:
            counts = trace["action_counts"]
            key = str(int(action))
            counts[key] = counts.get(key, 0) + 1
            trace["action_switches"] += previous is not None and key != previous
            previous = key
            if reward > 0:
                trace["positive_steps"] += 1
                if trace["first_positive_step"] is None:
                    trace["first_positive_step"] = step
            if reward < 0:
                trace["negative_steps"] += 1
        if terminated or truncated:
            break
    if trace is not None:
        trace.update(steps=step, reward=total)
    if steps_out is not None:
        steps_out[0] += step
    return total


def run_case(env_id, seed, *, train_seconds, max_steps, holdouts, warmup, pixel_sampling="center",
             trace_actions=False, exploration_rate=0.0, sample_ties=False,
             train_evaluations=None, observation_ablation=False, profile_observations=False):
    """Compare the learned policy and a random policy on the same held-out seeds."""
    import gymnasium as gym
    from yane import NeuroEvolution

    from contextlib import nullcontext
    from yane.benchmarks.scalar_cap import exact_cap
    from yane.benchmarks.observation_ablation import compare_observations

    if train_evaluations is not None and (type(train_evaluations) is not int or train_evaluations < 1):
        raise ValueError("train_evaluations must be a positive integer")
    if (train_seconds is None) == (train_evaluations is None):
        raise ValueError("choose exactly one of train_seconds and train_evaluations")

    opts = {}
    if env_id.startswith("ALE/"):
        import ale_py
        gym.register_envs(ale_py)
        opts["obs_type"] = "grayscale"

    env = gym.make(env_id, **opts)
    try:
        discrete = isinstance(env.action_space, gym.spaces.Discrete)
        if (trace_actions or exploration_rate or sample_ties) and not discrete:
            raise ValueError("action tracing and exploration experiment require discrete actions")
        n_inputs, encode = _observation_encoder(env.observation_space, pixel_sampling)
        n_outputs, decode = _action_decoder(env.action_space)
        rng = np.random.default_rng(seed)
        train_seed, *test_seeds = map(int, rng.choice(2**31, holdouts + 1, replace=False))
        candidate = NeuroEvolution(seed=seed)
        # auto_train estimates an iteration budget; enforce a wall budget during
        # training, too. Profiling and held-out evaluation are measured separately
        # from this limit, and the current evaluation is allowed to finish.
        if train_evaluations is None:
            candidate.set_budget(total_time=train_seconds)
        else:
            candidate.set_max_evaluations(train_evaluations)
        tick = time.perf_counter()
        fitness_calls = 0
        phase_calls = {"profiling": 0, "training": 0}
        traces = {phase: [] for phase in ("profiling", "training", "heldout", "random")}
        phase = "training"
        episode_steps = {name: [0] for name in traces} if observation_ablation else None

        if trace_actions or train_evaluations is not None or observation_ablation or profile_observations:
            original_profile = candidate.profile_problem

            def profile_with_trace(evaluator, n_warmup):
                nonlocal phase
                phase = "profiling"
                try:
                    return original_profile(evaluator, n_warmup=n_warmup, capture_observations=profile_observations)
                finally:
                    phase = "training"

            candidate.profile_problem = profile_with_trace

        def episode(label, episode_seed, genome=None):
            trace = {} if trace_actions else None
            reward = _episode(env, episode_seed, max_steps, encode, decode, genome,
                              trace=trace, exploration_rate=exploration_rate, sample_ties=sample_ties,
                              steps_out=episode_steps[label] if episode_steps is not None else None)
            if trace is not None:
                traces[label].append(trace)
            return reward

        def evaluate(genome):
            nonlocal fitness_calls
            fitness_calls += 1
            phase_calls[phase] += 1
            return episode(phase, train_seed, genome)

        with exact_cap(candidate) if train_evaluations is not None else nullcontext():
            result = candidate.auto_train(
                evaluate, n_inputs=n_inputs, n_outputs=n_outputs,
                max_time_seconds=train_seconds, problem_name=env_id.replace("/", "_"),
                n_warmup=warmup,
            )
        if train_evaluations is not None:
            if phase_calls["training"] != candidate._n_evaluations_done:
                raise RuntimeError("training evaluator-call count mismatch")
            if phase_calls["training"] > train_evaluations:
                raise RuntimeError("training evaluator-call budget exceeded")
        auto_seconds = time.perf_counter() - tick
        if result.best_genome is None:
            raise RuntimeError("auto_train returned no evaluated genome")
        learned = [episode("heldout", s, result.best_genome) for s in test_seeds]
        random = [episode("random", s) for s in test_seeds]
        diagnostics = {}
        if profile_observations:
            diagnostics["profile_observations"] = result.problem_profile.observation_summary
        if observation_ablation:
            rows = [compare_observations(env, s, max_steps, encode, decode, result.best_genome)
                    for s in test_seeds]
            diagnostics.update({
                "episode_steps": {phase: steps[0] for phase, steps in episode_steps.items()},
                "observation_ablation": {
                    "greedy_live_mean": mean(r["live_reward"] for r in rows),
                    "greedy_frozen_mean": mean(r["frozen_reward"] for r in rows),
                    "mean_live_minus_frozen": mean(r["live_reward"] - r["frozen_reward"] for r in rows),
                    "same_trajectory_disagreements": sum(r["action_disagreements"] for r in rows),
                    "same_trajectory_steps": sum(r["live_steps"] for r in rows),
                    "ale_repeat_action_probability": (float(env.unwrapped.ale.getFloat("repeat_action_probability"))
                                                      if env_id.startswith("ALE/") else None),
                    "episodes": rows,
                },
            })
        return {
            "env": env_id, "seed": seed, "inputs": n_inputs, "outputs": n_outputs,
            "train_episode_seed": train_seed, "holdout_seeds": test_seeds,
            "train_fitness": result.final_fitness,
            "heldout_rewards": learned, "random_rewards": random,
            "heldout_mean": mean(learned), "random_mean": mean(random),
            "stop_reason": candidate.stop_reason, "auto_seconds": auto_seconds,
            "fitness_calls": fitness_calls,
            **({"profiling_calls": phase_calls["profiling"],
                "training_calls": phase_calls["training"]} if train_evaluations is not None else {}),
            **({"action_traces": traces} if trace_actions else {}),
            **diagnostics,
        }
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("env", nargs="+", help="Gymnasium environment IDs")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    budget_group = parser.add_mutually_exclusive_group()
    budget_group.add_argument("--train-seconds", type=_positive_float)
    budget_group.add_argument("--train-evaluations", type=_positive_int,
                              help="experimental scalar evaluator-call cap; profiling excluded")
    parser.add_argument("--max-steps", type=_positive_int, default=500)
    parser.add_argument("--holdouts", type=_positive_int, default=5)
    parser.add_argument("--warmup", type=_positive_int, default=20)
    parser.add_argument("--pixel-sampling", choices=("center", "area"), default="center")
    parser.add_argument("--trace-actions", action="store_true")
    parser.add_argument("--exploration-rate", type=float, default=0.0)
    parser.add_argument("--sample-ties", action="store_true")
    parser.add_argument("--observation-ablation", action="store_true",
                        help="additional paired greedy holdouts with live vs frozen initial observations")
    parser.add_argument("--profile-observations", action="store_true",
                        help="bounded input-sample statistics from existing profiling calls")
    args = parser.parse_args(argv)
    if not 0 <= args.exploration_rate <= 1:
        parser.error("exploration-rate must be between 0 and 1")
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
    train_seconds = args.train_seconds if args.train_evaluations is None else None
    if train_seconds is None and args.train_evaluations is None:
        train_seconds = 10.0
    budget = dict(train_seconds=train_seconds, train_evaluations=args.train_evaluations, max_steps=args.max_steps,
                  holdouts=args.holdouts, warmup=args.warmup, pixel_sampling=args.pixel_sampling)
    budget.update(trace_actions=args.trace_actions, exploration_rate=args.exploration_rate,
                  sample_ties=args.sample_ties)
    if args.observation_ablation:
        budget["observation_ablation"] = True
    if args.profile_observations:
        budget["profile_observations"] = True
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
