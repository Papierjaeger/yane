"""Measure refinement call budgets using raw Gymnasium rewards.

Run from the checkout parent. Compare two revisions separately using the same
seed, scalar budget, quota and Gymnasium versions, e.g.:

    python -m yane.benchmarks.refinement_quota CartPole-v1 --seed 181 --budget 60 --quota 20

Omit --quota for unbounded-per-generation parity tests. Training uses two
fixed reset seeds; profiling is charged separately; four disjoint holdouts
never enter training selection. Output is one JSON record. This diagnostic
is not an automatic strategy or a task-specific reward function.
"""
from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from statistics import mean

import numpy as np

from yane import NeuroEvolution
from yane.benchmarks.auto_gym import _action_decoder, _episode, _observation_encoder
from yane.benchmarks.observation_ablation import compare_observations
from yane.benchmarks.scalar_cap import exact_cap


def run_case(name: str, seed: int, budget: int, quota: int | None) -> dict:
    import gymnasium as gym
    if budget < 1 or (quota is not None and quota < 0):
        raise ValueError("budget must be positive and quota nonnegative")
    atari = name.startswith("ALE/")
    options = {}
    if atari:
        import ale_py
        gym.register_envs(ale_py)
        options.update(obs_type="grayscale", repeat_action_probability=.25)
    env = gym.make(name, **options)
    try:
        n_inputs, encode = _observation_encoder(env.observation_space, "area")
        n_outputs, decode = _action_decoder(env.action_space)
        seeds = list(map(int, np.random.default_rng(seed).choice(2**30, 6, replace=False)))
        training, held = seeds[:2], seeds[2:]
        engine = NeuroEvolution(seed=seed)
        engine.configure(n_inputs=n_inputs, n_outputs=n_outputs)
        engine.set_max_evaluations(budget)
        # Equal measured selection-time value removes a machine-timing confound.
        original_submit = engine._population.submit
        engine._population.submit = lambda g, f, elapsed_ms=None: original_submit(g, f, 1.0)
        original_train = engine.train
        phase = "profiling"
        steps = {"training": [0], "profiling": [0]}
        calls = {"training": 0, "profiling": 0}
        group_actual = peak = extra = submitted = repeated = events = 0
        original_run = engine._run_evaluations

        def run_evaluation(genome, fitness_fn):
            nonlocal group_actual, peak, extra, submitted, repeated, events
            result = original_run(genome, fitness_fn)
            primary = len(result.raw_fitnesses) or 1
            used = result.n_fitness_calls - primary
            assert used >= 0
            group_actual += used
            extra += used
            submitted += 1
            repeated += primary - 1
            events += int(used > 0)
            peak = max(peak, group_actual)
            if submitted % engine._population_size == 0:
                group_actual = 0
            return result

        def train(*args, **kwargs):
            nonlocal phase
            phase = "training"
            if quota is not None:
                engine.set_lamarck_budget(quota)
            return original_train(*args, **kwargs)

        engine._run_evaluations = run_evaluation
        engine.train = train
        train_cap, held_cap = (160, 400) if atari else (200, 500)

        def fitness(genome):
            calls[phase] += 1
            return mean(_episode(env, s, train_cap, encode, decode, genome,
                                 steps_out=steps[phase]) for s in training)

        tick = time.monotonic()
        with exact_cap(engine):
            result = engine.auto_train(fitness, n_warmup=5)
        elapsed = time.monotonic() - tick
        if (engine.stop_reason != "max_evaluations"
                or calls != {"training": budget, "profiling": 10}
                or submitted + repeated + extra != budget):
            raise RuntimeError("Budget accounting mismatch")
        best = result.best_genome
        rows = [compare_observations(env, s, held_cap, encode, decode, best) for s in held]
        random_rewards = [_episode(env, s, held_cap, encode, decode) for s in held]
        replay = mean(_episode(env, s, train_cap, encode, decode, best) for s in training)
        return dict(env=name, seed=seed, budget=budget, quota=quota, train_seeds=training,
                    hold_seeds=held, train_cap=train_cap, hold_cap=held_cap,
                    profile_calls=calls["profiling"], train_calls=calls["training"],
                    train_steps=steps["training"][0], profile_steps=steps["profiling"][0],
                    elapsed=elapsed, pop_size=engine._population_size,
                    meta_ticks=engine.get_meta_optimizer_diagnostics().get("n_ticks"),
                    submitted=submitted, repeated=repeated, extra=extra, events=events,
                    peak_quota_cost=peak, quota_violation=quota is not None and peak > quota,
                    train_raw=result.final_fitness, replay=replay,
                    live=[r["live_reward"] for r in rows], frozen=[r["frozen_reward"] for r in rows],
                    disagreements=sum(r["action_disagreements"] for r in rows),
                    random=random_rewards, gym=version("gymnasium"),
                    ale=version("ale-py") if atari else None)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("env")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--quota", type=int)
    args = parser.parse_args()
    print(json.dumps(run_case(args.env, args.seed, args.budget, args.quota)))


if __name__ == "__main__":
    main()
