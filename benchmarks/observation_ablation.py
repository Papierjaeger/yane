"""Measure observation dependence, not merely action diversity, on held-out episodes."""
from __future__ import annotations

from copy import deepcopy
import random

import numpy as np


def _clone_for_inference(genome):
    clone = deepcopy(genome)
    # A probabilistic output node must not look responsive because it sampled
    # different noise. Disabling noise on the diagnostic copy preserves weights
    # and leaves the training policy and other evaluations unchanged.
    if hasattr(clone, "set_probabilistic"):
        clone.set_probabilistic(enabled=False)
    clone.reset()
    return clone


def compare_observations(env, seed, max_steps, encode, decode, genome):
    """Run two fresh greedy episodes and a shadow on the live trajectory.

    The frozen policy receives the encoded initial observation at every step
    and retains its own recurrent state. The shadow's counterfactual action
    never affects the environment. The independent frozen trajectory measures
    the effect on reward; the shadow measures action differences at equal times.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    prng, nrng = random.getstate(), np.random.get_state()
    try:
        # Keep clone construction and diagnostic evaluation isolated from the
        # training/random baseline RNG streams.
        random.seed(seed)
        np.random.seed(seed % 2**32)
        live = _clone_for_inference(genome)
        shadow = _clone_for_inference(genome)
        frozen = _clone_for_inference(genome)
        obs, _ = env.reset(seed=seed)
        initial = encode(obs).copy()
        live_reward = 0.
        disagreements = 0
        for live_steps in range(1, max_steps + 1):
            action = decode(live.forward(encode(obs)))
            shadow_action = decode(shadow.forward(initial.copy()))
            if not np.allclose(action, shadow_action, rtol=0., atol=1e-6):
                disagreements += 1
            obs, reward, terminated, truncated, _ = env.step(action)
            live_reward += float(reward)
            if terminated or truncated:
                break

        random.seed(seed)
        np.random.seed(seed % 2**32)
        obs, _ = env.reset(seed=seed)
        first = encode(obs).copy()
        frozen_reward = 0.
        for frozen_steps in range(1, max_steps + 1):
            action = decode(frozen.forward(first.copy()))
            obs, reward, terminated, truncated, _ = env.step(action)
            frozen_reward += float(reward)
            if terminated or truncated:
                break
        return dict(seed=seed, live_reward=live_reward, frozen_reward=frozen_reward,
                    live_steps=live_steps, frozen_steps=frozen_steps,
                    action_disagreements=disagreements)
    finally:
        random.setstate(prng)
        np.random.set_state(nrng)
