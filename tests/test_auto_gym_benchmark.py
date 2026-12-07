from types import SimpleNamespace

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from yane.benchmarks.auto_gym import _action_decoder, _episode, _observation_encoder, run_case


def test_encodes_atari_grayscale_and_rgb_and_vector():
    for shape in ((210, 160), (210, 160, 3)):
        space = gym.spaces.Box(0, 255, shape=shape, dtype=np.uint8)
        size, encode = _observation_encoder(space)
        assert size == 224
        assert encode(np.full(shape, 255, dtype=np.uint8)) == [1.0] * size
    space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
    size, encode = _observation_encoder(space)
    assert size == 4
    assert encode(np.zeros(4)) == [0.0] * size


def test_decodes_bounded_continuous_and_discrete_actions():
    space = gym.spaces.Box(np.array([-2.0, 0.0]), np.array([2.0, 1.0]), dtype=np.float32)
    size, decode = _action_decoder(space)
    assert size == 2
    assert space.contains(decode([-3.0, 3.0]))
    assert decode([0.5, 0.25]).tolist() == [0.0, 0.25]
    size, decode = _action_decoder(gym.spaces.Discrete(3, start=4))
    assert size == 3
    assert decode([0, 2, 1]) == 5


def test_random_episode_is_reproducible():
    env = gym.make("CartPole-v1")
    try:
        assert _episode(env, 77, 100, None, None) == _episode(env, 77, 100, None, None)
    finally:
        env.close()


def test_benchmark_passes_discovered_dimensions_and_uses_heldout_seeds(monkeypatch):
    import yane
    seen = {}

    class FakeGenome:
        def reset(self):
            pass

        def forward(self, inputs):
            assert len(inputs) == 4
            return [0, 1]

    class FakeTraining:
        stop_reason = "budget_exceeded"

        def __init__(self, seed):
            seen["seed"] = seed

        def set_budget(self, total_time):
            seen["seconds"] = total_time

        def auto_train(self, evaluator, **kwargs):
            seen["kwargs"] = kwargs
            evaluator(FakeGenome())
            fitness = evaluator(FakeGenome())
            return SimpleNamespace(best_genome=FakeGenome(), final_fitness=fitness)

    monkeypatch.setattr(yane, "NeuroEvolution", FakeTraining)
    row = run_case("CartPole-v1", 42, train_seconds=1.0, max_steps=10, holdouts=3, warmup=5)
    assert seen["kwargs"]["n_inputs"] == 4
    assert seen["kwargs"]["n_outputs"] == 2
    assert seen["seconds"] == 1.0
    assert row["fitness_calls"] == 2
    assert row["train_episode_seed"] not in row["holdout_seeds"]
    assert len(set(row["holdout_seeds"])) == 3
    assert len(row["heldout_rewards"]) == len(row["random_rewards"]) == 3


def test_area_pixel_sampling_preserves_off_center_pixel_at_correct_weight():
    # 29x33 gives unequal cell sizes. The last bin is 3x3.
    shape = (29, 33)
    space = gym.spaces.Box(0, 255, shape=shape, dtype=np.uint8)
    size, area = _observation_encoder(space, "area")
    _, center = _observation_encoder(space)
    obs = np.zeros(shape, dtype=np.uint8)
    obs[-1, -1] = 255
    assert size == 224
    assert sum(center(obs)) == 0
    assert area(obs) == [0] * (size - 1) + [1 / 9]


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_area_rgb_averages_color_channels_but_not_alpha(channels):
    shape = (1, 2, channels)
    obs = np.zeros(shape, dtype=np.uint8)
    obs[:, 0, 0] = 255
    if channels == 4:
        obs[..., 3] = 255
    size, area = _observation_encoder(gym.spaces.Box(0, 255, shape=shape, dtype=np.uint8), "area")
    assert size == 2
    assert area(obs) == [1 / min(3, channels), 0]


def test_area_sampling_does_not_change_vector_observations():
    space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    obs = np.array([0.25, -0.75], dtype=np.float32)
    assert _observation_encoder(space, "area")[1](obs) == _observation_encoder(space)[1](obs)
