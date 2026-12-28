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


def test_action_trace_records_rewards_switches_and_ties_without_changing_score():
    class FakeEnv:
        def reset(self, *, seed):
            self.step_number = 0
            return 0, {}

        def step(self, action):
            self.step_number += 1
            return self.step_number, (0, 3, -1)[self.step_number - 1], False, self.step_number == 3, {}

    genome = SimpleNamespace(reset=lambda: None, forward=lambda obs: ([1, 1], [0, 1], [0, 1])[obs])
    _, decode = _action_decoder(gym.spaces.Discrete(2))
    trace = {}
    assert _episode(FakeEnv(), 13, 5, lambda x: x, decode, genome, trace=trace) == 2
    assert trace == {
        "action_counts": {"0": 1, "1": 2}, "action_switches": 1, "positive_steps": 1,
        "negative_steps": 1, "first_positive_step": 2, "top_score_ties": 1,
        "steps": 3, "reward": 2,
    }
    assert _episode(FakeEnv(), 13, 5, lambda x: x, decode, genome) == 2


def test_discrete_exploration_is_repeatable_and_keeps_random_baseline_separate():
    class FakeEnv:
        action_space = gym.spaces.Discrete(4)

        def reset(self, *, seed):
            return 0, {}

        def step(self, action):
            return 0, int(action == 1), False, False, {}

    genome = SimpleNamespace(reset=lambda: None, forward=lambda obs: [1, 0, 0, 0])
    _, decode = _action_decoder(FakeEnv.action_space)

    def simulate(rate, policy=genome):
        trace = {}
        _episode(FakeEnv(), 77, 100, lambda x: x, decode, policy, trace=trace, exploration_rate=rate)
        return trace

    assert simulate(0)["action_counts"] == {"0": 100}
    assert len(simulate(0.1)["action_counts"]) > 1
    assert simulate(0.1) == simulate(0.1)
    assert simulate(0, None) == simulate(0.1, None)


def test_trace_rejects_non_discrete_actions():
    with pytest.raises(ValueError, match="require discrete actions"):
        run_case("MountainCarContinuous-v0", 13, train_seconds=1, max_steps=10,
                 holdouts=3, warmup=5, trace_actions=True)


def test_seeded_tie_sampling_only_chooses_joint_maxima():
    class FakeEnv:
        action_space = gym.spaces.Discrete(3, start=4)

        def reset(self, *, seed):
            return 0, {}

        def step(self, action):
            return 0, 0, False, False, {}

    genome = SimpleNamespace(reset=lambda: None, forward=lambda obs: [1, 0, 1])
    _, decode = _action_decoder(FakeEnv.action_space)

    def simulate():
        trace = {}
        _episode(FakeEnv(), 77, 100, lambda x: x, decode, genome, trace=trace, sample_ties=True)
        return trace

    trace = simulate()
    assert set(trace["action_counts"]) == {"4", "6"}
    assert trace["top_score_ties"] == 100
    assert trace == simulate()

@pytest.mark.parametrize("env_id", ["CartPole-v1", "Acrobot-v1", "FrozenLake-v1", "Pendulum-v1"])
def test_eval_budget_reports_independent_training_and_profiling(env_id, tmp_path, monkeypatch):
    from yane.util import logger
    monkeypatch.setattr(logger, "log_root", tmp_path)
    row = run_case(env_id, 103, train_seconds=None, train_evaluations=17,
                   max_steps=30, holdouts=2, warmup=5)
    assert row["training_calls"] == 17
    assert row["profiling_calls"] == 10
    assert row["fitness_calls"] == 27
    assert row["stop_reason"] == "max_evaluations"


def test_reject_ambiguous_budget():
    with pytest.raises(ValueError, match="exactly one"):
        run_case("CartPole-v1", 1, train_seconds=10, train_evaluations=5,
                 max_steps=30, holdouts=2, warmup=5)
