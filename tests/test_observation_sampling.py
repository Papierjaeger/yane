"""Observation diagnostics do not change fitness calls or expose raw inputs."""
from contextvars import copy_context
from dataclasses import asdict
import json
import random

import numpy as np
import pytest

from yane import NeuroEvolution
from yane.core.observation_sampling import ObservationSampler, _active_capture
from yane.evolution.problem_profiler import ProblemProfile


def genome(width=2):
    ne = NeuroEvolution(seed=91)
    ne.configure(n_inputs=width, n_outputs=2)
    return ne._population._template.copy()


def test_scalar_reservoir_reproducible_bounded_and_immutable():
    def run():
        sampler = ObservationSampler(2)
        row = [0.0, 3.0]
        for i in range(500):
            row[0] = float(i)
            sampler.offer(row)
        row[:] = [-100.0, -100.0]
        return sampler
    py_before, np_before = random.getstate(), np.random.get_state()
    a, b = run(), run()
    assert a.panel() == b.panel()
    assert len(a.panel()) == 10
    assert all(0 <= row[0] < 500 and row[1] == 3.0 for row in a.panel())
    assert a.summary() == dict(input_width=2, rows_seen=500, sampled_rows=10,
                               unique_sampled_rows=10, varying_sampled_dimensions=1,
                               capacity=10, width_supported=True)
    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_before[0] == np_after[0] and np.array_equal(np_before[1], np_after[1])
    assert np_before[2:] == np_after[2:]


def test_batch_reservoir_only_copies_bounded_rows(monkeypatch):
    sampler = ObservationSampler(2)
    sampler.offer_batch(np.ones((4, 2)))
    copies = []
    original = sampler._copy_row
    monkeypatch.setattr(sampler, "_copy_row", lambda row: copies.append(1) or original(row))
    rows = np.column_stack((np.arange(100_000), np.full(100_000, 2)))
    sampler.offer_batch(rows)
    rows[:] = -1
    assert len(copies) <= 10
    assert sampler.summary()["rows_seen"] == 100_004
    assert len(sampler.panel()) == 10
    assert all(row[0] >= 0 and row[1] in (1, 2) for row in sampler.panel())


def test_small_mixed_batch_stream_retains_every_valid_row():
    sampler = ObservationSampler(2)
    sampler.offer([1, 2])
    sampler.offer_batch(np.array([[3, 4], [5, 6]]))
    sampler.offer([7, 8])
    sampler.offer_batch(np.array([[9, 10], [11, 12]]))
    assert set(sampler.panel()) == {(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)}


def test_malformed_nonfinite_and_width_limits():
    sampler = ObservationSampler(2)
    sampler.offer([1])
    sampler.offer([1, float("nan")])
    sampler.offer([2, float("inf")])
    sampler.offer([3, "4"])
    sampler.offer([2, 4])
    assert sampler.panel() == ((2., 4.),)
    assert sampler.summary()["rows_seen"] == 5
    assert sampler.summary()["sampled_rows"] == 1
    assert sampler.summary()["varying_sampled_dimensions"] == 0
    for width in (0, ObservationSampler.MAX_WIDTH + 1):
        wide = ObservationSampler(width)
        wide.offer([1, 2])
        wide.offer_batch(np.ones((15, 2)))
        assert wide.summary()["rows_seen"] == 16
        assert not wide.summary()["width_supported"]
        assert wide.panel() == ()


def test_nested_scope_other_model_and_exception_reset():
    a, b = genome(), genome()
    outer, inner = ObservationSampler(2), ObservationSampler(2)
    plain = a.forward([1, 2])
    with outer.capture_on(a):
        assert a.forward([1, 2]) == plain
        b.forward([99, 99])
        with pytest.raises(RuntimeError):
            with inner.capture_on(b):
                b.forward([3, 4])
                a.forward([99, 99])
                raise RuntimeError("evaluator failure")
        a.forward([5, 6])
    a.forward([99, 99])
    assert outer.panel() == ((1, 2), (5, 6))
    assert inner.panel() == ((3, 4),)
    assert _active_capture.get() is None


def test_copied_context_does_not_extend_capture_lifetime():
    g = genome()
    sampler = ObservationSampler(2)
    with sampler.capture_on(g):
        copied = copy_context()
        copied.run(g.forward, [1, 2])
    copied.run(g.forward, [7, 8])
    assert sampler.panel() == ((1, 2),)
    assert copied.run(_active_capture.get).sampler is None
    assert copied.run(_active_capture.get).genome is None


@pytest.mark.parametrize("fallback", [False, True])
def test_forward_batch_capture_counts_rows_once(fallback):
    g = genome()
    if fallback:
        g._has_cycles = True
    batch = np.array([[1., 2.], [3., 4.], [5., 6.]])
    expected = g.forward_batch(batch)
    sampler = ObservationSampler(2)
    with sampler.capture_on(g):
        assert g.forward_batch(batch) == expected
        assert g.forward_batch([]) == []
    assert sampler.summary()["rows_seen"] == 3
    assert set(sampler.panel()) == {(1, 2), (3, 4), (5, 6)}


def test_profile_capture_same_fitness_calls_and_stats_no_raw_values():
    def run(enabled):
        ne = NeuroEvolution(seed=71)
        ne.configure(n_inputs=2, n_outputs=2)
        calls = []
        def evaluator(g):
            calls.append(1)
            g.forward([1234567.0, 6.0])
            return sum(sum(x) for x in g.forward_batch([[9., 6.], [4., 6.]]))
        p = ne.profile_problem(evaluator, n_warmup=5, capture_observations=enabled)
        return len(calls), asdict(p)
    plain_count, plain = run(False)
    diag_count, diag = run(True)
    assert plain_count == diag_count == 10
    summary = diag.pop("observation_summary")
    assert plain.pop("observation_summary") is None
    diag.pop("eval_ms_per_genome"); plain.pop("eval_ms_per_genome")
    assert diag == plain
    assert summary["rows_seen"] == 30
    assert summary["sampled_rows"] == 10
    assert summary["varying_sampled_dimensions"] == 1
    assert "1234567" not in json.dumps(summary)
    assert _active_capture.get() is None


def test_profile_reports_empty_and_cleans_up_on_swallowed_error():
    ne = NeuroEvolution(seed=71); ne.configure(n_inputs=2, n_outputs=2)
    def broken(g):
        raise ValueError("bad fitness")
    p = ne.profile_problem(broken, n_warmup=5, capture_observations=True)
    assert p.observation_summary["rows_seen"] == 0
    assert p.observation_summary["sampled_rows"] == 0
    assert p.fitness_mean == 0.0
    assert _active_capture.get() is None


def test_legacy_profile_state_default():
    p = object.__new__(ProblemProfile)
    p.__setstate__({"task_type": "unknown"})
    assert p.observation_summary is None


def test_benchmark_combines_ablation_and_profile_diagnostics(tmp_path, monkeypatch):
    pytest.importorskip("gymnasium")
    from yane.benchmarks.auto_gym import run_case
    from yane.util import logger
    from yane.evolution.population import Population
    monkeypatch.setattr(logger, "log_root", tmp_path)
    submit = Population.submit
    # The observer is not a clock control. Make selection timing identical
    # for this semantic regression, as wall-time may legitimately fluctuate.
    monkeypatch.setattr(Population, "submit",
                        lambda self, genome, fitness, elapsed_ms=None: submit(self, genome, fitness, 1.0))
    opts = dict(train_seconds=None, train_evaluations=17, max_steps=30, holdouts=2,
                warmup=5, observation_ablation=True)
    base = run_case("CartPole-v1", 113, **opts)
    diag = run_case("CartPole-v1", 113, profile_observations=True, **opts)
    assert diag["profile_observations"]["rows_seen"] == diag["episode_steps"]["profiling"]
    assert diag["profile_observations"]["sampled_rows"] <= 10
    assert diag["profile_observations"]["input_width"] == diag["inputs"]
    assert diag["training_calls"] == base["training_calls"] == 17
    assert diag["profiling_calls"] == base["profiling_calls"] == 10
    for k in ("train_fitness", "heldout_rewards", "random_rewards", "observation_ablation"):
        assert diag[k] == base[k]
    assert "profile_observations" not in base
