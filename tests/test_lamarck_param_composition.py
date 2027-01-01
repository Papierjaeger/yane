"""Registry edits must not reinitialize unrelated Lamarck settings."""
from itertools import permutations
from types import SimpleNamespace

import pytest

from yane import NeuroEvolution
from yane.evolution.auto_train import apply_cold_start_defaults


MODES = ("hill_climbing", "nes", "sa", "cma_es")


def algorithm(ref):
    return "nes" if ref.nes_mode else "sa" if ref.sa_mode else "cma_es" if ref.cma_mode else "hill_climbing"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("order", list(permutations(("mode", "n_steps", "sigma"))))
def test_registry_parameter_order_is_independent(mode, order):
    engine = NeuroEvolution(seed=7)
    values = {"mode": mode, "n_steps": 7, "sigma": .42}
    for key in order:
        engine.set_param("lamarck." + key, values[key])
    ref = engine._lamarck
    assert (algorithm(ref), ref.steps, ref.max_steps, ref.sigma) == (mode, 7, 0, .42)
    space = engine.get_param_space()
    assert {key: space["lamarck." + key]["current"] for key in values} == values


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("adaptive", [False, True])
def test_mode_and_sigma_preserve_live_schedule_and_custom_settings(mode, adaptive):
    engine = NeuroEvolution(seed=7)
    ref = engine._lamarck
    ref.nes_lr, ref.sa_cooling, ref.sa_t0, ref.cma_population = .07, .81, .3, 10
    if adaptive:
        ref.set_adaptive(8, .37, .25)
    else:
        ref.set_explicit(7, .25)
    ref.set_budget(19)
    assert ref._consume_budget(4)
    ref.n_applied = 3
    engine.set_param("lamarck.mode", mode)
    assert ref.sigma == .25
    engine.set_param("lamarck.sigma", .83)
    assert algorithm(ref) == mode
    assert (ref.steps, ref.max_steps) == ((0, 8) if adaptive else (7, 0))
    assert ref.sigma == .83
    assert (ref.nes_lr, ref.sa_cooling, ref.sa_t0, ref.cma_population) == (.07, .81, .3, 10)
    assert (ref.budget_per_gen, ref.budget_remaining, ref.n_applied) == (19, 15, 3)
    if adaptive:
        assert ref.top_k == .37


@pytest.mark.parametrize("mode", MODES)
def test_disabled_mode_and_sigma_changes_do_not_enable_refinement(mode):
    engine = NeuroEvolution(seed=7)
    engine.set_param("lamarck.enabled", False)
    engine.set_param("lamarck.mode", mode)
    engine.set_param("lamarck.sigma", .53)
    ref = engine._lamarck
    assert (ref.steps, ref.max_steps, ref.mode, ref.sigma) == (0, 0, "off", .53)
    assert not engine.get_param_space()["lamarck.enabled"]["current"]
    assert algorithm(ref) == mode
    engine.set_param("lamarck.enabled", True)
    assert (algorithm(ref), ref.steps, ref.sigma) == (mode, 5, .53)
    assert engine.get_param_space()["lamarck.n_steps"]["current"] == 5


@pytest.mark.parametrize("mode", MODES)
def test_zero_explicit_steps_does_not_change_algorithm(mode):
    engine = NeuroEvolution(seed=7)
    engine.set_lamarck(n_steps=7, mode=mode, sigma=.61)
    engine.set_param("lamarck.n_steps", 0)
    ref = engine._lamarck
    assert (algorithm(ref), ref.steps, ref.max_steps, ref.sigma) == (mode, 0, 0, .61)
    assert not engine.get_param_space()["lamarck.enabled"]["current"]


def test_registry_reads_actual_direct_configuration():
    engine = NeuroEvolution(seed=7)
    engine.set_lamarck_adaptive(max_steps=4, mode="nes", sigma=.87)
    registry = engine.get_param_registry()
    assert registry.get_current("lamarck.mode") == "nes"
    assert registry.get_current("lamarck.n_steps") == 0
    assert registry.get_current("lamarck.sigma") == .87
    assert registry.get_current("lamarck.enabled") is True
    engine.set_lamarck(n_steps=6, mode="sa", sigma=.71)
    assert registry.get_current("lamarck.mode") == "sa"
    assert registry.get_current("lamarck.n_steps") == 6
    assert registry.get_current("lamarck.sigma") == .71
    engine.set_param("lamarck.n_steps", 8)
    assert algorithm(engine._lamarck) == "sa"
    assert registry.get_change_log()[-1] == {"name": "lamarck.n_steps", "old": 6, "new": 8}


def test_cold_start_continuous_preserves_low_cost_default():
    engine = NeuroEvolution(seed=7)
    engine.configure(n_inputs=4, n_outputs=3)
    applied = apply_cold_start_defaults(engine, SimpleNamespace(task_type="rl_continuous"))
    assert applied["lamarck.mode"] == "hill_climbing"
    assert engine._lamarck.mode == "explicit"
    assert engine._lamarck.steps == 5
    assert engine.get_param_space()["lamarck.mode"]["current"] == "hill_climbing"
    engine.set_param("lamarck.sigma", .7)
    assert engine._lamarck.steps == 5
    assert engine._lamarck.sigma == .7


def test_auto_train_applies_confident_kb_optimizer_without_reset(monkeypatch):
    from yane.benchmarks.scalar_cap import exact_cap

    engine = NeuroEvolution(seed=7)
    engine.configure(2, 1)
    engine.set_knowledge_base()
    engine.set_max_evaluations(60)
    engine.set_lamarck_budget(80)
    monkeypatch.setattr(engine.knowledge_base, "suggest", lambda *args, **kwargs: [{
        "params": {"lamarck.mode": "cma_es", "lamarck.n_steps": 2, "lamarck.sigma": .7},
        "confidence": .9,
    }])
    ref = engine._lamarck
    original = ref.refine_cma_es
    invoked = []
    def record(*args, **kwargs):
        invoked.append((ref.optimizer, ref.sigma))
        return original(*args, **kwargs)
    monkeypatch.setattr(ref, "refine_cma_es", record)
    calls = []
    def evaluate(genome):
        calls.append(1)
        genome.reset()
        return float(genome.forward([.3, .7])[0])
    with exact_cap(engine):
        result = engine.auto_train(evaluate, n_warmup=5)
    assert result.kb_suggestions_used
    assert invoked and set(invoked) == {("cma_es", .7)}
    assert len(calls) == 70  # 10 profile, 60 train calls
    assert result.final_params["lamarck.mode"] == "cma_es"
    assert result.final_params["lamarck.n_steps"] == 2
    assert result.final_params["lamarck.sigma"] == .7


def test_invalid_mode_has_no_side_effects():
    engine = NeuroEvolution(seed=7)
    engine.set_lamarck(n_steps=8, mode="nes", sigma=.7)
    with pytest.raises(ValueError):
        engine.set_param("lamarck.mode", "wrong")
    assert algorithm(engine._lamarck) == "nes"
    assert engine._lamarck.steps == 8
    assert engine._lamarck.sigma == .7


@pytest.mark.parametrize("mode,method", [
    ("hill_climbing", "refine"), ("nes", "refine_nes"),
    ("sa", "refine_sa"), ("cma_es", "refine_cma_es"),
])
def test_actual_evaluation_uses_composed_optimizer(mode, method, monkeypatch):
    engine = NeuroEvolution(seed=7)
    engine.configure(2, 1)
    engine.set_param("lamarck.mode", mode)
    engine.set_param("lamarck.n_steps", 2)
    engine.set_param("lamarck.sigma", .67)
    ref = engine._lamarck
    engine.set_lamarck_budget(80)
    calls = []
    invocations = []
    for name in ("refine", "refine_nes", "refine_sa", "refine_cma_es"):
        original = getattr(ref, name)
        def record(*args, original=original, name=name, **kwargs):
            invocations.append(name)
            return original(*args, **kwargs)
        monkeypatch.setattr(ref, name, record)
    def evaluate(genome):
        calls.append(1)
        genome.reset()
        return float(genome.forward([.3, .7])[0])
    g = engine._population.select_for_evaluation()
    result = engine._runner.run(g, evaluate, engine._population, ref)
    assert invocations == [method]
    assert len(calls) == result.n_fitness_calls
    assert ref.budget_remaining == 80 - (len(calls) - 1)
    assert ref.sigma == .67


def test_enabling_an_already_adaptive_refiner_is_idempotent():
    engine = NeuroEvolution(seed=7)
    engine.set_lamarck_adaptive(max_steps=4, top_k=.31, mode="sa", sigma=.85)
    engine.set_param("lamarck.enabled", True)
    ref = engine._lamarck
    assert (ref.mode, ref.max_steps, ref.top_k, ref.sigma) == ("sa_adaptive", 4, .31, .85)


def test_snapshot_tracks_internal_adaptive_changes():
    engine = NeuroEvolution(seed=7)
    engine.set_param("lamarck.enabled", False)
    engine._apply_bandit_value("n_lamarck_steps", 3)
    assert engine.get_param_space()["lamarck.enabled"]["current"] is True
