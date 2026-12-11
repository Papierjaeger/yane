"""Integration test: compare reported calls with an independent counter."""
import pytest

from yane import NeuroEvolution


@pytest.mark.parametrize("mode", ["hill_climbing", "nes", "sa", "cma_es"])
def test_training_budget_counts_weight_refinement(mode):
    calls = 0

    def evaluate(genome):
        nonlocal calls
        calls += 1
        genome.reset()
        return sum(genome.forward([0.25, 0.75]))

    engine = NeuroEvolution(seed=13)
    engine.configure(n_inputs=2, n_outputs=2)
    engine.set_lamarck(n_steps=3, mode=mode)
    engine.set_max_evaluations(5)
    genomes = engine.train(evaluate, run_name="budget_" + mode)
    assert engine.stop_reason == "max_evaluations"
    assert 1 <= genomes < 5
    assert engine.population_memory_info()["evaluations_done"] == calls


def test_adaptive_refinement_counts_only_actual_extra_calls(monkeypatch):
    from yane.evolution.evaluation import EvaluationRunner
    from yane.evolution.lamarck_refiner import LamarckRefiner

    engine = NeuroEvolution(seed=13)
    engine.configure(n_inputs=2, n_outputs=2)
    pop = engine._population
    refiner = LamarckRefiner()
    monkeypatch.setattr(refiner, "adaptive_steps", lambda *_: 2)
    calls = 0

    def fitness(_):
        nonlocal calls
        calls += 1
        return float(calls)

    result = EvaluationRunner().run(pop.select_for_evaluation(), fitness, pop, refiner)
    assert result.n_lamarck_steps == 2
    assert result.n_fitness_calls == calls == 3


def test_generator_retains_episodic_count():
    from yane.evolution.evaluation import EvaluationRunner
    from yane.evolution.lamarck_refiner import LamarckRefiner

    engine = NeuroEvolution(seed=13)
    engine.configure(n_inputs=2, n_outputs=2)
    pop = engine._population

    def fitness(_):
        yield 1.0
        yield 2.0
        yield 3.0

    result = EvaluationRunner().run(pop.select_for_evaluation(), fitness, pop, LamarckRefiner())
    assert result.n_fitness_calls == 3


def test_auto_train_counts_generations_in_genomes_not_evaluations(monkeypatch):
    from yane.evolution import auto_train

    def apply_defaults(engine, _profile):
        engine.set_lamarck(n_steps=1, mode="hill_climbing")
        return {}

    monkeypatch.setattr(auto_train, "pick_pop_size", lambda _profile: 4)
    monkeypatch.setattr(auto_train, "apply_cold_start_defaults", apply_defaults)
    calls = 0

    def evaluate(genome):
        nonlocal calls
        calls += 1
        genome.reset()
        return sum(genome.forward([0.25, 0.75]))

    engine = NeuroEvolution(seed=13)
    engine.configure(n_inputs=2, n_outputs=2)
    engine.set_knowledge_base()
    engine.set_max_evaluations(13)
    result = engine.auto_train(evaluate, n_warmup=5)

    # Five genomes at three evaluations each, plus ten profiling calls.
    assert engine.stop_reason == "max_evaluations"
    assert engine.population_memory_info()["evaluations_done"] == 15
    assert calls == 25
    assert result.total_generations == 1
