"""Per-generation Lamarck limits count actual scalar evaluator invocations."""
import pytest
from yane import NeuroEvolution


@pytest.mark.parametrize('mode', ['hill_climbing', 'sa', 'nes', 'cma_es'])
@pytest.mark.parametrize('adaptive', [False, True])
@pytest.mark.parametrize('quota', [0, 1, 2, 3, 4, 5, 6, 9, 15, 25, 50])
def test_refinement_call_quota(mode, adaptive, quota):
    n = NeuroEvolution(seed=83)
    n.configure(n_inputs=2, n_outputs=1)
    n.set_lamarck(n_steps=5, mode=mode)
    ref = n._lamarck
    if adaptive:
        ref.steps = 0
        ref.adaptive_steps = lambda *_: 5
    ref.set_budget(quota)
    invoked = []
    def evaluate(g):
        invoked.append(g)
        g.reset()
        return float(g.forward([0.3, 0.7])[0])

    for _ in range(4):
        g = n._population.select_for_evaluation()
        start = len(invoked)
        result = n._runner.run(g, evaluate, n._population, ref)
        assert len(invoked) - start == result.n_fitness_calls
        assert ref.budget_remaining == quota - (len(invoked) - (_ + 1))
        assert len(invoked) - (_ + 1) <= quota
    ref.reset_generation_budget()
    assert ref.budget_remaining == quota
    start = len(invoked)
    result = n._runner.run(g, evaluate, n._population, ref)
    assert len(invoked) - start == result.n_fitness_calls
    assert ref.budget_remaining == quota - (result.n_fitness_calls - 1)
    assert result.n_fitness_calls - 1 <= quota


@pytest.mark.parametrize('mode', ['hill_climbing','sa','nes','cma_es'])
def test_no_partial_optimizer_when_quota_below_minimum(mode):
    n = NeuroEvolution(seed=17)
    n.configure(n_inputs=2, n_outputs=1)
    n.set_lamarck(n_steps=5, mode=mode)
    g = n._population.select_for_evaluation()
    ref = n._lamarck
    if mode == 'cma_es':
        minimum = max(ref.cma_population, 2*(len(g.get_lamarck_connections())+len(g.nodes)))+1
    else:
        minimum = 4 if mode == 'nes' else 2
    ref.set_budget(minimum-1)
    before = [(c.weight, c.enabled) for node in g.nodes for c in node.connections], [node.bias for node in g.nodes]
    result = n._runner.run(g, lambda _: 0., n._population, ref)
    after = [(c.weight, c.enabled) for node in g.nodes for c in node.connections], [node.bias for node in g.nodes]
    assert result.n_fitness_calls == 1
    assert result.n_lamarck_steps == 0
    assert ref.budget_remaining == minimum-1
    assert before == after


def test_invalid_sigma_skips_extra_evaluator_call_under_quota():
    n = NeuroEvolution(seed=2)
    n.configure(n_inputs=2,n_outputs=1)
    n.set_lamarck(n_steps=5)
    g=n._population.select_for_evaluation()
    g.lamarck_sigma=0.0
    n._lamarck.set_budget(5)
    r=n._runner.run(g,lambda _:0.,n._population,n._lamarck)
    assert r.n_fitness_calls==1
    assert n._lamarck.budget_remaining==5


def test_fresh_train_window_resets_refinement_quota():
    n = NeuroEvolution(seed=12)
    n.configure(2, 1)
    n.set_lamarck(n_steps=3)
    n.set_lamarck_budget(8)
    n.set_max_iterations(1)
    for _ in range(3):
        calls = []
        def evaluate(g):
            calls.append(1)
            g.reset()
            return float(g.forward([1, 0])[0])
        assert n.train(evaluate) == 1
        assert len(calls) == 5
        assert n._lamarck.budget_remaining == 4
