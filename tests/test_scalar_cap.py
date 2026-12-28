import pytest
from yane import NeuroEvolution
from yane.util import logger
from yane.benchmarks.scalar_cap import exact_cap

@pytest.mark.parametrize('mode',['hill_climbing','sa','nes','cma_es'])
@pytest.mark.parametrize('limit',[1,2,5,7,17,31])
def test_exact(mode,limit,tmp_path,monkeypatch):
    monkeypatch.setattr(logger,'log_root',tmp_path)
    e=NeuroEvolution(seed=13)
    e.configure(2,2)
    e.set_lamarck(n_steps=3,mode=mode)
    e.set_max_evaluations(limit)
    calls=0
    def fitness(g):
        nonlocal calls
        calls+=1
        g.reset()
        return sum(g.forward([0.25,0.75]))
    with exact_cap(e):
        e.train(fitness,run_name='test')
    assert e._n_evaluations_done == calls == limit
    assert e.stop_reason=='max_evaluations'
    assert e._lamarck.steps==3

@pytest.mark.parametrize('mode',['hill_climbing','sa','nes','cma_es'])
@pytest.mark.parametrize('limit',[1,2,5,7,17,31])
def test_anytime_exact(mode,limit,tmp_path,monkeypatch):
    monkeypatch.setattr(logger,'log_root',tmp_path)
    e=NeuroEvolution(seed=13)
    e.configure(2,2)
    e.set_anytime_eval(enabled=True,min_evals=1,max_evals=5,promotion_frac=1.0)
    e.set_lamarck(n_steps=3,mode=mode)
    e.set_max_evaluations(limit)
    calls=0
    def fitness(g):
        nonlocal calls
        calls+=1
        g.reset()
        return sum(g.forward([0.25,0.75]))
    with exact_cap(e):
        e.train(fitness,run_name='test')
    assert e._n_evaluations_done == calls == limit
    assert e.stop_reason=='max_evaluations'
    assert e._lamarck.steps==3
    assert e._runner.anytime_max_evals==5

@pytest.mark.parametrize('mode',['hill_climbing','sa','nes','cma_es'])
def test_adaptive_cap(mode,tmp_path,monkeypatch):
    monkeypatch.setattr(logger,'log_root',tmp_path)
    e=NeuroEvolution(seed=13)
    e.configure(2,2)
    e.set_lamarck(n_steps=0,mode=mode)
    monkeypatch.setattr(e._lamarck,'adaptive_steps',lambda *_: 3)
    e.set_max_evaluations(17)
    calls=0
    def fitness(g):
        nonlocal calls
        calls+=1
        g.reset()
        return sum(g.forward([0.25,0.75]))
    with exact_cap(e):
        e.train(fitness,run_name='test')
    assert e._n_evaluations_done == calls == 17
    assert e.stop_reason=='max_evaluations'

def test_generator_is_rejected_without_call():
    e=NeuroEvolution(seed=13)
    e.configure(2,2)
    e.set_max_evaluations(3)
    runner = e._runner
    original = runner.run
    def fitness(_):
        pytest.fail("generator must not run")
        yield 1
    with exact_cap(e), pytest.raises(ValueError,match="scalar"):
        runner.run(e._population.select_for_evaluation(),fitness,e._population,e._lamarck)
    assert runner.run == original


def test_restores_configuration_on_failed_evaluator():
    e=NeuroEvolution(seed=13)
    e.configure(2,2)
    e.set_max_evaluations(3)
    e.set_lamarck(n_steps=7,mode="nes")
    e.set_anytime_eval(enabled=True,min_evals=1,max_evals=5)
    runner = e._runner
    original = runner.run
    def fitness(_):
        raise RuntimeError("evaluator failed")
    with exact_cap(e), pytest.raises(RuntimeError,match="evaluator failed"):
        runner.run(e._population.select_for_evaluation(),fitness,e._population,e._lamarck)
    assert runner.run == original
    assert e._lamarck.steps == 7
    assert runner.anytime_max_evals == 5
