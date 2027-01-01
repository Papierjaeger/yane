import random
import numpy as np
import pytest
from yane import NeuroEvolution
from yane.evolution.auto_start import seed_auto_population

def configured(**kw):
    e=NeuroEvolution(seed=13)
    e.configure(kw.pop("n_inputs",4),kw.pop("n_outputs",2),**kw)
    e.set_max_evaluations(24)
    return e

def signature(g):
    return [(n.innovation,c.target.innovation,c.innovation,c.weight)
            for n in g.nodes for c in n.connections]

def test_preserves_seed_and_evaluation_budget():
    e=configured(stateful=False)
    pop=e.population
    seed=pop._unevaluated[0]
    assert seed_auto_population(e)==3
    assert pop._unevaluated[0] is seed
    assert seed.connection_count==pop._template.connection_count==0
    assert e._max_evaluations==24 and pop._total_submitted==0
    assert all(g.connection_count>0 and not g.allow_memory for g in pop._unevaluated[1:])
    assert len({g._genome_id for g in pop._unevaluated})==4
    assert seed_auto_population(e)==0

def test_reproducibility_and_rng_guard():
    a,b=configured(),configured()
    s,n=random.getstate(),np.random.get_state()
    assert seed_auto_population(a)==3
    assert s==random.getstate()
    now=np.random.get_state()
    assert n[0]==now[0] and n[2:]==now[2:]
    np.testing.assert_array_equal(n[1],now[1])
    assert seed_auto_population(b)==3
    assert [signature(g) for g in a.population._unevaluated]==[signature(g) for g in b.population._unevaluated]

@pytest.mark.parametrize("cap,count,edges",[(0,0,[]),(1,3,[1,1,1]),(4,3,None)])
def test_connection_limit(cap,count,edges):
    e=configured(max_connections=cap)
    assert seed_auto_population(e)==count
    actual=[g.connection_count for g in e.population._unevaluated[1:]]
    if edges is not None: assert actual==edges
    assert all(x<=cap for x in actual)

@pytest.mark.parametrize("budget,size,expected",[(1,100,0),(24,2,1),(100000,100,8)])
def test_bounded_candidates(budget,size,expected):
    e=configured()
    e.set_max_evaluations(budget)
    e.set_population_size(size)
    assert seed_auto_population(e)==expected

def test_explicit_hidden():
    e=configured(n_initial_hidden=2)
    assert seed_auto_population(e)==0

def test_loaded_seed_even_if_empty():
    e=configured()
    e.load_genome_as_seed(e.population._unevaluated[0])
    assert seed_auto_population(e)==0
    assert len(e.population._unevaluated)==1

def test_restored_fresh_checkpoint(tmp_path):
    e=configured()
    p=tmp_path/"fresh.pkl"
    e.save_checkpoint(p)
    for loaded in (NeuroEvolution(seed=13),configured()):
        loaded.load_checkpoint(p)
        assert seed_auto_population(loaded)==0
        assert len(loaded.population._unevaluated)==1

def test_warm_start_fresh_checkpoint(tmp_path):
    e=configured()
    p=tmp_path/"fresh.pkl"
    e.save_checkpoint(p)
    f=configured()
    assert f.warm_start_from_checkpoint(p)==1
    assert seed_auto_population(f)==0

def test_manual_evaluation_untouched():
    e=configured()
    e.next_genome()
    assert seed_auto_population(e)==0
    e.submit_fitness(1.)
    assert seed_auto_population(e)==0

def test_reconfigured_fresh():
    e=configured()
    e.load_genome_as_seed(e.population._unevaluated[0])
    e.configure(4,2)
    assert seed_auto_population(e)==3

def test_auto_train_entrypoint():
    e=configured()
    e.set_knowledge_base()
    r=e.auto_train(lambda g: float(g.forward([1,0,0,0])[0]),n_warmup=5)
    assert "Additional fresh start candidates: 3" in r.auto_config_report
    assert e._fresh_auto_start_seed is None
