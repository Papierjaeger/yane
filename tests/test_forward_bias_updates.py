"""Regression: cached linear input paths must read in-place bias updates."""
from copy import deepcopy
import pickle
from unittest.mock import patch
import pytest

from yane import NeuroEvolution
from yane.core.connection import Connection
from yane.util.activation import ActivationType


def _network(fanout, general_input, initial_bias):
    engine = NeuroEvolution(seed=7)
    engine.configure(n_inputs=2, n_outputs=fanout)
    g = engine.next_genome()
    src, other = g.input_nodes
    src.activation = ActivationType.LINEAR
    src.persist_value = False
    src.bias = initial_bias
    src.input_scale = 2.
    other.activation = ActivationType.SIGMOID if general_input else ActivationType.LINEAR
    other.bias = 0.
    for out in g.output_nodes:
        out.activation = ActivationType.LINEAR
        out.bias = 0.
        c = Connection(out)
        c.weight = 1.
        src.connections.append(c)
    g._invalidate_topology()
    return engine,g


@pytest.mark.parametrize("fanout", [1,35])
@pytest.mark.parametrize("general_input", [False,True])
@pytest.mark.parametrize("initial_bias", [0.,1.5])
def test_cached_forward_observes_bias_changes_without_recompile(fanout,general_input,initial_bias):
    _,g=_network(fanout,general_input,initial_bias)
    assert g.forward([.25,.1]) == pytest.approx([.5+initial_bias]*fanout)
    dispatch=g._forward_dispatch
    for new_bias in (1.5,0.,-.75):
        g.input_nodes[0].bias=new_bias
        g.reset()
        expected=[.5+new_bias]*fanout
        assert g.forward([.25,.1]) == pytest.approx(expected)
        assert g._forward_dispatch is dispatch
        for clone in (deepcopy(g),pickle.loads(pickle.dumps(g)),g.copy()):
            clone.reset()
            assert clone.forward([.25,.1]) == pytest.approx(expected)
        assert g.forward_batch([[.25,.1]])[0] == pytest.approx(expected)


def test_lamarck_keeps_improvement_from_input_bias_only():
    engine,g=_network(1,False,0.)
    def evaluate(g):
        g.reset()
        return g.forward([0.,0.])[0]
    assert evaluate(g)==0.
    # Lamarck perturbs one connection then three node biases (two inputs,
    # one output). Only the first input bias changes.
    with patch("yane.evolution.lamarck_refiner.random.gauss",side_effect=[0.,1.,0.,0.]):
        result=engine._lamarck_refine(g,evaluate,baseline_fitness=0.,n_steps=1)
    assert result==pytest.approx(1.)
    assert g.input_nodes[0].bias==pytest.approx(1.)
    assert evaluate(g)==pytest.approx(result)
    assert evaluate(deepcopy(g))==pytest.approx(result)


def test_lamarck_rejected_bias_update_restores_output():
    engine,g=_network(1,False,0.)
    def evaluate(g):
        g.reset()
        return g.forward([0.,0.])[0]
    assert evaluate(g)==0.
    with patch("yane.evolution.lamarck_refiner.random.gauss",side_effect=[0.,-1.,0.,0.]):
        result=engine._lamarck_refine(g,evaluate,baseline_fitness=0.,n_steps=1)
    assert result==pytest.approx(0.)
    assert g.input_nodes[0].bias==0.
    assert evaluate(g)==pytest.approx(result)
