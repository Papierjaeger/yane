"""Recurrent firing order must not depend on allocation/hash iteration."""
from copy import deepcopy
import pickle

import pytest

from yane.core.connection import Connection
from yane.core.genome import Genome
from yane.core.node import Node, NodeType
from yane.util.activation import ActivationType


class _HashedNode(Node):
    """Different identity-hash layout without changing topology or genes."""
    def __init__(self, kind, value):
        super().__init__(kind)
        self.hash_value = value

    def __hash__(self):
        return self.hash_value


def _graph(hashes=None, triggers=1):
    g = Genome()
    kinds = (NodeType.INPUT, NodeType.INPUT, NodeType.OUTPUT, NodeType.OUTPUT)
    g.nodes = ([Node(k) for k in kinds] if hashes is None else
               [_HashedNode(k, h) for k, h in zip(kinds, hashes)])
    g.input_nodes = g.nodes[:2]; g.output_nodes = g.nodes[2:]
    for i, node in enumerate(g.nodes):
        node.activation = ActivationType.LINEAR
        node.max_triggers = triggers
        node.input_index = i if i < 2 else 0
        node.bias = 0.
    a, b, x, y = g.nodes
    for src, dst, weight in ((a, x, 1.), (b, y, 1.), (x, y, .5), (y, x, .5)):
        c = Connection(dst)
        c.weight = weight
        src.connections.append(c)
    g._invalidate_topology()
    return g


@pytest.mark.parametrize("hashes", [(3, 4, 1, 2), (3, 4, 2, 1)])
def test_recurrent_result_uses_model_order_not_identity_hash(hashes):
    g = _graph(hashes)
    assert g.forward([1, 2]) == pytest.approx([2.25, 2.5])
    g.reset()
    assert g.forward([1, 2]) == pytest.approx([2.25, 2.5])


@pytest.mark.parametrize("hashes", [(3, 4, 1, 2), (3, 4, 2, 1)])
def test_tick_uses_the_same_stable_order(hashes):
    g = _graph(hashes)
    g.set_inputs([1, 2])
    g.tick(); g.tick()
    assert g.get_outputs() == pytest.approx([2.25, 2.5])


@pytest.mark.parametrize("triggers", [1, 3])
def test_recurrent_forward_clones_pickle_and_batch_match(triggers):
    g = _graph(triggers=triggers)
    sequence = [[1., 2.], [-1., .25], [0., 0.]]
    g.reset()
    expected = [g.forward(x) for x in sequence]
    # Hold copies simultaneously so object allocation is diverse. All nodes
    # have legacy innovation=-1, which cannot define a unique ordering.
    copies = [c for _ in range(12) for c in (g.copy(), deepcopy(g), pickle.loads(pickle.dumps(g)))]
    for c in copies:
        c.reset()
        for row, want in zip(sequence, expected):
            assert c.forward(row) == pytest.approx(want)
        c.reset()
        for row, want in zip(c.forward_batch(sequence), expected):
            assert row == pytest.approx(want)
