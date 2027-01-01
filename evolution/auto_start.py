"""Small, bounded fresh-population diversity for zero-configuration training."""
from __future__ import annotations

import math
import random

import numpy as np

from yane.core.connection import Connection


def seed_auto_population(engine) -> int:
    """Add sparse direct input-output candidates only to an untouched fresh seed.

    Keep the original seed and evaluation limit. No scoring is performed here.
    Loaded and transferred seeds are deliberately excluded even if empty.
    """
    provenance = engine._fresh_auto_start_seed
    engine._fresh_auto_start_seed = None
    pop = engine._population
    if (provenance is None or pop is None
            or engine._island_model is not None or engine._current_genome is not None
            or pop._total_submitted or pop._evaluated or len(pop._unevaluated) != 1
            or pop._unevaluated[0] is not provenance
            or engine._n_initial_hidden or pop._template.connection_count
            or provenance.connection_count):
        return 0
    template = pop._template
    if any((template.conv_stack, template.grouper, template.out_grouper,
            provenance.conv_stack, provenance.grouper, provenance.out_grouper)):
        return 0
    ni, no = len(template.input_nodes), len(template.output_nodes)
    if ni <= 0 or no <= 0 or len(template.nodes) != ni + no:
        return 0
    cap = min(ni * no, max(ni, no))
    if template.max_connections is not None:
        cap = min(cap, template.max_connections)
    if cap <= 0:
        return 0
    limit = engine._max_evaluations
    if limit is None:
        limit = engine.max_iterations or pop.max_size
    n = min(8, pop.max_size - 1, max(0, math.isqrt(max(0, limit)) - 1))
    if n <= 0:
        return 0

    # Use a private random stream; copying genomes currently consumes global
    # constructor randomness, so restore the existing streams after copying.
    rng = random.Random()
    if engine._seed is not None:
        rng.seed(engine._seed ^ 0xC019)
    else:
        rng.setstate(random.getstate())
    prng, nrng = random.getstate(), np.random.get_state()
    try:
        clone = random.Random()
        clone.setstate(rng.getstate())
        construction_seed = clone.getrandbits(32)
        random.seed(construction_seed)
        np.random.seed(construction_seed)
        for _ in range(n):
            genome = template.copy()
            k = rng.randint(min(no, cap), cap)
            for edge in rng.sample(range(ni * no), k):
                i, j = divmod(edge, no)
                src, dst = genome.input_nodes[i], genome.output_nodes[j]
                conn = Connection(dst, innovation=pop._tracker.get_connection(
                    src.innovation, dst.innovation))
                conn.weight = rng.gauss(0, 0.3)
                src.connections.append(conn)
            genome._invalidate_topology()
            pop._unevaluated.append(genome)
    finally:
        random.setstate(prng)
        np.random.set_state(nrng)
    return n
