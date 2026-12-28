"""Experimental scalar-only training call cap. Profiling is separately accounted.

Limit optional refinement before executing it, never interrupt a candidate
mid-mutation. Fixed multi-eval and generator modes are rejected. Anytime mode is supported with minimum one; optional promotions can be shortened at the budget boundary.
"""
import inspect
from contextlib import contextmanager
from unittest.mock import patch

def allowed_steps(refiner, genome, desired, available, *, baseline_known):
    if desired <= 0:
        return 0
    remaining = available - int(not baseline_known)
    if refiner.nes_mode:
        return max(0, min(desired, (remaining - 1) // 2))
    if refiner.cma_mode:
        dimension = len(genome.get_lamarck_connections()) + len(genome.nodes)
        batch = max(refiner.cma_population, 2 * dimension)
        return max(0, min(desired, remaining // max(1, batch)))
    return max(0, min(desired, remaining))

@contextmanager
def exact_cap(engine):
    """Cap calls at engine._max_evaluations within ordinary scalar train loop."""
    runner = engine._runner
    old_run = runner.run
    def bounded(genome, fitness_fn, population, refiner):
        remaining = engine._max_evaluations - engine._n_evaluations_done
        if remaining <= 0:
            raise AssertionError("runner called with exhausted budget")
        if inspect.isgeneratorfunction(fitness_fn) or runner.n_evaluations != 1 or (runner.anytime_enabled and runner.anytime_min_evals != 1):
            raise ValueError("experimental cap requires scalar single evaluation or anytime minimum one")
        original_max = runner.anytime_max_evals
        reserve = min(remaining, original_max) if runner.anytime_enabled else 1
        explicit = refiner.steps
        orig_adaptive = refiner.adaptive_steps
        actual = 0
        def count(g):
            nonlocal actual
            if actual >= remaining:
                raise RuntimeError("evaluation budget estimate failed")
            actual += 1
            return fitness_fn(g)
        def adaptive(*args):
            if explicit > 0:
                return 0
            return allowed_steps(refiner, genome, orig_adaptive(*args),
                                 remaining-actual, baseline_known=True)
        try:
            refiner.steps = allowed_steps(refiner, genome, explicit, remaining-reserve,
                                          baseline_known=False)
            if runner.anytime_enabled:
                runner.anytime_max_evals = reserve
            with patch.object(refiner, 'adaptive_steps', adaptive):
                result = old_run(genome, count, population, refiner)
            if result.n_fitness_calls != actual:
                raise RuntimeError("training fitness count mismatch")
            return result
        finally:
            refiner.steps = explicit
            runner.anytime_max_evals = original_max
    with patch.object(runner,'run',bounded):
        yield
