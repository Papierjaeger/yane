from __future__ import annotations
import random
import time
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from yane.core.genome import Genome
    from yane.evolution.population import Population


class LamarckRefiner:
    """Owns Lamarckian refinement state and algorithms."""

    def __init__(self) -> None:
        self.steps: int = 0         # explicit mode: >0 = always-on before eval
        self.sigma: float = 1.0     # step-size multiplier on genome.sigma_global
        # Adaptive mode — fires when steps == 0 and max_steps > 0 (default).
        self.max_steps: int = 3     # ceiling: steps at full stagnation
        self.top_k: float = 0.2     # only refine top fraction of evaluated pool
        # NES mode — if True, refine_nes() replaces refine() everywhere.
        self.nes_mode: bool = False
        self.nes_lr: float = 0.01   # learning rate for gradient step
        # SA (Simulated Annealing) mode — mutually exclusive with nes_mode.
        self.sa_mode: bool = False
        self.sa_cooling: float = 0.95   # geometric cooling factor per step
        self.sa_t0: float | None = None  # initial temperature; None = use sigma
        # CMA-ES mode — small full-covariance local optimizer.
        self.cma_mode: bool = False
        self.cma_population: int = 6
        # Cumulative counters
        self.n_applied: int = 0
        self.n_steps_total: int = 0
        self.time_ms: float = 0.0
        self.n_blocked_top_k: int = 0
        # Per-optimizer improvement tracking
        self.n_improved: int = 0    # refinements that actually improved fitness

        # Cost budget: maximum Lamarck evaluations per generation.
        # None = unlimited.  Resets each generation via reset_generation_budget().
        self.budget_per_gen: int | None = None
        self._budget_used_this_gen: int = 0
        self._budget_exhausted_count: int = 0  # how many times budget ran out

        # Per-species eligibility: set of species ids that should receive
        # Lamarck refinement.  None = all species eligible (default).
        self._eligible_species_ids: set[int] | None = None
        # Per-species diagnostics: {species_id: {"applied": int, "steps": int, "improved": int}}
        self._species_stats: dict[int, dict[str, int]] = {}

        # Lamarck-Momentum: store last weight-delta vector and bias it into mutation.
        self.momentum_enabled: bool = False
        self.momentum_prob: float = 0.3   # per-parameter application probability
        self.momentum_decay: float = 0.9  # exponential decay per generation

    def set_budget(self, budget_per_gen: int | None) -> None:
        """Set maximum Lamarck evaluations per generation. None = unlimited."""
        self.budget_per_gen = budget_per_gen
        self._budget_used_this_gen = 0

    def reset_generation_budget(self) -> None:
        """Reset the per-generation evaluation budget counter."""
        self._budget_used_this_gen = 0

    def _consume_budget(self, n_evals: int) -> bool:
        """Record n_evals. Returns True if still within budget (or unlimited)."""
        if self.budget_per_gen is not None and n_evals > self.budget_remaining:
            self._budget_exhausted_count += 1
            return False
        self._budget_used_this_gen += n_evals
        return True

    def affordable_steps(self, genome: Genome, desired: int, *, baseline_known: bool,
                         mode: str | None = None) -> int:
        """Maximum complete optimizer steps within the remaining call quota.

        The explicit pre-evaluation baseline is extra work; a baseline already
        supplied by the runner is not. NES reserves its final acceptance call,
        and CMA-ES never starts an incomplete sample batch.
        """
        remaining = self.budget_remaining
        if desired <= 0 or remaining is None:
            return max(0, desired)
        connections = genome.get_lamarck_connections()
        if not connections and not genome.nodes:
            return 0
        sigma = getattr(genome, 'lamarck_sigma', genome.sigma_global) * self.sigma
        if not (0.0 < sigma < 1e6):
            return 0
        remaining -= int(not baseline_known)
        mode = mode or ("nes" if self.nes_mode else "cma" if self.cma_mode else "hill")
        if mode == "nes":
            available = (remaining - 1) // 2
        elif mode == "cma":
            dim = len(connections) + len(genome.nodes)
            available = remaining // max(1, self.cma_population, 2 * dim)
        else:
            available = remaining
        allowed = max(0, min(desired, available))
        if allowed < desired:
            self._budget_exhausted_count += 1
        return allowed

    def _budgeted_evaluator(self, fitness_fn: Callable[[Genome], float]):
        def evaluate(genome: Genome) -> float:
            if not self._consume_budget(1):
                raise RuntimeError("Lamarck call quota exceeded despite preflight")
            return fitness_fn(genome)
        return evaluate

    @property
    def budget_remaining(self) -> int | None:
        """Remaining evaluations this generation, or None if unlimited."""
        if self.budget_per_gen is None:
            return None
        return max(0, self.budget_per_gen - self._budget_used_this_gen)

    def set_eligible_species(self, species_ids: set[int] | None) -> None:
        """Restrict Lamarck refinement to given species ids. None = all."""
        self._eligible_species_ids = species_ids

    def is_eligible_for_species(self, species_id: int | None) -> bool:
        """Return True if the genome's species is eligible for Lamarck refinement."""
        if self._eligible_species_ids is None:
            return True
        if species_id is None:
            return True  # no species assignment → allow refinement
        return species_id in self._eligible_species_ids

    def record_species_stats(self, species_id: int, n_steps: int, improved: bool) -> None:
        """Update per-species diagnostics."""
        if species_id not in self._species_stats:
            self._species_stats[species_id] = {"applied": 0, "steps": 0, "improved": 0}
        self._species_stats[species_id]["applied"] += 1
        self._species_stats[species_id]["steps"] += n_steps
        if improved:
            self._species_stats[species_id]["improved"] += 1

    @property
    def mode(self) -> str:
        if self.nes_mode:
            prefix = "nes_"
        elif self.sa_mode:
            prefix = "sa_"
        elif self.cma_mode:
            prefix = "cma_es_"
        else:
            prefix = ""
        if self.steps > 0:
            return f"{prefix}explicit"
        if self.max_steps > 0:
            return f"{prefix}adaptive"
        return "off"

    @property
    def optimizer(self) -> str:
        """Selected algorithm, even when refinement is currently disabled."""
        if self.nes_mode:
            return "nes"
        if self.sa_mode:
            return "sa"
        if self.cma_mode:
            return "cma_es"
        return "hill_climbing"

    def set_optimizer(self, mode: str) -> None:
        """Change only the algorithm; preserve scheduling, scale and counters."""
        if mode not in ("hill_climbing", "nes", "sa", "cma_es"):
            raise ValueError(f"Unknown Lamarck optimizer: {mode!r}")
        self.nes_mode = mode == "nes"
        self.sa_mode = mode == "sa"
        self.cma_mode = mode == "cma_es"

    def set_enabled(self, enabled: bool) -> None:
        """Disable both schedules, or use five explicit steps if currently off."""
        if not enabled:
            self.steps = self.max_steps = 0
        elif self.steps <= 0 and self.max_steps <= 0:
            self.set_explicit(5, self.sigma)

    def set_explicit(self, n_steps: int, sigma: float) -> None:
        self.steps = max(0, n_steps)
        self.sigma = sigma
        if n_steps > 0:
            self.max_steps = 0  # explicit overrides adaptive

    def set_adaptive(self, max_steps: int, top_k: float, sigma: float) -> None:
        self.max_steps = max(0, max_steps)
        self.top_k = max(0.0, min(1.0, top_k))
        self.sigma = sigma
        self.steps = 0  # adaptive requires explicit to be off

    def set_nes(
        self,
        k: int = 5,
        sigma: float = 1.0,
        learning_rate: float = 0.01,
        adaptive: bool = False,
    ) -> None:
        """Switch to NES (Natural Evolution Strategies) mode.

        Args:
            k:             Perturbation pairs per refinement call.  Costs 2k+1
                           fitness evaluations per genome.
            sigma:         Noise scale multiplier on genome.lamarck_sigma.
            learning_rate: Step size for the gradient update (default 0.01).
            adaptive:      If True, use adaptive scheduling (like set_lamarck_adaptive)
                           rather than applying to every genome.
        """
        self.nes_mode = True
        self.sa_mode = False   # mutually exclusive
        self.cma_mode = False
        self.nes_lr = float(learning_rate)
        self.sigma = float(sigma)
        if adaptive:
            self.steps = 0
            self.max_steps = max(0, k)
        else:
            self.steps = max(1, k)
            self.max_steps = 0

    def set_sa(
        self,
        k: int = 5,
        sigma: float = 1.0,
        cooling_rate: float = 0.95,
        t0: float | None = None,
        adaptive: bool = False,
    ) -> None:
        """Switch to Simulated Annealing mode.

        Args:
            k:            Steps per refinement call.
            sigma:        Noise scale multiplier on genome.lamarck_sigma.
            cooling_rate: Geometric cooling factor per step (0 < cooling < 1).
                          Default 0.95 gives a gradual temperature decay.
            t0:           Initial temperature.  None → use the effective sigma,
                          which keeps perturbation and temperature on the same scale.
            adaptive:     If True, use adaptive scheduling instead of always-on.
        """
        self.sa_mode = True
        self.nes_mode = False   # mutually exclusive
        self.cma_mode = False
        self.sigma = float(sigma)
        self.sa_cooling = max(0.0, min(1.0, float(cooling_rate)))
        self.sa_t0 = float(t0) if t0 is not None else None
        if adaptive:
            self.steps = 0
            self.max_steps = max(0, k)
        else:
            self.steps = max(1, k)
            self.max_steps = 0

    def set_cma_es(
        self,
        k: int = 3,
        sigma: float = 1.0,
        population: int = 6,
        adaptive: bool = False,
    ) -> None:
        """Switch to a compact full-covariance CMA-ES refinement mode."""
        self.cma_mode = True
        self.nes_mode = False
        self.sa_mode = False
        self.sigma = float(sigma)
        self.cma_population = max(2, int(population))
        if adaptive:
            self.steps = 0
            self.max_steps = max(0, k)
        else:
            self.steps = max(1, k)
            self.max_steps = 0

    def _store_momentum(
        self,
        genome: Genome,
        conns: list,
        nodes: list,
        orig_w: list[float],
        orig_b: list[float],
    ) -> None:
        """Save per-parameter weight deltas as momentum on the genome."""
        if not self.momentum_enabled:
            return
        genome._lamarck_momentum = {
            c.innovation: c.weight - w0 for c, w0 in zip(conns, orig_w)
        }
        genome._lamarck_bias_momentum = [n.bias - b0 for n, b0 in zip(nodes, orig_b)]
        genome._lamarck_momentum_prob = self.momentum_prob
        genome._lamarck_momentum_decay = self.momentum_decay

    def refine(
        self,
        genome: Genome,
        fitness_fn: Callable[[Genome], float],
        baseline_fitness: float | None = None,
        n_steps: int | None = None,
    ) -> float:
        """Hill-climb weights and biases; return best fitness achieved.

        Only weights and biases are touched — topology is unchanged, so the
        compiled forward pass stays valid without rebuilding.
        Each step: perturb → evaluate → keep if better, else revert.

        Args:
            baseline_fitness: known fitness before hill-climbing.
            n_steps: override for the number of attempts; defaults to self.steps.
        """
        steps = self.steps if n_steps is None else n_steps
        if steps <= 0:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        conns = genome.get_lamarck_connections()
        nodes = genome.nodes
        if not conns and not nodes:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        # Use the genome's own Lamarck sigma (evolvable, independent of sigma_global).
        # self.sigma is a global multiplier for runtime override via set_lamarck(sigma=).
        # Fall back to sigma_global for genomes pickled before lamarck_sigma existed.
        genome_sigma = getattr(genome, 'lamarck_sigma', genome.sigma_global)
        sigma = genome_sigma * self.sigma
        if not (0.0 < sigma < 1e6):
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        steps = self.affordable_steps(genome, steps, baseline_known=baseline_fitness is not None, mode="hill")
        if steps <= 0:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)
        fitness_fn = self._budgeted_evaluator(fitness_fn)
        t0 = time.perf_counter()
        orig_w = [c.weight for c in conns]
        orig_b = [n.bias   for n in nodes]
        baseline_f = fitness_fn(genome) if baseline_fitness is None else baseline_fitness
        best_fitness = baseline_f
        n_evals = 0 if baseline_fitness is not None else 1

        for _ in range(steps):
            n_evals += 1
            saved_weights = [c.weight for c in conns]
            saved_biases  = [n.bias   for n in nodes]
            for c in conns:
                c.weight += random.gauss(0.0, sigma)
            genome._sync_groups_from_reps(conns)
            for n in nodes:
                n.bias += random.gauss(0.0, sigma)
            new_fitness = fitness_fn(genome)
            if new_fitness > best_fitness:
                best_fitness = new_fitness
            else:
                for c, w in zip(conns, saved_weights):
                    c.weight = w
                genome._sync_groups_from_reps(conns)
                for n, b in zip(nodes, saved_biases):
                    n.bias = b

        self.time_ms += (time.perf_counter() - t0) * 1000.0
        if best_fitness > baseline_f:
            self.n_improved += 1
        self._store_momentum(genome, conns, nodes, orig_w, orig_b)
        return best_fitness

    def refine_cma_es(
        self,
        genome: Genome,
        fitness_fn: Callable[[Genome], float],
        baseline_fitness: float | None = None,
        n_steps: int | None = None,
    ) -> float:
        """Small full-covariance CMA-ES update over weights and biases."""
        import numpy as np
        steps = self.steps if n_steps is None else n_steps
        if steps <= 0:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        conns = genome.get_lamarck_connections()
        nodes = genome.nodes
        params = conns + nodes
        if not params:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        genome_sigma = getattr(genome, 'lamarck_sigma', genome.sigma_global)
        sigma = genome_sigma * self.sigma
        if not (0.0 < sigma < 1e6):
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        steps = self.affordable_steps(genome, steps, baseline_known=baseline_fitness is not None, mode="cma")
        if steps <= 0:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)
        fitness_fn = self._budgeted_evaluator(fitness_fn)
        t0 = time.perf_counter()
        orig_w = [c.weight for c in conns]
        orig_b = [n.bias for n in nodes]
        mean = np.array(orig_w + orig_b, dtype=np.float64)
        dim = len(mean)
        cov = np.eye(dim, dtype=np.float64) * (sigma ** 2)
        lam = max(self.cma_population, 2 * dim)
        mu = max(1, lam // 2)
        best_fitness = fitness_fn(genome) if baseline_fitness is None else baseline_fitness
        best_vec = mean.copy()

        def write(vec) -> None:
            for c, value in zip(conns, vec[:len(conns)]):
                c.weight = float(value)
            genome._sync_groups_from_reps(conns)
            for n, value in zip(nodes, vec[len(conns):]):
                n.bias = float(value)

        for _ in range(steps):
            candidates = np.random.multivariate_normal(mean, cov, size=lam)
            scored = []
            for vec in candidates:
                write(vec)
                scored.append((fitness_fn(genome), vec))
            scored.sort(key=lambda item: item[0], reverse=True)
            if scored[0][0] > best_fitness:
                best_fitness = scored[0][0]
                best_vec = scored[0][1].copy()
            elites = np.array([vec for _fit, vec in scored[:mu]], dtype=np.float64)
            mean = elites.mean(axis=0)
            centered = elites - mean
            if len(centered) > 1:
                cov = (centered.T @ centered) / (len(centered) - 1)
                cov += np.eye(dim) * 1e-9

        if best_fitness > (baseline_fitness if baseline_fitness is not None else float("-inf")):
            write(best_vec)
        else:
            for c, w in zip(conns, orig_w):
                c.weight = w
            genome._sync_groups_from_reps(conns)
            for n, b in zip(nodes, orig_b):
                n.bias = b

        self.time_ms += (time.perf_counter() - t0) * 1000.0
        self._store_momentum(genome, conns, nodes, orig_w, orig_b)
        return best_fitness

    def refine_nes(
        self,
        genome: Genome,
        fitness_fn: Callable[[Genome], float],
        baseline_fitness: float | None = None,
        n_steps: int | None = None,
    ) -> float:
        """NES gradient update via antithetic perturbations; return best fitness.

        Uses k antithetic pairs (2k fitness evaluations) to estimate a gradient,
        applies one directed step, then accepts if better — otherwise reverts.
        Total cost: 2k+1 evaluations vs. k+1 for hill-climbing at equal steps.

        Args:
            baseline_fitness: known fitness before refinement.
            n_steps: number of perturbation pairs (k); defaults to self.steps.
        """
        k = self.steps if n_steps is None else n_steps
        if k <= 0:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        conns = genome.get_lamarck_connections()
        nodes = genome.nodes
        if not conns and not nodes:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        genome_sigma = getattr(genome, 'lamarck_sigma', genome.sigma_global)
        sigma = genome_sigma * self.sigma
        if not (0.0 < sigma < 1e6):
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        k = self.affordable_steps(genome, k, baseline_known=baseline_fitness is not None, mode="nes")
        if k <= 0:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)
        fitness_fn = self._budgeted_evaluator(fitness_fn)
        t0 = time.perf_counter()
        baseline = fitness_fn(genome) if baseline_fitness is None else baseline_fitness

        orig_w = [c.weight for c in conns]
        orig_b = [n.bias   for n in nodes]
        d, d_b = len(orig_w), len(orig_b)

        grad_w = [0.0] * d
        grad_b = [0.0] * d_b

        for _ in range(k):
            noise_w = [random.gauss(0.0, 1.0) for _ in range(d)]
            noise_b = [random.gauss(0.0, 1.0) for _ in range(d_b)]

            # Positive perturbation
            for i, c in enumerate(conns):
                c.weight = orig_w[i] + sigma * noise_w[i]
            genome._sync_groups_from_reps(conns)
            for i, n in enumerate(nodes):
                n.bias = orig_b[i] + sigma * noise_b[i]
            f_plus = fitness_fn(genome)

            # Negative perturbation (antithetic for variance reduction)
            for i, c in enumerate(conns):
                c.weight = orig_w[i] - sigma * noise_w[i]
            genome._sync_groups_from_reps(conns)
            for i, n in enumerate(nodes):
                n.bias = orig_b[i] - sigma * noise_b[i]
            f_minus = fitness_fn(genome)

            # Antithetic gradient estimate: (f+ - f-) / 2 * noise
            diff = (f_plus - f_minus) * 0.5
            for i in range(d):
                grad_w[i] += diff * noise_w[i]
            for i in range(d_b):
                grad_b[i] += diff * noise_b[i]

        # Normalised gradient step: theta += lr * g / (k * sigma)
        scale = self.nes_lr / (k * sigma)
        for i, c in enumerate(conns):
            c.weight = orig_w[i] + scale * grad_w[i]
        genome._sync_groups_from_reps(conns)
        for i, n in enumerate(nodes):
            n.bias = orig_b[i] + scale * grad_b[i]

        new_fitness = fitness_fn(genome)
        if new_fitness > baseline:
            best_fitness = new_fitness
        else:
            for i, c in enumerate(conns):
                c.weight = orig_w[i]
            genome._sync_groups_from_reps(conns)
            for i, n in enumerate(nodes):
                n.bias = orig_b[i]
            best_fitness = baseline

        self.time_ms += (time.perf_counter() - t0) * 1000.0
        self._store_momentum(genome, conns, nodes, orig_w, orig_b)
        return best_fitness

    def refine_sa(
        self,
        genome: Genome,
        fitness_fn: Callable[[Genome], float],
        baseline_fitness: float | None = None,
        n_steps: int | None = None,
    ) -> float:
        """Simulated Annealing over weights and biases; return best fitness seen.

        Uses a geometric cooling schedule: T_k = T0 * cooling^k.  Worse moves
        are accepted with probability exp(Δf / T_k).  The best fitness seen
        across the chain is returned even if the walk ends at a worse point.

        Args:
            baseline_fitness: known fitness before SA.
            n_steps: number of SA steps; defaults to self.steps.
        """
        import math
        steps = self.steps if n_steps is None else n_steps
        if steps <= 0:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        conns = genome.get_lamarck_connections()
        nodes = genome.nodes
        if not conns and not nodes:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        genome_sigma = getattr(genome, 'lamarck_sigma', genome.sigma_global)
        sigma = genome_sigma * self.sigma
        if not (0.0 < sigma < 1e6):
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)

        steps = self.affordable_steps(genome, steps, baseline_known=baseline_fitness is not None, mode="hill")
        if steps <= 0:
            return baseline_fitness if baseline_fitness is not None else fitness_fn(genome)
        fitness_fn = self._budgeted_evaluator(fitness_fn)
        t0 = time.perf_counter()
        orig_w = [c.weight for c in conns]
        orig_b = [n.bias   for n in nodes]
        current_fitness = fitness_fn(genome) if baseline_fitness is None else baseline_fitness
        best_fitness = current_fitness
        T = self.sa_t0 if self.sa_t0 is not None else sigma
        cooling = self.sa_cooling

        for k in range(steps):
            saved_w = [c.weight for c in conns]
            saved_b = [n.bias   for n in nodes]
            for c in conns:
                c.weight += random.gauss(0.0, sigma)
            genome._sync_groups_from_reps(conns)
            for n in nodes:
                n.bias += random.gauss(0.0, sigma)
            new_fitness = fitness_fn(genome)
            T_k = T * (cooling ** k)
            delta = new_fitness - current_fitness
            if delta > 0.0 or (T_k > 0.0 and random.random() < math.exp(delta / T_k)):
                current_fitness = new_fitness
                if new_fitness > best_fitness:
                    best_fitness = new_fitness
            else:
                for c, w in zip(conns, saved_w):
                    c.weight = w
                genome._sync_groups_from_reps(conns)
                for n, b in zip(nodes, saved_b):
                    n.bias = b

        self.time_ms += (time.perf_counter() - t0) * 1000.0
        self._store_momentum(genome, conns, nodes, orig_w, orig_b)
        return best_fitness

    def adaptive_steps(
        self,
        genome: Genome,
        fitness: float,
        population: Population,
    ) -> int:
        """Compute Lamarck steps based on species/population stagnation + top-K gate.

        Uses genome's own species stagnation when available, falling back to
        the global population stagnation.

        Returns 0 if adaptive mode is off or conditions aren't met.
        """
        if self.max_steps <= 0 or population is None:
            return 0

        sp = population.get_species_for_genome(genome)
        if sp is not None and sp.stagnation_count > 0:
            stag_count = sp.stagnation_count
            stag_threshold = population.stagnation_threshold
        else:
            stag_count = population.stagnation_count
            stag_threshold = max(1, population.stagnation_threshold)

        stag_frac = min(1.0, stag_count / max(1, stag_threshold))
        n_steps = round(stag_frac * self.max_steps)
        if n_steps <= 0:
            return 0

        evaluated = population._evaluated
        if evaluated and self.top_k < 1.0:
            k = max(1, int(len(evaluated) * self.top_k))
            threshold = sorted(
                [g.fitness for g in evaluated], reverse=True
            )[min(k - 1, len(evaluated) - 1)]
            if fitness < threshold:
                self.n_blocked_top_k += 1
                if stag_frac >= 1.0 and self.n_blocked_top_k in (100, 1000, 10_000):
                    from yane.util.logger import log_warning
                    log_warning(
                        "Lamarck blocked %d× by top-k gate despite full stagnation "
                        "(fitness=%.4f < pool-threshold=%.4f, top_k=%.2f). "
                        "Consider n_evaluations>1 or lamarck_top_k=1.0 for noisy environments.",
                        self.n_blocked_top_k, fitness, threshold, self.top_k,
                    )
                return 0

        return n_steps
