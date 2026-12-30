"""Bounded, opt-in observation sampling during scalar fitness profiling.

The caller scopes collection to its current genome's evaluator. Samples are
plain numeric copies, kept only in the sampler, never in the genome or profile.
A private reservoir RNG makes sampling independent of training randomness.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
import random

import numpy as np

# One invocation context; nested profiling restores the previous scope.
# Closing the scope clears references even in a copied async context.
class _CaptureScope:
    def __init__(self, genome, sampler):
        self.genome = genome
        self.sampler = sampler

    def close(self):
        self.genome = None
        self.sampler = None


_active_capture: ContextVar[_CaptureScope | None] = ContextVar(
    "yane_observation_capture", default=None
)


class ObservationSampler:
    """Private reservoir over observed input rows, bounded by rows and width.

    Invalid sampled rows occupy an empty reservoir slot. This keeps uniform
    sampling over the offered rows, while excluding malformed/nonfinite rows
    from the usable panel. Counts are descriptive, not an estimate of rank.
    """

    CAPACITY = 10
    MAX_WIDTH = 4096

    def __init__(self, width: int) -> None:
        self.width = width
        self.rows_seen = 0
        self._rows: list[tuple[float, ...] | None] = []
        self._rng = random.Random(0x79414E45)

    @property
    def _supported_width(self) -> bool:
        return 0 < self.width <= self.MAX_WIDTH

    def _copy_row(self, row) -> tuple[float, ...] | None:
        try:
            if len(row) != self.width:
                return None
            # Avoid invoking arbitrary user-defined numeric conversions a
            # second time merely for diagnostics. ndarray rows are already
            # numeric in forward_batch; ordinary forward uses scalar lists.
            if not all(type(x) in (float, int, bool) or
                       isinstance(x, (np.floating, np.integer, np.bool_)) for x in row):
                return None
            values = tuple(float(x) for x in row)
            return values if all(math.isfinite(x) for x in values) else None
        except (TypeError, ValueError, OverflowError):
            return None

    def offer(self, row) -> None:
        self.rows_seen += 1
        if not self._supported_width:
            return
        slot = (self.rows_seen - 1 if self.rows_seen <= self.CAPACITY
                else self._rng.randrange(self.rows_seen))
        if slot >= self.CAPACITY:
            return
        value = self._copy_row(row)
        if slot < len(self._rows):
            self._rows[slot] = value
        else:
            self._rows.append(value)

    def offer_batch(self, rows) -> None:
        """Merge a numeric batch in O(capacity) sampled rows, not O(batch)."""
        n = len(rows)
        if n == 0:
            return
        before = self.rows_seen
        self.rows_seen += n
        if not self._supported_width:
            return
        indices = self._rng.sample(range(self.rows_seen), min(self.CAPACITY, self.rows_seen))
        old_count = sum(i < before for i in indices)
        # The existing reservoir is a uniform sample of old positions;
        # choosing a random subset of it yields uniform retained positions.
        retained = iter(self._rng.sample(self._rows, old_count))
        self._rows = [next(retained) if i < before else self._copy_row(rows[i - before])
                      for i in indices]

    def panel(self) -> tuple[tuple[float, ...], ...]:
        """Return immutable usable copies for in-process experimentation."""
        return tuple(row for row in self._rows if row is not None)

    def summary(self) -> dict:
        panel = self.panel()
        varying = sum(any(row[i] != panel[0][i] for row in panel[1:])
                      for i in range(self.width)) if panel else 0
        return {"input_width": self.width, "rows_seen": self.rows_seen,
                "sampled_rows": len(panel), "unique_sampled_rows": len(set(panel)),
                "varying_sampled_dimensions": varying,
                "capacity": self.CAPACITY, "width_supported": self._supported_width}

    @contextmanager
    def capture_on(self, genome):
        scope = _CaptureScope(genome, self)
        token = _active_capture.set(scope)
        try:
            yield
        finally:
            scope.close()
            _active_capture.reset(token)
