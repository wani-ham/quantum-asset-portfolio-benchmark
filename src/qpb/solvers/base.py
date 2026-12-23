"""Common result type for every solver, classical or quantum.

Every solver returns a set of sampled bitstrings with counts: shots for quantum
solvers, independent restarts for annealers, a single sample for deterministic ones.
Bit order follows qpb.problem: x[i] is asset i of the instance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SampleSet:
    bitstrings: np.ndarray   # (k, n) unique rows, int8
    counts: np.ndarray       # (k,) how often each row was sampled

    @classmethod
    def from_samples(cls, samples: np.ndarray) -> SampleSet:
        samples = np.atleast_2d(np.asarray(samples, dtype=np.int8))
        uniq, counts = np.unique(samples, axis=0, return_counts=True)
        return cls(bitstrings=uniq, counts=counts)

    @property
    def total(self) -> int:
        return int(self.counts.sum())

    @property
    def probabilities(self) -> np.ndarray:
        return self.counts / self.counts.sum()


@dataclass
class SolverResult:
    solver: str
    instance: str
    samples: SampleSet
    runtime_s: float
    params: dict = field(default_factory=dict)
