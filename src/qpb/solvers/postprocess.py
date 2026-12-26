"""Classical post-processing of sampled bitstrings."""
from __future__ import annotations

import numpy as np

from qpb.problem import Instance
from qpb.solvers.base import SampleSet


def repair(samples: SampleSet, inst: Instance) -> SampleSet:
    """Make every sample hold exactly B assets, greedily: while too many, drop
    the asset whose removal raises f the most; while too few, add the asset that
    raises f the most. Counts are kept, so duplicates can merge."""
    rows = []
    for x, c in zip(samples.bitstrings, samples.counts):
        x = x.astype(np.int8).copy()
        while x.sum() > inst.budget:
            held = np.flatnonzero(x)
            trial = np.tile(x, (len(held), 1))
            trial[np.arange(len(held)), held] = 0
            x = trial[np.argmax(inst.objective(trial))]
        while x.sum() < inst.budget:
            free = np.flatnonzero(x == 0)
            trial = np.tile(x, (len(free), 1))
            trial[np.arange(len(free)), free] = 1
            x = trial[np.argmax(inst.objective(trial))]
        rows.extend([x] * int(c))
    return SampleSet.from_samples(np.array(rows))
