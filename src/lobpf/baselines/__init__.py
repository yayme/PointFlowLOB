"""Hand-written baselines, built before the model so the table exists first.

All three share one mark law -- kind, mid move and size drawn i.i.d. from the training
marginals -- so the only thing that varies across them is the law of time. Read the
results table columns accordingly.
"""
from .base import Baseline, Sample, categorical_nll, discrete_nll, empirical_pmf_nll
from .hawkes import HawkesBaseline
from .poisson import PoissonBaseline
from .shuffle import ShuffleBaseline

BASELINES = {
    "shuffle": ShuffleBaseline,
    "poisson": PoissonBaseline,
    "hawkes": HawkesBaseline,
}

__all__ = [
    "Baseline", "Sample", "BASELINES",
    "ShuffleBaseline", "PoissonBaseline", "HawkesBaseline",
    "discrete_nll", "empirical_pmf_nll", "categorical_nll",
]
