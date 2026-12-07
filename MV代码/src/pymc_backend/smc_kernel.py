"""Diagnostics around PyMC's native IMH kernel."""
from time import perf_counter

import numpy as np
from pymc.smc import IMH


class RecordedIMH(IMH):
    """Keep PyMC's mutation and evidence update and emit the initial support fraction."""

    stats_dtypes_shapes = {**IMH.stats_dtypes_shapes, "initial_support_fraction": (float, [])}

    def __init__(self,*args,deadline=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.deadline = deadline

    def initialize(self,start,rng):
        super().initialize(start,rng)
        self.initial_support_fraction = float(np.isfinite(self.likelihood_logp).mean())
        if not self.initial_support_fraction:
            raise ValueError("No initial prior particle has finite likelihood")

    def update_beta_and_weights(self):
        if self.deadline is not None and perf_counter() > self.deadline:
            raise TimeoutError("SMC target exceeded its stage time limit")
        previous = self.beta
        super().update_beta_and_weights()
        if self.beta <= previous or not np.isfinite(self.log_marginal_likelihood):
            raise ValueError("SMC temperature failed to advance with finite log evidence")

    def sample_stats(self):
        return dict(super().sample_stats(),initial_support_fraction=self.initial_support_fraction)
