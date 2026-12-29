"""Compose a cached source model and explicit instrument score adapters."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from simularity.inference import DataScore, DatasetIdentity, FitProblem, InvalidModelError
from simularity.render_cache import RenderCache


@dataclass(frozen=True)
class InstrumentAdapter:
    dataset: DatasetIdentity
    render_cache: RenderCache
    score: Callable


class ForwardObjective:
    """Share identical physical renders across datasets and nuisance trials.

    A dataset-specific cache may differ in frequency or any other numerical
    setting. Instrument adapters receive the rendered arrays and full
    parameter dictionary, but only render-role parameters reach the renderer.
    """
    def __init__(self, adapters):
        self.adapters=tuple(adapters)
        if not self.adapters:
            raise ValueError("at least one instrument adapter required")
        first=self.adapters[0].render_cache
        if any(a.render_cache.model!=first.model or a.render_cache.parameters!=first.parameters
               for a in self.adapters):
            raise ValueError("all adapters must share the declared model and parameter contract")

    def __call__(self,values):
        total=0.
        diagnostics=[]
        for adapter in self.adapters:
            arrays,cache=adapter.render_cache.get(values)
            result=adapter.score(arrays,dict(values))
            nll=float(result.nll)
            if not math.isfinite(nll):
                raise InvalidModelError(f"{adapter.dataset.name}: nonfinite instrument score")
            total+=nll
            diagnostics.append({"dataset":adapter.dataset.sha256,"data_nll":nll,
                                "render":cache,"diagnostics":result.diagnostics})
        return DataScore(total,{"observations":diagnostics})

    def training_problem(self, configuration):
        first=self.adapters[0].render_cache
        return FitProblem(first.parameters,first.model,[a.dataset for a in self.adapters],
                          {"experiment":configuration,"render_configurations":
                            {a.dataset.sha256:a.render_cache.configuration for a in self.adapters}},
                          self)
