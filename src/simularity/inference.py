"""Bounded, auditable, instrument-independent forward-model fitting.

This is orchestration, not a physics solver. Model and instrument adapters
supply a data-only negative log likelihood. Priors are separate; profile
outputs are objective slices, not automatic posterior confidence claims.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Callable, Literal, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize


def canonical_json(value) -> str:
    """Finite, deterministic JSON for experiment identities and output."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Parameter:
    name: str
    unit: str
    lower: float
    upper: float
    role: Literal["render", "observation"] = "render"
    transform: Literal["linear", "log"] = "linear"
    prior: Literal["uniform", "log_uniform", "normal"] = "uniform"
    mean: float | None = None
    sigma: float | None = None

    def __post_init__(self):
        if (not self.name or not self.unit or not math.isfinite(self.lower)
                or not math.isfinite(self.upper) or self.upper <= self.lower
                or self.role not in ("render","observation")
                or self.transform not in ("linear","log")
                or self.prior not in ("uniform","log_uniform","normal")):
            raise ValueError("invalid named parameter, unit, bounds, role, transform or prior")
        if (self.transform=="log" or self.prior=="log_uniform") and self.lower<=0:
            raise ValueError("log parameter requires positive lower bound")
        if self.prior=="normal":
            if (self.mean is None or self.sigma is None or not math.isfinite(self.mean)
                    or not math.isfinite(self.sigma) or self.sigma<=0):
                raise ValueError("normal prior requires finite mean and positive sigma")
        elif self.mean is not None or self.sigma is not None:
            raise ValueError("mean/sigma apply only to a normal prior")

    def encode(self,value):
        value=float(value)
        if not math.isfinite(value) or not self.lower<=value<=self.upper:
            raise ValueError(f"{self.name}: outside declared bounds")
        if self.transform=="log":
            return (math.log(value)-math.log(self.lower))/(math.log(self.upper)-math.log(self.lower))
        return (value-self.lower)/(self.upper-self.lower)

    def decode(self,coordinate):
        x=float(coordinate)
        if not math.isfinite(x) or not 0<=x<=1:
            raise ValueError(f"{self.name}: normalized coordinate outside [0,1]")
        if x==0: return self.lower
        if x==1: return self.upper
        if self.transform=="log":
            return math.exp(math.log(self.lower)+x*(math.log(self.upper)-math.log(self.lower)))
        return self.lower+x*(self.upper-self.lower)

    def prior_nll(self,value):
        self.encode(value)
        if self.prior=="normal":
            return .5*((value-self.mean)/self.sigma)**2
        if self.prior=="log_uniform":
            return math.log(value)
        return 0.


@dataclass(frozen=True)
class DatasetIdentity:
    name: str
    sha256: str
    role: Literal["train","validation","heldout","external"]
    instrument: str

    def __post_init__(self):
        if (not self.name or not self.instrument or self.role not in
                ("train","validation","heldout","external") or not _is_sha(self.sha256,64)):
            raise ValueError("dataset requires a named role, instrument and SHA-256")


def _is_sha(text,length):
    return isinstance(text,str) and len(text)==length and all(c in "0123456789abcdef" for c in text)


@dataclass(frozen=True)
class ModelIdentity:
    name: str
    revision: str
    engine_revision: str

    def __post_init__(self):
        if (not self.name or not _is_sha(self.revision,40)
                or not (_is_sha(self.engine_revision,40) or self.engine_revision=="none")):
            raise ValueError("model and native engine identities require immutable full revisions")


class InvalidModelError(Exception):
    """Explicitly rejected physical/domain/numerical evaluation, not a software bug."""


@dataclass(frozen=True)
class DataScore:
    nll: float
    diagnostics: Mapping | None = None


@dataclass(frozen=True)
class Trial:
    parameters: Mapping[str,float]
    valid: bool
    data_nll: float | None
    prior_nll: float | None
    objective: float | None
    elapsed_seconds: float
    diagnostics: Mapping | None = None
    reason: str | None = None


class FitProblem:
    """Frozen training problem and exact-coordinate memoization.

    A training-only constructor prevents an accidental optimization against
    validation/held-out products. Explicit final prediction belongs to a
    separate evaluator, not this optimizer.
    """
    def __init__(self, parameters: Sequence[Parameter], model: ModelIdentity,
                 datasets: Sequence[DatasetIdentity], configuration: Mapping,
                 objective: Callable[[Mapping[str,float]],DataScore]):
        self.parameters=tuple(parameters)
        self.model=model
        self.datasets=tuple(datasets)
        if (not self.parameters or len({p.name for p in self.parameters})!=len(self.parameters)
                or not self.datasets or any(d.role!="train" for d in self.datasets)
                or len({d.sha256 for d in self.datasets})!=len(self.datasets)):
            raise ValueError("unique named parameters and distinct training-only datasets required")
        self._configuration_json=canonical_json(configuration)
        self._objective_function=objective
        self.trials: list[Trial]=[]
        self._memo: dict[tuple[float,...],Trial]={}

    @property
    def configuration(self):
        return json.loads(self._configuration_json)

    @property
    def manifest(self):
        return {"parameters":[asdict(p) for p in self.parameters],
                "model":asdict(self.model),"datasets":[asdict(d) for d in self.datasets],
                "configuration":json.loads(canonical_json(self.configuration))}

    def encode(self,values):
        if set(values)!={p.name for p in self.parameters}:
            raise ValueError("parameter values must exactly match declared names")
        return np.array([p.encode(values[p.name]) for p in self.parameters])

    def decode(self,coordinates):
        x=np.asarray(coordinates,float)
        if x.shape!=(len(self.parameters),):
            raise ValueError("one normalized coordinate per parameter required")
        return {p.name:p.decode(v) for p,v in zip(self.parameters,x)}

    def physical_trial(self,values):
        return self.evaluate(self.encode(values))

    def evaluate(self,coordinates):
        x=np.asarray(coordinates,float)
        values=self.decode(x)
        key=tuple(float(v) for v in x)
        if key in self._memo:
            return self._memo[key]
        start=time.perf_counter()
        prior=sum(p.prior_nll(values[p.name]) for p in self.parameters)
        try:
            score=self._objective_function(dict(values))
            nll=float(score.nll)
            if not math.isfinite(nll) or not math.isfinite(nll+prior):
                raise InvalidModelError("nonfinite data score or total objective")
            diagnostics=None if score.diagnostics is None else json.loads(canonical_json(score.diagnostics))
            trial=Trial(values,True,nll,prior,nll+prior,time.perf_counter()-start,diagnostics)
        except InvalidModelError as exc:
            trial=Trial(values,False,None,None,None,time.perf_counter()-start,reason=str(exc))
        self.trials.append(trial)
        self._memo[key]=trial
        return trial

    def _cost(self,x):
        trial=self.evaluate(x)
        return trial.objective if trial.valid else np.inf

    def report(self):
        return {"manifest":self.manifest,"manifest_sha256":digest(self.manifest),
                "trials":[asdict(t) for t in self.trials]}


def _optimize(problem, initial, *, fixed=None, max_evaluations=200, method="Powell"):
    if max_evaluations<1 or method not in ("Powell","L-BFGS-B"):
        raise ValueError("supported optimizer and positive evaluation work limit required")
    fixed=dict(fixed or {})
    start=problem.encode(initial)
    names=[p.name for p in problem.parameters]
    fixed_indices={names.index(name):problem.parameters[names.index(name)].encode(v)
                   for name,v in fixed.items()}
    free=[i for i in range(len(names)) if i not in fixed_indices]
    for i,v in fixed_indices.items():
        start[i]=v

    def expand(free_coords):
        x=start.copy()
        x[free]=free_coords
        return x

    first=problem.evaluate(start)
    if not free:
        return {"success":first.valid,"message":"all parameters fixed","evaluations":1,
                "trial":asdict(first)}
    if not first.valid:
        return {"success":False,"message":"invalid starting point: "+(first.reason or "unknown"),
                "evaluations":1,"trial":asdict(first)}
    # Keep the best actually evaluated finite point even if the optimizer
    # stops at the boundary or returns a worse/nonfinite last iterate.
    best=first if first.valid else None
    calls=1

    class BudgetExhausted(Exception):
        pass

    class InvalidProposal(Exception):
        pass

    def cost(x):
        nonlocal best,calls
        if calls>=max_evaluations:
            raise BudgetExhausted
        calls+=1
        if not np.all(np.isfinite(x)) or np.any(x<0) or np.any(x>1):
            raise InvalidProposal
        t=problem.evaluate(expand(x))
        if t.valid and (best is None or t.objective<best.objective):
            best=t
        return t.objective if t.valid else np.inf

    if method=="Powell":
        options={"maxfev":max_evaluations,"xtol":1e-5,"ftol":1e-8}
    else:
        options={"maxfun":max_evaluations,"maxiter":max_evaluations,"ftol":1e-10,"eps":1e-6}
    try:
        result=minimize(cost,start[free],method=method,bounds=[(0.,1.)]*len(free),options=options)
        success=bool(result.success and best is not None)
        message=str(result.message)
    except BudgetExhausted:
        success=False
        message="strict evaluation budget exhausted"
    except InvalidProposal:
        success=False
        message="optimizer proposed nonfinite or out-of-bounds coordinates"
    return {"success":success,
            "message":message,"evaluations":calls,
            "trial":asdict(best) if best is not None else None}


def fit_multistart(problem: FitProblem, starts: Sequence[Mapping[str,float]], *,
                   seed: int, random_starts: int=0, max_evaluations: int=200,
                   method="Powell", fixed: Mapping[str,float] | None=None):
    """Explicit and seeded random starts with optional fixed physical coordinates."""
    if not isinstance(random_starts,int) or random_starts<0:
        raise ValueError("random starts must be nonnegative")
    rng=np.random.default_rng(seed)
    plans=[dict(x) for x in starts]
    plans.extend(problem.decode(rng.random(len(problem.parameters))) for _ in range(random_starts))
    if not plans:
        raise ValueError("at least one starting point required")
    # Validate all inputs before any costly evaluation.
    for p in plans: problem.encode(p)
    fixed=dict(fixed or {})
    for name,value in fixed.items():
        parameter=next((p for p in problem.parameters if p.name==name),None)
        if parameter is None: raise ValueError("unknown fixed parameter")
        parameter.encode(value)
    started=time.perf_counter()
    attempts=[{"start":{**p,**fixed},**_optimize(problem,p,fixed=fixed,max_evaluations=max_evaluations,method=method)}
              for p in plans]
    admitted=[i for i,a in enumerate(attempts) if a["trial"] is not None and a["trial"]["valid"]]
    best=min(admitted,key=lambda i:attempts[i]["trial"]["objective"]) if admitted else None
    return {"seed":seed,"method":method,"max_evaluations_per_start":max_evaluations,
            "attempts":attempts,"best_index":best,"fixed":fixed,"wall_seconds":time.perf_counter()-started,
            **problem.report()}


def profile_objective(problem: FitProblem, *, name: str, grid: Sequence[float],
                      best_parameters: Mapping[str,float], max_evaluations=200,
                      method="Powell"):
    """Reoptimize all other parameters at each frozen physical grid point.

    Outputs separate data and prior contributions. Delta is relative to the
    supplied best, can be negative if a better minimum is found, and is
    not clipped or automatically labelled as a confidence interval.
    """
    parameter=next((p for p in problem.parameters if p.name==name),None)
    if parameter is None: raise ValueError("unknown profile parameter")
    coordinates=[float(x) for x in grid]
    if not coordinates or len(set(coordinates))!=len(coordinates):
        raise ValueError("nonempty unique profile grid required")
    for value in coordinates: parameter.encode(value)
    base=problem.physical_trial(best_parameters)
    if not base.valid: raise ValueError("profile requires a valid reference fit")
    rows=[]
    for value in coordinates:
        attempt=_optimize(problem,best_parameters,fixed={name:value},
                          max_evaluations=max_evaluations,method=method)
        rows.append({"value":value,**attempt,"delta_objective":
                    None if attempt["trial"] is None or not attempt["trial"]["valid"]
                    else attempt["trial"]["objective"]-base.objective})
    return {"parameter":name,"unit":parameter.unit,"reference":asdict(base),"points":rows,
            "method":method,"max_evaluations_per_point":max_evaluations,
            "manifest_sha256":digest(problem.manifest)}


def evaluate_grid(problem: FitProblem, candidates: Sequence[Mapping[str,float]]):
    """Coarse fixed physical grid, retaining all failures and objective components."""
    for values in candidates: problem.encode(values)
    return [asdict(problem.physical_trial(values)) for values in candidates]


def write_report(path, report):
    """Write an immutable finite JSON report; never silently replace an old experiment."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    encoded=json.dumps(report,indent=2,allow_nan=False)+"\n"
    with path.open("x",encoding="utf-8") as f:
        f.write(encoded)



def refinement_check(coarse: FitProblem, fine: FitProblem, candidates, *, max_objective_delta):
    """Evaluate identical candidate parameters on separately frozen numerics.

    Caller predeclares an acceptable objective error relative to the intended
    model-discrimination scale. This reports all failed/invalid comparisons
    and rank changes; it never changes resolution, tolerance or fit values.
    """
    if (coarse.parameters!=fine.parameters or coarse.model!=fine.model
            or coarse.datasets!=fine.datasets or coarse.configuration==fine.configuration
            or not math.isfinite(max_objective_delta) or max_objective_delta<=0):
        raise ValueError("matched model/data/parameters and distinct configurations required")
    candidates=list(candidates)
    if not candidates:
        raise ValueError("at least one refinement candidate required")
    for point in candidates:
        coarse.encode(point)
        fine.encode(point)
    rows=[]
    for point in candidates:
        a,b=coarse.physical_trial(point),fine.physical_trial(point)
        change=b.objective-a.objective if a.valid and b.valid else None
        rows.append({"coarse":asdict(a),"fine":asdict(b),"objective_delta":change,
                     "passed":change is not None and abs(change)<=max_objective_delta})
    def ranking(field):
        return sorted((i for i,row in enumerate(rows) if row[field]["valid"]),
                      key=lambda i:rows[i][field]["objective"])
    return {"coarse_manifest_sha256":digest(coarse.manifest),
            "fine_manifest_sha256":digest(fine.manifest),
            "max_objective_delta":max_objective_delta,"rows":rows,
            "passed":all(r["passed"] for r in rows),
            "coarse_ranking":ranking("coarse"),"fine_ranking":ranking("fine")}
