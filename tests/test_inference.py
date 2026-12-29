"""Controlled inference, profile and cache tests with independent truth."""
import math

import numpy as np
import pytest

from simularity.inference import (
    DataScore, DatasetIdentity, FitProblem, InvalidModelError, ModelIdentity, Parameter,
    evaluate_grid, fit_multistart, profile_objective, write_report,
)
from simularity.forward_model import ForwardObjective, InstrumentAdapter
from simularity.render_cache import RenderCache

MODEL=ModelIdentity("synthetic","a"*40,"none")
TRAIN=DatasetIdentity("training","b"*64,"train","synthetic")


def test_parameter_units_bounds_and_log_prior_measure():
    p=Parameter("density","cm^-3",1.,100.,transform="log",prior="log_uniform")
    v=p.decode(.5)
    assert v==pytest.approx(10.)
    assert p.encode(v)==pytest.approx(.5)
    assert p.prior_nll(v)==pytest.approx(math.log(10))
    with pytest.raises(ValueError): p.decode(1.1)
    with pytest.raises(ValueError): Parameter("x","1",0.,1.,prior="log_uniform")
    with pytest.raises(ValueError): Parameter("x","1",0.,1.,prior="normal",sigma=0.)


def test_fit_and_profile_against_independent_regression(tmp_path):
    rng=np.random.default_rng(734)
    x=np.linspace(-2,3,36)
    y=2.3*x-.7+rng.normal(scale=.1,size=x.size)
    design=np.column_stack((x,np.ones(x.size)))
    expected=np.linalg.lstsq(design,y,rcond=None)[0]
    covariance=.1**2*np.linalg.inv(design.T@design)
    parameters=(Parameter("slope","1",-5.,5.),Parameter("offset","Jy",-3.,3.,"observation"))
    def objective(p):
        r=(y-p["slope"]*x-p["offset"])/.1
        return DataScore(.5*float(r@r),{"residual_rms":float(np.sqrt(np.mean(r*r)))})
    problem=FitProblem(parameters,MODEL,[TRAIN],{"noise":.1},objective)
    result=fit_multistart(problem,[{"slope":0.,"offset":0.}],seed=9,random_starts=1,
                          max_evaluations=180)
    best=result["attempts"][result["best_index"]]
    assert best["success"]
    fitted=best["trial"]["parameters"]
    assert list(fitted.values())==pytest.approx(expected,abs=1e-5)
    grid=expected[0]+np.array([-2.,-1.,0.,1.,2.])*np.sqrt(covariance[0,0])
    profile=profile_objective(problem,name="slope",grid=grid,best_parameters=fitted,max_evaluations=100)
    assert [p["delta_objective"] for p in profile["points"]]==pytest.approx([2,.5,0,.5,2],abs=2e-7)
    write_report(tmp_path/"experiment.json",{"fit":result,"profile":profile})
    with pytest.raises(FileExistsError): write_report(tmp_path/"experiment.json",result)


def test_gaussian_profile_coverage_on_seeded_noise_trials():
    # Regular one-parameter Gaussian has exactly known likelihood-ratio
    # distribution, providing an independent coverage control, not an
    # assumed confidence interpretation for actual astrophysical data.
    rng=np.random.default_rng(4382)
    parameter=(Parameter("signal","Jy",-5.,5.),)
    covered=0
    for k in range(128):
        y=1.25+rng.normal(0,.2,12)
        def obj(p): return DataScore(float(.5*np.sum(((y-p["signal"])/.2)**2)))
        problem=FitProblem(parameter,MODEL,[TRAIN],{"trial":k},obj)
        result=fit_multistart(problem,[{"signal":0.}],seed=k,max_evaluations=60)
        fit=result["attempts"][result["best_index"]]["trial"]
        assert fit["parameters"]["signal"]==pytest.approx(y.mean(),abs=1e-6)
        profile=profile_objective(problem,name="signal",grid=[1.25],
                                  best_parameters=fit["parameters"])
        delta=profile["points"][0]["delta_objective"]
        assert delta==pytest.approx(.5*12*((y.mean()-1.25)/.2)**2,abs=1e-8)
        covered+=delta<=1.920729410347062
    assert 112<=covered<=127


def test_degeneracy_profile_and_misspecification():
    parameters=(Parameter("a","1",-3.,3.),Parameter("b","1",-3.,3.))
    def obj(p): return DataScore(50*(p["a"]+p["b"]-1.)**2)
    problem=FitProblem(parameters,MODEL,[TRAIN],{},obj)
    best={"a":0.,"b":1.}
    profile=profile_objective(problem,name="a",grid=[-1.,0.,1.,2.],best_parameters=best)
    assert max(abs(p["delta_objective"]) for p in profile["points"])<1e-8
    # Deliberate constant-model misspecification against a known slope.
    x=np.arange(10)
    wrong=FitProblem((Parameter("constant","Jy",-20.,20.),),MODEL,[TRAIN],{},
                      lambda p:DataScore(.5*float(np.sum((2*x-p["constant"])**2))))
    result=fit_multistart(wrong,[{"constant":0.}],seed=8,max_evaluations=80)
    assert result["attempts"][result["best_index"]]["trial"]["data_nll"]==pytest.approx(165.)


def test_invalid_evaluation_budget_and_split_gate():
    p=(Parameter("a","1",0.,2.),)
    with pytest.raises(ValueError,match="training-only"):
        FitProblem(p,MODEL,[DatasetIdentity("hold","e"*64,"heldout","synthetic")],{},
                   lambda _:DataScore(0.))
    def obj(x):
        if x["a"]<.5: raise InvalidModelError("domain")
        return DataScore((x["a"]-1.)**2)
    problem=FitProblem(p,MODEL,[TRAIN],{},obj)
    trials=evaluate_grid(problem,[{"a":0.},{"a":1.}])
    assert not trials[0]["valid"] and trials[0]["reason"]=="domain"
    assert trials[1]["valid"] and trials[1]["objective"]==0.
    result=fit_multistart(problem,[{"a":.75}],seed=0,max_evaluations=2)
    assert result["attempts"][0]["evaluations"]<=2
    assert not result["attempts"][0]["success"]
    broken=FitProblem(p,MODEL,[TRAIN],{},lambda _: (_ for _ in ()).throw(RuntimeError("bug")))
    with pytest.raises(RuntimeError,match="bug"): broken.physical_trial({"a":1.})


def test_cache_nuisance_reuse_revision_and_corruption(tmp_path):
    params=(Parameter("mass","Msun",1.,4.),Parameter("pa","rad",-1.,1.,"observation"))
    calls=[]
    def renderer(p,c):
        calls.append((dict(p),dict(c)))
        assert set(p)=={"mass"}
        return {"field":np.full((c["resolution"],c["resolution"]),p["mass"])}
    c=RenderCache(tmp_path,MODEL,params,{"resolution":2,"frequency_hz":230e9,"rtol":1e-8},renderer)
    a,k=c.get({"mass":2.,"pa":0.})
    b,j=c.get({"mass":2.,"pa":.1})
    assert k["key"]==j["key"] and j["hit"] and len(calls)==1
    np.testing.assert_array_equal(a["field"],b["field"])
    _,different=c.get({"mass":3.,"pa":.1})
    assert different["key"]!=k["key"]
    other=RenderCache(tmp_path,MODEL,params,{"resolution":4,"frequency_hz":230e9,"rtol":1e-8},renderer)
    _,finer=other.get({"mass":2.,"pa":.1})
    assert finer["key"]!=k["key"]
    revised=RenderCache(tmp_path,ModelIdentity("synthetic","a"*40,"f"*40),params,
                        c.configuration,renderer)
    assert revised.get({"mass":2.,"pa":.1})[1]["key"]!=k["key"]
    path=tmp_path/(k["key"]+".npz")
    with np.load(path,allow_pickle=False) as old: meta=old["__metadata__"]
    np.savez(path,__metadata__=meta,field=np.zeros((2,2)))
    with pytest.raises(ValueError,match="payload mismatch"):
        c.get({"mass":2.,"pa":.2})


def test_forward_adapters_share_render_but_not_instrument_score(tmp_path):
    params=(Parameter("temperature","K",1.,3.),Parameter("gain","1",.5,2.,"observation"))
    calls=[]
    def render(p,c):
        calls.append(p)
        return {"field":np.array([p["temperature"]])}
    cache=RenderCache(tmp_path,MODEL,params,{"resolution":1,"frequency_hz":1e9},render)
    def score1(arrays,p): return DataScore((arrays["field"][0]*p["gain"]-2.)**2)
    def score2(arrays,p): return DataScore((arrays["field"][0]-1.5)**2)
    other=DatasetIdentity("training2","c"*64,"train","other-instrument")
    forward=ForwardObjective([InstrumentAdapter(TRAIN,cache,score1),InstrumentAdapter(other,cache,score2)])
    p=forward.training_problem({"test":"two instruments"})
    first=p.physical_trial({"temperature":1.5,"gain":1.})
    second=p.physical_trial({"temperature":1.5,"gain":4/3})
    assert len(calls)==1
    assert first.data_nll==pytest.approx(.25)
    assert second.data_nll==pytest.approx(0.)
    assert second.diagnostics["observations"][0]["render"]["hit"]
    assert len(p.manifest["configuration"]["render_configurations"])==2



def test_refinement_check_fails_when_numerical_bias_exceeds_budget():
    from simularity.inference import refinement_check
    p=(Parameter("x","1",0,2),)
    a=FitProblem(p,MODEL,[TRAIN],{"resolution":16},lambda x:DataScore((x["x"]-1.2)**2))
    b=FitProblem(p,MODEL,[TRAIN],{"resolution":64},lambda x:DataScore((x["x"]-1.0)**2))
    rows=[{"x":1.},{"x":1.2}]
    result=refinement_check(a,b,rows,max_objective_delta=.01)
    assert not result["passed"] and result["coarse_ranking"]==[1,0]
    assert result["fine_ranking"]==[0,1]
    assert result["rows"][0]["objective_delta"]==pytest.approx(-.04)
    with pytest.raises(ValueError):
        refinement_check(a,a,rows,max_objective_delta=.01)


def test_invalid_fixed_profile_is_preserved_without_delta():
    p=(Parameter("a","1",0.,2.),)
    def obj(x):
        if x["a"]<.5: raise InvalidModelError("cold domain")
        return DataScore((x["a"]-1.)**2)
    problem=FitProblem(p,MODEL,[TRAIN],{},obj)
    profile=profile_objective(problem,name="a",grid=[.1,1.],best_parameters={"a":1.})
    bad,good=profile["points"]
    assert not bad["trial"]["valid"] and bad["trial"]["reason"]=="cold domain"
    assert bad["delta_objective"] is None and good["delta_objective"]==0.
    result=fit_multistart(problem,[{"a":1.}],seed=0,fixed={"a":.1})
    assert result["best_index"] is None and not result["attempts"][0]["trial"]["valid"]
    result=fit_multistart(problem,[{"a":.1}],seed=0,fixed={"a":1.})
    assert result["best_index"]==0 and result["attempts"][0]["trial"]["objective"]==0.


def test_invalid_start_does_not_abort_multistart_lbfgsb():
    p=(Parameter("x","1",0.,1.),)
    def objective(v):
        if v["x"]<.5: raise InvalidModelError("domain")
        return DataScore((v["x"]-.7)**2)
    problem=FitProblem(p,MODEL,[TRAIN],{},objective)
    result=fit_multistart(problem,[{"x":.1},{"x":.9},{"x":.65}],seed=0,method="L-BFGS-B",max_evaluations=90)
    assert not result["attempts"][0]["success"]
    assert result["attempts"][0]["trial"]["reason"]=="domain"
    assert len(result["attempts"])==3
    assert result["best_index"] in (1,2)
    assert result["attempts"][result["best_index"]]["trial"]["parameters"]["x"]==pytest.approx(.7,abs=1e-4)
