"""Predictive coverage contracts; all simulated fixtures, no catalog data reads."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import rice

sys.path.insert(0,str(Path(__file__).parents[1]/"scripts"))
coverage=importlib.import_module("report_eht_predictive_coverage")


def test_rice_probability_integral_transform_and_uniform_model_prior():
    rng=np.random.default_rng(103)
    n=40000
    models=np.stack([np.full(n,3+1j),np.full(n,.5-.25j)])
    sigma=np.full(n,.5)
    floor=.02
    choice=rng.integers(2,size=n)
    model=models[choice,np.arange(n)]
    noise=np.hypot(sigma,floor*np.abs(model))
    observed=np.abs(model+noise*(rng.normal(size=n)+1j*rng.normal(size=n)))
    pit=coverage.amplitude_pit(observed,sigma,models,floor)
    expected=np.mean([rice.cdf(observed,np.abs(m)/np.hypot(sigma,floor*np.abs(m)),
                                scale=np.hypot(sigma,floor*np.abs(m))) for m in models],axis=0)
    np.testing.assert_allclose(pit,expected,atol=1e-12)
    assert abs(coverage.summarize_pit(pit)["coverage"]["0.9"]["fraction"]-.9)<.015


def test_closure_uniform_and_nonzero_complex_phase_noise():
    class Likelihood: pass
    like=Likelihood()
    rng=np.random.default_rng(680)
    n=480
    like.triangle_indices=np.arange(3*n).reshape(n,3)
    like.triangle_signs=np.tile([1.,1.,-1.],(n,1))
    like.sigma=np.ones(3*n)*.5
    like.fractional_systematic=.02
    for model in [np.zeros((1,3*n),complex),
                  np.stack([np.tile([2+1j,3j,-2+1j],n),np.tile([3-2j,1+2j,2j],n)])]:
        # Sample independently per synthetic triangle, for calibration of
        # its marginal distribution. The production coverage draws one
        # member across the entire observing product.
        chosen=model[:,like.triangle_indices][rng.integers(len(model),size=n),np.arange(n)]
        sigma=np.hypot(like.sigma[like.triangle_indices],like.fractional_systematic*np.abs(chosen))
        observations=chosen+sigma*(rng.normal(size=chosen.shape)+1j*rng.normal(size=chosen.shape))
        like.phase=np.angle(observations).reshape(-1)
        rank,_=coverage.closure_radial_rank(like,model,rng,indices=like.triangle_indices,signs=like.triangle_signs,draws=4096)
        assert abs(coverage.summarize_pit(rank,radial=True)["coverage"]["0.9"]["fraction"]-.9)<.05


def test_untrusted_probability_and_rejected_score_do_not_claim_coverage(tmp_path):
    from eht_freeze_contract import envelope,evaluation_policy,score_receipt
    import json
    c=envelope("frozen-candidate",{"label":"x","evaluation_policy":evaluation_policy(.02)})
    s=score_receipt(c,"validation",[],None,raw_prediction_sha256=None,reason="numerical failure")
    candidate=tmp_path/"candidate.json";candidate.write_text(json.dumps(c))
    score=tmp_path/"score.json";score.write_text(json.dumps(s))
    with pytest.raises(ValueError,match="protocol"):
        coverage.run(candidate,score,tmp_path/"absent.npz",tmp_path/"observations")
    with pytest.raises(ValueError,match="invalid predictive ranks"):
        coverage.summarize_pit([np.nan])


def test_coverage_triangle_selection_independent_of_amplitude_on_competing_graph():
    from types import SimpleNamespace
    from itertools import combinations
    stations="ABCD"
    edges=list(combinations(stations,2))
    records=[SimpleNamespace(station_1=a,station_2=b,time_utc=0,mjd_anchor=None,amplitude_jy=1.)
             for a,b in edges]
    include=np.ones(len(records),bool)
    ids,signs=coverage.coverage_triangles(records,include)
    # ABC chosen by IDs regardless of competing ABD/ACD/BCD SNR.
    assert ids.tolist()==[[0,3,1]] and signs.tolist()==[[1.,1.,-1.]]
    for i,r in enumerate(records):
        r.amplitude_jy=100. if "D" in (r.station_1,r.station_2) else .01
    other,other_signs=coverage.coverage_triangles(records,include)
    np.testing.assert_array_equal(other,ids)
    np.testing.assert_array_equal(other_signs,signs)
