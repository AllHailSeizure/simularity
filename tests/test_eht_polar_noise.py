"""Synthetic-only joint noise, shared-cycle and conditioning controls."""
from dataclasses import replace

import numpy as np
import pytest

from simularity.instruments.eht.polar_scan import infer_scan_plan
from simularity.instruments.eht.polar_visibility import closure_trace_product
from simularity.instruments.eht.polar_noise import (
    ACCEPTED, REJECTED_CONDITION, REJECTED_NUMERIC, sample_thermal_scan_closures,
)
from tests.test_eht_polar_scan import fixture


def _model(table):
    # Independent analytic baseline coherencies; deliberately time-varying
    # complex phases and hand values, no actual observation values used.
    i=np.arange(len(table),dtype=float)
    return np.stack((
        (1.6+.013*i)*np.exp(.08j*i),
        (1.3+.007*i)*np.exp(.03j*i),
        .14+.004*i + 1j*(.09-.007*i),
        .11-.003*i + 1j*(-.06+.005*i),
    ),axis=-1)


def _average_independently(cycle, values, weights):
    means=[]; total=[]
    for rows, reversed_rows in zip(cycle.row_indices, cycle.reverse):
        h=[]; w=[]
        for row, reverse in zip(rows,reversed_rows):
            p=[0,1,3,2] if reverse else [0,1,2,3]
            h.append(values[row,p].conjugate() if reverse else values[row,p])
            w.append(weights[row,p])
        h,w=np.asarray(h),np.asarray(w)
        total.append(w.sum(axis=0))
        means.append((h*w).sum(axis=0)/total[-1])
    return np.asarray(means),np.asarray(total)


def _direct_draws(table, plan, model, draws, seed, cap):
    # Independent reference native draw order and exact per-hand variance.
    # A shared row is sampled exactly once before each directed reversal.
    used=sorted({i for c in plan.cycles for rows in c.row_indices for i in rows})
    rng=np.random.default_rng(seed)
    z=rng.standard_normal((draws,len(used),4,2))
    expected=np.full((draws,len(plan.cycles),3),complex(np.nan,np.nan))
    status=np.full(expected.shape[:2],REJECTED_CONDITION,dtype=np.uint8)
    for j in range(draws):
        h=model.copy()
        h[used] += (z[j,...,0]+1j*z[j,...,1])/np.sqrt(table.weights[used])
        for k,cycle in enumerate(plan.cycles):
            mean,weight=_average_independently(cycle,h,table.weights)
            try:
                result=closure_trace_product(*mean,weights=weight,max_condition=cap)
            except ValueError:
                continue
            expected[j,k]=(result.trace_abcd,result.trace_adcb,result.product)
            status[j,k]=ACCEPTED
    return expected,status


def test_shared_native_noise_matches_independent_draws_and_scalar_closures():
    table=fixture()
    # Remove one entire common timestamp from two cycles, not from all
    # cycles: a shared baseline can have different time weights per cycle.
    w=table.weights.copy();w[9,2]=0.
    table=replace(table,weights=w)
    plan=infer_scan_plan(table,gap_seconds=59.4);model=_model(table)
    cap=2.5;draws=128;seed=137
    controls=dict(product_sha256=plan.product_sha256,draws=draws,seed=seed,max_condition=cap)
    result=sample_thermal_scan_closures(plan,model,batch_size=17,**controls)
    assert result.plan is plan and result.product_sha256==plan.product_sha256
    direct,status=_direct_draws(table,plan,model,draws,seed,cap)
    np.testing.assert_array_equal(result.status,status)
    np.testing.assert_allclose(result.samples,direct,rtol=2e-13,atol=2e-14,equal_nan=True)
    assert np.any(status==ACCEPTED) and np.any(status==REJECTED_CONDITION)
    assert np.all(result.accepted_per_cycle+result.rejected_condition_per_cycle
                  +result.rejected_numeric_per_cycle==draws)
    assert np.isnan(result.samples[status!=ACCEPTED]).all()
    # Check draw-major batching changes neither RNG nor shared-row semantics.
    one=sample_thermal_scan_closures(plan,model,batch_size=1,**controls)
    np.testing.assert_array_equal(one.status,result.status)
    np.testing.assert_allclose(one.samples,result.samples,rtol=1e-14,atol=1e-14,equal_nan=True)
    selected=(0,2)
    mask=np.all(status[:,selected]==ACCEPTED,axis=1)
    assert 2<=mask.sum()<draws
    summary=result.joint_moments(selected)
    x=direct[mask][:,selected,:]
    x=np.stack((x.real,x.imag),axis=-1).reshape(mask.sum(),-1)
    assert summary.attempts==draws and summary.accepted==mask.sum()
    np.testing.assert_allclose(summary.mean,x.mean(axis=0),rtol=2e-13,atol=1e-14)
    np.testing.assert_allclose(summary.covariance,np.cov(x,rowvar=False,ddof=1),rtol=2e-12,atol=1e-14)
    # Shared real/imaginary traces and products have a nonzero cross-cycle
    # covariance in this deterministic control. No independence is implied.
    assert np.max(np.abs(summary.covariance[:6,6:]))>1e-4


def test_rejected_draws_are_not_resampled_and_joint_covariance_refuses_empty_denominator():
    table=fixture();plan=infer_scan_plan(table,gap_seconds=59.4);model=_model(table)
    result=sample_thermal_scan_closures(
        plan,model,product_sha256=plan.product_sha256,draws=16,seed=2,max_condition=1.
    )
    assert np.all(result.rejected_condition_per_cycle==16)
    assert np.all(result.accepted_per_cycle==0)
    assert np.all(np.isnan(result.samples))
    with pytest.raises(ValueError,match="0/16"):
        result.joint_moments((0,))


def test_shared_weight_conflict_duplicate_rows_and_product_ambiguity_reject():
    table=fixture();plan=infer_scan_plan(table,gap_seconds=59.4);model=_model(table)
    options=dict(product_sha256=plan.product_sha256,draws=2,seed=0,max_condition=100.)
    first,second,third,*rest=plan.cycles
    # AB is shared by first and third cycles. Alter only one native weight.
    weights=list(third.weights)
    w=list(weights[0]);w[0]=tuple(np.asarray(w[0])*2.);weights[0]=tuple(w)
    bad=replace(plan,cycles=(first,second,replace(third,weights=tuple(weights)),*rest))
    with pytest.raises(ValueError,match="inconsistent native weights"):
        sample_thermal_scan_closures(bad,model,**options)
    reverse=list(third.reverse); rev=list(reverse[0]); rev[0]=not rev[0]; reverse[0]=tuple(rev)
    bad=replace(plan,cycles=(first,second,replace(third,reverse=tuple(reverse)),*rest))
    with pytest.raises(ValueError,match="inconsistent native baseline/time"):
        sample_thermal_scan_closures(bad,model,**options)
    rows=list(first.row_indices);rows[1]=rows[0]
    bad=replace(plan,cycles=(replace(first,row_indices=tuple(rows)),second,third,*rest))
    with pytest.raises(ValueError,match="duplicate or invalid native row"):
        sample_thermal_scan_closures(bad,model,**options)
    with pytest.raises(ValueError,match="product hash"):
        sample_thermal_scan_closures(plan,model,**{**options,"product_sha256":"1"*64})
    with pytest.raises(ValueError,match="aligned"):
        sample_thermal_scan_closures(plan,model[:-1],**options)
    with pytest.raises(ValueError,match="draws"):
        sample_thermal_scan_closures(plan,model,**{**options,"draws":0})


def test_scan_averaging_does_not_cancel_time_dependent_station_jones():
    table=fixture();table=replace(table,weights=np.ones_like(table.weights))
    plan=infer_scan_plan(table,gap_seconds=59.4);model=_model(table)
    # Hold each baseline's physical source coherency constant through the first
    # two timestamps. Change only station Jones calibration at the second.
    model[6:12]=model[:6]
    jones={
        "A":np.array([[1.6,.25j],[.2, .8]],complex),
        "B":np.array([[.8,-.2],[.2j,1.4]],complex),
        "C":np.array([[1.1,.45j],[-.1j,.7]],complex),
        "D":np.array([[.7,.15],[.1,.9]],complex),
    }
    corrupted=model.copy()
    for i in range(6,12):
        rr,ll,rl,lr=model[i]
        coherency=np.array([[rr,rl],[lr,ll]])
        left=jones[table.station_1[i]];right=jones[table.station_2[i]]
        h=left@coherency@right.conjugate().T
        corrupted[i]=[h[0,0],h[1,1],h[0,1],h[1,0]]
    first=plan.cycles[0]
    # Instantaneous closure invariance at each exact timestamp, but not
    # after averaging over the time-variable gains and leakage.
    for k in range(2):
        cycle=replace(first,mjd=(first.mjd[k],),
                      row_indices=tuple((r[k],) for r in first.row_indices),
                      reverse=tuple((r[k],) for r in first.reverse),
                      weights=tuple((r[k],) for r in first.weights))
        x,w=cycle.average(model);y,_=cycle.average(corrupted)
        a=closure_trace_product(*x,weights=w,max_condition=100.)
        b=closure_trace_product(*y,weights=w,max_condition=100.)
        assert b.product==pytest.approx(a.product,rel=1e-12,abs=1e-12)
    x,w=first.average(model); y,_=first.average(corrupted)
    a=closure_trace_product(*x,weights=w,max_condition=100.)
    b=closure_trace_product(*y,weights=w,max_condition=100.)
    assert abs(a.product-b.product)>1e-3


def test_lapack_batch_failure_falls_back_without_losing_valid_draws(monkeypatch):
    table=fixture();plan=infer_scan_plan(table,gap_seconds=59.4)
    options=dict(product_sha256=plan.product_sha256,draws=16,seed=9,max_condition=100.)
    model=_model(table)
    expected=sample_thermal_scan_closures(plan,model,**options)
    solve=np.linalg.solve

    def reject_batch(a,b):
        if a.ndim>2:
            raise np.linalg.LinAlgError("synthetic batched solver failure")
        return solve(a,b)
    monkeypatch.setattr(np.linalg,"solve",reject_batch)
    result=sample_thermal_scan_closures(plan,model,**options)
    np.testing.assert_array_equal(result.status,expected.status)
    np.testing.assert_allclose(result.samples,expected.samples,equal_nan=True,rtol=2e-14)

    def reject_all(a,b):
        raise np.linalg.LinAlgError("synthetic scalar solver failure")
    monkeypatch.setattr(np.linalg,"solve",reject_all)
    failed=sample_thermal_scan_closures(plan,model,**options)
    assert failed.attempts==16
    assert np.count_nonzero(failed.status==REJECTED_NUMERIC)>0
    assert np.all(failed.accepted_per_cycle==0)
    assert np.isnan(failed.samples).all()
    assert np.all(failed.rejected_condition_per_cycle+failed.rejected_numeric_per_cycle==16)


def test_sampling_only_script_ignores_poisoned_observables_and_rejects_split(tmp_path):
    from scripts.verify_eht_joint_thermal_controls import training_geometry
    from simularity.instruments.eht.polar_uvfits import load_product
    from tests.test_eht_polar_catalog import fixture as uvfits_fixture

    def poison(prim, an, fq, params, hands):
        hands[..., :2]=np.nan
    p, params, hands=uvfits_fixture(tmp_path,mutate=poison)
    # The regular strict loader rejects the NaNs. This separate synthetic
    # metadata/weight diagnostic is intentionally blind to both columns.
    with pytest.raises(ValueError,match="nonfinite"):
        load_product(p,tmp_path,expected_role="train")
    table=training_geometry(p,tmp_path)
    np.testing.assert_array_equal(table.correlations_jy,np.zeros((2,4),complex))
    np.testing.assert_array_equal(table.weights,hands[...,2])
    np.testing.assert_allclose(table.uvw_lambda,params[:,:3],rtol=1e-12,atol=1e-6)
    # Check the heldout prohibition before file access: no real product opened.
    with pytest.raises(ValueError,match="training"):
        training_geometry(replace(p,session="100"),tmp_path/"absent")
    with pytest.raises(ValueError,match="training"):
        training_geometry(replace(p,stage="hops_selfcal"),tmp_path/"absent")


def test_scan_mean_numeric_failure_preserves_unaffected_cycle_draws(monkeypatch):
    from simularity.instruments.eht.polar_scan import ScanCycle, ScanMeanError
    table=fixture();plan=infer_scan_plan(table,gap_seconds=59.4)
    model=_model(table)
    options=dict(product_sha256=plan.product_sha256,draws=8,seed=9,max_condition=100.)
    expected=sample_thermal_scan_closures(plan,model,**options)
    original=ScanCycle.average
    state={"failed":False}
    def inject(self,values):
        if self is plan.cycles[0]:
            if values.ndim==3:
                raise ScanMeanError("synthetic batched mean failure")
            if np.any(values) and not state["failed"]:
                state["failed"]=True
                raise ScanMeanError("synthetic first draw mean failure")
        return original(self,values)
    monkeypatch.setattr(ScanCycle,"average",inject)
    result=sample_thermal_scan_closures(plan,model,**options)
    assert state["failed"] and result.status[0,0]==REJECTED_NUMERIC
    assert np.isnan(result.samples[0,0]).all()
    other=np.ones(result.status.shape,bool); other[0,0]=False
    np.testing.assert_array_equal(result.status[other],expected.status[other])
    np.testing.assert_allclose(result.samples[other],expected.samples[other],equal_nan=True,rtol=2e-14)
