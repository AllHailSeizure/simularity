"""Independent known scan weights, flags and complex baseline orientations."""
from dataclasses import replace
from itertools import combinations
import numpy as np
import pytest

from simularity.instruments.eht.polar_catalog import PolarimetricProduct
from simularity.instruments.eht.polar_uvfits import CircularVisibilityTable, PolarimetricMetadata
from simularity.instruments.eht.polar_scan import infer_scan_plan


def fixture():
    product = PolarimetricProduct("095","lo","hops_almarot","synthetic",0,"0"*64,227e9,18,"2017-04-05")
    metadata = PolarimetricMetadata(product,(1,2,3,4),("A","B","C","D"),1.856e9)
    times = [60000.,60000.+10/86400,60000.+200/86400]
    rows = [(tm,a,b) for tm in times for a,b in combinations("ABCD",2)]
    mjd = np.array([v[0] for v in rows])
    a,b = np.array([v[1:] for v in rows]).T
    h = (np.arange(72).reshape(18,4)+1j*np.arange(72,144).reshape(18,4))/100
    w = np.array([1.,2.,3.,4.]) * np.arange(1,19)[:,None]
    return CircularVisibilityTable(metadata,mjd,a,b,np.zeros((18,3)),np.full(18,10.),
                                   np.zeros((18,2)),h,w)


def test_exact_common_time_and_weighted_model_averages():
    table=fixture(); plan=infer_scan_plan(table,gap_seconds=59.4)
    assert plan.row_count==18 and plan.candidate_cycles==6 and len(plan.cycles)==6
    assert plan.missing_baseline_cycles==plan.no_common_unflagged_time_cycles==0
    assert len(plan.scan_ranges_mjd)==2
    cycle=plan.cycles[0]
    assert cycle.stations==("A","B","C","D")
    assert cycle.row_indices==((0,6),(3,9),(5,11),(2,8))
    assert cycle.reverse==((False,False),(True,True),(False,False),(False,False))
    assert cycle.mjd==tuple(table.mjd[[0,6]])
    means,weights=plan.average(table.correlations_jy)
    # Explicit independent row arithmetic with B->C to C->B swap; weights differ by hand.
    expected=[]; total=[]
    for indices,perm,conj in [([0,6],[0,1,2,3],False),([3,9],[0,1,3,2],True),
                              ([5,11],[0,1,2,3],False),([2,8],[0,1,2,3],False)]:
        h=table.correlations_jy[indices][:,perm]
        if conj:h=h.conjugate()
        w=table.weights[indices][:,perm]
        total.append(w[0]+w[1]);expected.append((h[0]*w[0]+h[1]*w[1])/(w[0]+w[1]))
    np.testing.assert_allclose(means[0],expected,rtol=1e-15)
    np.testing.assert_array_equal(weights[0],total)
    # Model arrays deliberately differ by time and handedness; never evaluate at mean uv.
    predicted=table.correlations_jy*2 + (np.arange(18)**2)[:,None]*(.01+.02j)
    pm,pw=plan.average(predicted)
    arr=predicted[[3,9]][:,[0,1,3,2]].conjugate(); w=table.weights[[3,9]][:,[0,1,3,2]]
    np.testing.assert_allclose(pm[0,1],(arr[0]*w[0]+arr[1]*w[1])/(w[0]+w[1]),rtol=1e-15)
    np.testing.assert_array_equal(pw,weights)
    assert not np.allclose(pm[0,1],arr.mean(axis=0))
    # Same native row is reused in distinct cycles, explicitly retaining correlation.
    assert len([c for c in plan.cycles[:3] if any(0 in r for r in c.row_indices)])==2


def test_flagged_hand_rejects_timestamp_from_all_four_baselines():
    table=fixture();w=table.weights.copy();w[9,2]=0.;table=replace(table,weights=w)
    plan=infer_scan_plan(table,gap_seconds=59.4)
    assert plan.candidate_cycles==6 and len(plan.cycles)==6
    # Only cycles containing BC lose the second timestamp; others keep both.
    assert plan.cycles[0].row_indices==((0,),(3,),(5,),(2,))
    assert sorted(len(c.mjd) for c in plan.cycles[:3])==[1,1,2]
    w[3,0]=-1.;table=replace(table,weights=w); plan=infer_scan_plan(table,gap_seconds=59.4)
    assert plan.candidate_cycles==6 and plan.no_common_unflagged_time_cycles==2
    assert len(plan.cycles)==4
    assert plan.candidate_cycles==len(plan.cycles)+plan.missing_baseline_cycles+plan.no_common_unflagged_time_cycles


def test_duplicate_reversed_baseline_is_rejected_even_if_flagged():
    table=fixture(); a=table.station_1.copy(); b=table.station_2.copy(); w=table.weights.copy()
    a[1],b[1]="B","A";w[1]=0
    with pytest.raises(ValueError,match="duplicate"):
        infer_scan_plan(replace(table,station_1=a,station_2=b,weights=w),gap_seconds=59.4)


def test_missing_baseline_and_no_common_time_reported_separately():
    table=fixture(); idx=[i for i in range(18) if i not in (0,6)]
    metadata=replace(table.metadata,product=replace(table.metadata.product,group_count=len(idx)))
    table=replace(table,metadata=metadata,mjd=table.mjd[idx],station_1=table.station_1[idx],
                  station_2=table.station_2[idx],weights=table.weights[idx],
                  correlations_jy=table.correlations_jy[idx],uvw_lambda=table.uvw_lambda[idx],
                  integration_s=table.integration_s[idx],opacity=table.opacity[idx])
    plan=infer_scan_plan(table,gap_seconds=59.4)
    assert plan.candidate_cycles==6 and plan.missing_baseline_cycles==2 and len(plan.cycles)==4
    with pytest.raises(ValueError,match="row count"):
        plan.average(np.zeros((18,4)))
    with pytest.raises(ValueError,match="positive"):
        infer_scan_plan(table,gap_seconds=0)
    h=table.correlations_jy.copy();h[plan.cycles[0].row_indices[0][0],0]=np.nan
    with pytest.raises(ValueError,match="nonfinite"):
        plan.average(h)


def test_scan_plan_requires_complete_native_product_layout():
    table=fixture()
    with pytest.raises(ValueError, match="native correlation order"):
        infer_scan_plan(replace(table, metadata=replace(
            table.metadata, correlation_order=("RR", "LL", "LR", "RL")
        )), gap_seconds=59.4)
    with pytest.raises(ValueError, match="complete product"):
        infer_scan_plan(replace(table, metadata=replace(
            table.metadata, product=replace(table.metadata.product, group_count=19)
        )), gap_seconds=59.4)
    with pytest.raises(ValueError, match="complete product"):
        infer_scan_plan(replace(table, uvw_lambda=table.uvw_lambda[:-1]), gap_seconds=59.4)
    a=table.station_1.copy(); a[0]="X"
    with pytest.raises(ValueError, match="unknown scan station"):
        infer_scan_plan(replace(table, station_1=a), gap_seconds=59.4)


def test_batched_averages_retain_shared_row_orientation_and_weights():
    table=fixture(); plan=infer_scan_plan(table,gap_seconds=59.4)
    h=table.correlations_jy
    draws=np.stack((h, 3*h + .8j, h.conjugate()), axis=0)
    means, weights=plan.average(draws)
    assert means.shape==(3, len(plan.cycles), 4, 4)
    assert weights.shape==(len(plan.cycles), 4, 4)
    for j, draw in enumerate(draws):
        expected,w=plan.average(draw)
        np.testing.assert_array_equal(means[j], expected)
        np.testing.assert_array_equal(weights,w)
    # Both cycles use AB with identical weights/times in original orientation.
    np.testing.assert_array_equal(means[:,0,0], means[:,2,0])
