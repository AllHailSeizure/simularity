"""M87 RIAF fit workflow, fixed geometry and data-role controls."""
import json
from pathlib import Path

import numpy as np
import pytest

from simularity.inference import ModelIdentity, DatasetIdentity, FitProblem, DataScore
from simularity.instruments.eht.riaf_fit import (
    RiafNumerics, physical_parameters, nominal_parameters, grid_at_distance, coarse_design,
    distinct_best, REFERENCE_DISTANCE_MPC,
)
from simularity.inference import Parameter
from simularity.instruments.eht.visibility import sample_separable_visibility


def test_distance_transform_preserves_intensity_scaling_physics():
    fields={"flux_jy":np.array([[.1,.2],[.3,.4]]),"x_rad":np.array([1e-11,-1e-11]),
            "y_rad":np.array([1e-11,-1e-11]),"pixel_rad":np.array([2e-11]),
            "fov_rad":np.array([4e-11])}
    ref=grid_at_distance(fields,REFERENCE_DISTANCE_MPC)
    far=grid_at_distance(fields,2*REFERENCE_DISTANCE_MPC)
    assert far.total_flux_jy==pytest.approx(ref.total_flux_jy/4)
    np.testing.assert_array_equal(far.x_rad,ref.x_rad/2)
    np.testing.assert_allclose(sample_separable_visibility(far,2e9,3e9),
                               sample_separable_visibility(ref,1e9,1.5e9)/4)
    assert fields["flux_jy"].sum()==pytest.approx(1.)


def test_bounded_polar_families_and_sobol_design():
    model=ModelIdentity("test","a"*40,"none")
    data=DatasetIdentity("train","b"*64,"train","EHT")
    for pole in ("south","north"):
        params=physical_parameters(pole)+(Parameter("distance_mpc","Mpc",15,19,"observation"),
                  Parameter("pa_rad","rad",-np.pi,np.pi,"observation"),
                  Parameter("gain_095_AA","ln gain",-.3,.3,"observation"))
        problem=FitProblem(params,model,[data],{},lambda p:DataScore(1.))
        design=coarse_design(problem,pole=pole,samples=4,pa_count=4,seed=19)
        assert len(design)==(1+7+4)*4
        assert design==coarse_design(problem,pole=pole,samples=4,pa_count=4,seed=19)
        assert design[0]["spin"]==.94
        assert all(x["gain_095_AA"]==0 for x in design)
        for x in design: problem.encode(x)
        assert design[0]["inclination_deg"]==(163. if pole=="south" else 17.)
        with pytest.raises(ValueError): coarse_design(problem,pole=pole,samples=3,pa_count=4,seed=19)


def test_distinct_best_does_not_cherry_pick_multiple_pa_of_same_render():
    p=(Parameter("physical","1",0,2),Parameter("pa","rad",-3,3,"observation"))
    trials=[{"parameters":{"physical":q,"pa":a},"valid":valid,"objective":score}
            for q,a,valid,score in [(1,0,True,1),(1,1,True,2),(2,0,True,3),(0,0,False,None)]]
    result=distinct_best(trials,p,2)
    assert [r["parameters"]["physical"] for r in result]==[1,2]
    with pytest.raises(ValueError): RiafNumerics(0,24,1000,1,1e-8,1e-10,25.)
