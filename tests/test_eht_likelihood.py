"""Independent statistical and analytic controls for EHT model fitting."""
import math

import numpy as np
import pytest
from scipy.special import ive
from scipy.stats import rice

from simularity.instruments.eht.data import VisibilityRecord, VisibilityTable
from simularity.instruments.eht.geometric import asymmetric_ring_visibility
from simularity.instruments.eht.likelihood import (
    ConditionalEHTLikelihood, closure_gaussian_quadratic,
    conditional_closure_logpdf, rice_log_kernel,
)


def test_rice_kernel_matches_scipy_including_low_snr_and_null():
    a=np.array([.01,.25,.7,1.,1.5])
    m=np.array([0.,.01,.8,1.,1.4])
    s=np.array([.1,.1,.2,.03,.003])
    reference=rice.logpdf(a,m/s,scale=s)-np.log(a)
    np.testing.assert_allclose(rice_log_kernel(a,m,s),reference,rtol=1e-11,atol=1e-10)
    assert np.isfinite(rice_log_kernel(0,0,1))
    with pytest.raises(ValueError):
        rice_log_kernel(-1,1,1)


def _fourier_reference(delta,k):
    # Independent circular convolution via characteristic functions.
    n=np.arange(1,1000)
    coeff=np.prod(ive(n[:,None],np.asarray(k)[None,:])/ive(0,k),axis=1)
    return (1+2*np.sum(coeff*np.cos(n*delta)))/(2*np.pi)


@pytest.mark.parametrize("delta,k", [
    (0.,[0.,1.,4.]),(3.1,[.2,1.,3.]),(-1.2,[1.,2.,4.]),
    (.4,[5.,20.,50.]),(.01,[200.,350.,800.]),
    (.0001,[20000.,35000.,80000.]),
])
def test_closure_conditional_density_against_fourier(delta,k):
    actual=conditional_closure_logpdf(delta,k)
    assert np.exp(actual)==pytest.approx(_fourier_reference(delta,k),rel=2e-9,abs=1e-12)
    assert conditional_closure_logpdf(delta+2*np.pi,k)==pytest.approx(actual,abs=1e-8)


def test_closure_density_normalized_and_permutation_invariant():
    phase=np.linspace(-np.pi,np.pi,256,endpoint=False)
    k=np.tile([1.2,2.3,4.5],(len(phase),1))
    d=conditional_closure_logpdf(phase,k)
    assert np.exp(d).mean()*2*np.pi==pytest.approx(1.,abs=1e-10)
    np.testing.assert_allclose(d,conditional_closure_logpdf(phase,k[:,::-1]),atol=1e-10)
    assert np.isfinite(conditional_closure_logpdf(np.pi,[1e4,1e4,1e4]))


def test_covariance_basis_invariance_and_diagonal_negative_control():
    design=np.array([[1,-1,0,1,0,0],[1,0,-1,0,1,0],
                     [0,1,-1,0,0,1],[0,0,0,1,-1,1]])
    residual=np.array([1.,0,0,1.])
    covariance=design@design.T
    np.testing.assert_array_equal(covariance,[[3,1,-1,1],[1,3,1,-1],[-1,1,3,1],[1,-1,1,3]])
    for idx,wrong in [([0,1,2],1/3),([0,1,3],2/3)]:
        d,r=design[idx],residual[idx]
        assert closure_gaussian_quadratic(r,d,np.ones(6))==pytest.approx(.5)
        assert np.sum(r*r/np.diag(d@d.T))==pytest.approx(wrong)
    with pytest.raises(ValueError,match="independent"):
        closure_gaussian_quadratic(residual,design,np.ones(6))


def _table(reverse=False, station_phases=None, extra=False):
    stations=["AA","AZ","LM","PV"]
    pos={"AA":(0.,0.),"AZ":(1e9,0.),"LM":(-1e9,1e9),"PV":(1e9,2e9)}
    phases=station_phases or {}
    records=[]
    model=[]
    for i,a in enumerate(stations):
        for b in stations[i+1:]:
            u,v=np.array(pos[b])-np.array(pos[a])
            value=asymmetric_ring_visibility(u,v,flux_jy=.5,radius_rad=1e-10,
                   width_sigma_rad=1e-11,asymmetry_east=.2,asymmetry_north=-.3)
            if reverse:
                a1,b1=b,a
                u,v=-u,-v
                value=np.conjugate(value)
            else:
                a1,b1=a,b
            observed=value*np.exp(1j*(phases.get(a1,0)-phases.get(b1,0)))
            model.append(value)
            records.append(VisibilityRecord("1",a1,b1,u,v,abs(observed),
                          np.degrees(np.angle(observed)),.01))
    if extra:
        records.append(VisibilityRecord("1","AA","AP",0.,0.,10.,0.,.01))
        model.append(0.)
    return VisibilityTable("M87",57854,227.0707,tuple(records)),np.array(model)


def test_nonredundant_phase_selection_orientation_and_station_phase_invariance():
    scores=[]
    for reverse in [False,True]:
        table,model=_table(reverse,{"AA":.7,"AZ":2.3,"LM":-2.1},extra=True)
        fit=ConditionalEHTLikelihood(table,fractional_systematic=.02)
        score=fit.evaluate(model)
        assert score.amplitudes==6 and score.excluded_intra_site==1
        assert score.closures==1 and score.available_inter_site_triangles==4
        assert len(set(fit.triangle_indices.ravel()))==fit.triangle_indices.size
        scores.append(score.nll)
    assert scores[0]==pytest.approx(scores[1],abs=1e-10)


def test_null_and_gain_prior_and_bad_input():
    table,model=_table()
    fit=ConditionalEHTLikelihood(table,fractional_systematic=.02,
                                log_gain_sigma={"AA":.1})
    null=fit.evaluate(np.zeros_like(model))
    assert null.closure_nll==pytest.approx(null.closures*np.log(2*np.pi))
    assert fit.evaluate(model).nll < null.nll
    assert fit.evaluate(model,log_gains={"AA":.2}).gain_prior_nll==pytest.approx(2.)
    with pytest.raises(ValueError,match="unprioritized"):
        fit.evaluate(model,log_gains={"AZ":1.})
    with pytest.raises(ValueError,match="one finite"):
        fit.evaluate([np.nan])


def test_ring_visibility_against_direct_angular_integral():
    u=np.array([0,1.3e9,-2.4e9,3e9])
    v=np.array([0,2.7e9,1e9,-.5e9])
    r=1e-10; width=2e-11; ae=.4; an=-.5; flux=.6
    phi=2*np.pi*np.arange(16384)/16384
    phase=-2*np.pi*r*(u[:,None]*np.sin(phi)+v[:,None]*np.cos(phi))
    numerical=flux*np.mean((1+ae*np.sin(phi)+an*np.cos(phi))*np.exp(1j*phase),axis=1)
    numerical*=np.exp(-2*np.pi**2*width**2*(u*u+v*v))
    actual=asymmetric_ring_visibility(u,v,flux_jy=flux,radius_rad=r,width_sigma_rad=width,
                                     asymmetry_east=ae,asymmetry_north=an)
    np.testing.assert_allclose(actual,numerical,rtol=1e-12,atol=1e-14)
    assert actual[0]==flux

def test_blind_geometric_and_gain_recovery():
    from simularity.instruments.eht.geometric_fit import fit_geometric_control
    from simularity.instruments.eht.beam import uas_to_radians
    rng=np.random.default_rng(375621)
    stations=["AA","AZ","LM","PV","GL"]
    truth={"flux_jy":.61,"radius_uas":20.8,"width_sigma_uas":3.2,
           "asymmetry":.43,"pa_rad":.7}
    gain=.12
    sigma=.006
    records=[]
    for time in range(12):
        pos={s:rng.normal(size=2)*1.6e9 for s in stations}
        station_phase={s:rng.uniform(-np.pi,np.pi) for s in stations}
        for i,a in enumerate(stations):
            for b in stations[i+1:]:
                u,v=pos[b]-pos[a]
                # Independent quadrature of physical azimuthal brightness,
                # not the production analytic formula.
                phi=np.linspace(0,2*np.pi,1024,endpoint=False)
                kernel=np.exp(-2j*np.pi*uas_to_radians(truth["radius_uas"])*
                              (u*np.sin(phi)+v*np.cos(phi)))
                brightness=1+truth["asymmetry"]*np.cos(phi-truth["pa_rad"])
                value=truth["flux_jy"]*np.mean(brightness*kernel)
                value*=np.exp(-2*np.pi**2*uas_to_radians(truth["width_sigma_uas"])**2*(u*u+v*v))
                value*=np.exp(gain*(a=="AA" or b=="AA")+1j*(station_phase[a]-station_phase[b]))
                value+=sigma*(rng.normal()+1j*rng.normal())
                records.append(VisibilityRecord(str(time),a,b,u,v,abs(value),
                                                np.degrees(np.angle(value)),sigma))
    table=VisibilityTable("M87",57854,227.0707,tuple(records))
    fit=ConditionalEHTLikelihood(table,fractional_systematic=0.,log_gain_sigma={"AA":.2})
    result=fit_geometric_control([fit],starts=(0.,),maxiter=100)
    best=result["attempts"][result["best_index"]]
    assert best["success"],best
    p=best["parameters"]
    assert p["flux_jy"]==pytest.approx(truth["flux_jy"],rel=.03)
    assert p["radius_uas"]==pytest.approx(truth["radius_uas"],abs=.3)
    assert p["width_sigma_uas"]==pytest.approx(truth["width_sigma_uas"],abs=.3)
    assert p["asymmetry"]==pytest.approx(truth["asymmetry"],abs=.04)
    assert p["pa_rad"]==pytest.approx(truth["pa_rad"],abs=.08)
    assert best["log_gains"][0]["AA"]==pytest.approx(gain,abs=.04)


def test_separable_dft_matches_direct_and_sky_rotation():
    from simularity.instruments.eht.visibility import (
        image_grid_from_arrays, rotate_sky, sample_visibility, sample_separable_visibility,
    )
    rng=np.random.default_rng(13)
    grid=image_grid_from_arrays(rng.random((27,27)),pixel_rad=3e-12)
    # Actual calibrated camera has decreasing x and y axis in pixel order.
    from dataclasses import replace
    grid=replace(grid,x_rad=grid.x_rad[::-1])
    u=rng.normal(size=19)*2e9
    v=rng.normal(size=19)*2e9
    for angle in [0.,.7,-2.3]:
        reference=sample_visibility(rotate_sky(grid,angle),u,v)
        actual=sample_separable_visibility(grid,u,v,position_angle_rad=angle,batch_size=4)
        np.testing.assert_allclose(actual,reference,rtol=2e-13,atol=1e-12)
    assert sample_separable_visibility(grid,0.,0.)[0]==pytest.approx(grid.total_flux_jy)


@pytest.mark.parametrize("fractional,gain_shift", [(0.,0.),(.02,0.),(0.,.13),(.02,-.17)])
def test_conditional_nll_error_bound_encloses_actual_likelihood(fractional,gain_shift):
    from simularity.instruments.eht.likelihood import conditional_nll_error_bound
    table, model = _table(station_phases={"AZ":3.1,"PV":-3.1}, extra=True)
    fit = ConditionalEHTLikelihood(table, fractional_systematic=fractional,
                                  log_gain_sigma={"AA":.2})
    gains = {"AA":gain_shift}
    # Include exactly zero/deep-null model amplitudes and perturbations
    # crossing the angular branch cut, even in the selected closure triangle.
    model[fit.triangle_indices[0,0]]=0j
    model[fit.triangle_indices[0,1]]=-.12+1e-10j
    rng=np.random.default_rng(281)
    baseline=fit.evaluate(model,log_gains=gains).nll
    zero=np.zeros_like(model.real)
    assert conditional_nll_error_bound(fit,model,zero,log_gains=gains)==0.
    excluded=zero.copy()
    excluded[~fit.include]=10.
    assert conditional_nll_error_bound(fit,model,excluded,log_gains=gains)==0.
    for scale in (1e-5,1e-3,.02):
        radius=scale*np.linspace(.1,1.,len(model))
        bound=conditional_nll_error_bound(fit,model,radius,log_gains=gains)
        assert np.isfinite(bound) and bound>0
        for _ in range(24):
            delta=radius*rng.uniform(0,1,len(model))*np.exp(1j*rng.uniform(-np.pi,np.pi,len(model)))
            changed=fit.evaluate(model+delta,log_gains=gains).nll
            assert abs(changed-baseline)<=bound+1e-8


def test_conditional_nll_error_bound_fixed_noise_at_a_null_and_validation():
    from simularity.instruments.eht.likelihood import conditional_nll_error_bound
    record=VisibilityRecord("1","AA","AZ",1e9,0.,0.,0.,.1)
    fit=ConditionalEHTLikelihood(VisibilityTable("M87",57854,227.0707,(record,)),
                                 fractional_systematic=0.)
    # With observed amplitude and model both zero, the actual log ratio
    # is exactly d²/(2 sigma²), so this limiting bound is sharp.
    d=.02
    bound=conditional_nll_error_bound(fit,[0j],[d])
    assert bound==pytest.approx(.5*(d/.1)**2,rel=1e-14)
    assert abs(fit.evaluate([d]).nll-fit.evaluate([0j]).nll)==pytest.approx(bound,abs=1e-14)
    for invalid in ([-1.], [float("nan")], [float("inf")], [], 0.1):
        with pytest.raises(ValueError,match="radius"):
            conditional_nll_error_bound(fit,[0j],invalid)
    with pytest.raises(ValueError,match="gain"):
        conditional_nll_error_bound(fit,[0j],[0.],log_gains={"AA":0.1})
