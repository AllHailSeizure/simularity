"""Physical RIAF adapter for training-only M87* EHT model fitting."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from simularity.forward_model import ForwardObjective, InstrumentAdapter
from simularity.inference import (Parameter, DatasetIdentity, ModelIdentity, DataScore,
                                  InvalidModelError)
from simularity.render_cache import RenderCache
from simularity.instruments.eht.catalog import products
from simularity.instruments.eht.likelihood import ConditionalEHTLikelihood
from simularity.instruments.eht.visibility import ImageGrid, sky_coords_from_calibrated, sample_separable_visibility
from simularity.transfer.camera import render_riaf_230ghz
from simularity.transfer.units import M87_DISTANCE_CM, M87_DISTANCE_PC
from simularity.ks.backend import native_engine_provenance
from simularity.bl.geodesic.render_identity import code_identity, source_commit, package_version

REFERENCE_DISTANCE_MPC=M87_DISTANCE_PC/1e6


@dataclass(frozen=True)
class RiafNumerics:
    size: int
    fov_m: float
    camera_radius: float
    workers: int
    rtol: float
    atol: float
    tau_cut: float

    def __post_init__(self):
        if (not isinstance(self.size,int) or isinstance(self.size,bool) or self.size<1
                or not isinstance(self.workers,int) or isinstance(self.workers,bool)
                or self.workers<1 or self.camera_radius<100.
                or not all(math.isfinite(x) and x>0 for x in
                           (self.fov_m,self.camera_radius,self.rtol,self.atol,self.tau_cut))):
            raise ValueError("explicit valid RIAF grid, workers, camera and tolerances required")


def physical_parameters(pole):
    """Broad exploratory priors, not a posterior from the EHT ring itself.

    Mass is based on prior stellar dynamics at a similar distance with a
    deliberately broad uncertainty. Inclination is guided by the observed
    M87 jet; separate pole families avoid a continuous edge-on fit.
    Density, temperature and B are the model's normalizations at 1 M, not
    one-zone spatial averages or a self-consistent mass accretion rate.
    """
    if pole=="south":
        inclination=Parameter("inclination_deg","deg",155.,175.,prior="normal",mean=163.,sigma=5.)
    elif pole=="north":
        inclination=Parameter("inclination_deg","deg",5.,25.,prior="normal",mean=17.,sigma=5.)
    else:
        raise ValueError("pole must be south or north")
    return (
        Parameter("mass_billion_msun","10^9 Msun",4.5,8.0,prior="normal",mean=6.2,sigma=.8),
        Parameter("spin","dimensionless",-.94,.94),
        inclination,
        Parameter("n_e0","cm^-3",1e5,3e6,transform="log",prior="log_uniform"),
        Parameter("theta_e0","kT_e/(m_e c^2)",15.,70.,transform="log",prior="log_uniform"),
        Parameter("b0","G",10.,100.,transform="log",prior="log_uniform"),
        Parameter("scale_height","H/R",.25,.8),
    )


def nominal_parameters(pole):
    return {"mass_billion_msun":6.5,"spin":.94,
            "inclination_deg":163. if pole=="south" else 17.,
            "n_e0":3e5,"theta_e0":25.,"b0":40.,"scale_height":.45,
            "distance_mpc":REFERENCE_DISTANCE_MPC,"pa_rad":0.}


def render_riaf_fields(physical,configuration):
    """Render unscaled Jy/pixel at fixed reference distance and actual band."""
    cfg=configuration
    plasma={k:physical[k] for k in ("n_e0","theta_e0","b0","scale_height")}
    plasma.update(cfg["fixed_plasma"])
    try:
        image=render_riaf_230ghz(
            size=cfg["size"],camera_radius=cfg["camera_radius"],fov_m=cfg["fov_m"],
            spin=physical["spin"],inclination_deg=physical["inclination_deg"],
            mass_msun=physical["mass_billion_msun"]*1e9,distance_cm=M87_DISTANCE_CM,
            nu_obs_hz=cfg["frequency_hz"],tau_cut=cfg["tau_cut"],rtol=cfg["rtol"],
            atol=cfg["atol"],workers=cfg["workers"],plasma_kwargs=plasma,backend="cpp")
    except (ValueError,RuntimeError) as exc:
        if "unsupported cold thermal synchrotron regime" in str(exc):
            raise InvalidModelError(str(exc)) from exc
        raise
    grid=sky_coords_from_calibrated(image)
    fields={"flux_jy":grid.flux_jy,"x_rad":grid.x_rad,"y_rad":grid.y_rad,
            "pixel_rad":np.asarray([grid.pixel_rad]),"fov_rad":np.asarray([grid.fov_rad]),
            "optical_depth":image.image.optical_depth,"intensity_nu":image.image.intensity_nu}
    if (any(not np.all(np.isfinite(v)) for v in fields.values())
            or np.any(grid.flux_jy<0) or np.any(fields["optical_depth"]<0)
            or np.any(fields["intensity_nu"]<0) or grid.total_flux_jy<=0):
        raise InvalidModelError("nonfinite, negative or empty RIAF transfer image")
    return fields


def grid_at_distance(fields,distance_mpc):
    """Exact far-field geometric distance transformation, not a flux fit.

    Physical intensity/optical depth have already been solved at actual
    frequency and mass. D only changes angular pixel size and solid
    angle, so both sky axes rescale as D^-1 and Jy/pixel as D^-2.
    """
    if not math.isfinite(distance_mpc) or distance_mpc<=0:
        raise ValueError("positive distance required")
    factor=REFERENCE_DISTANCE_MPC/distance_mpc
    return ImageGrid(np.asarray(fields["flux_jy"])*factor**2,
                     np.asarray(fields["x_rad"])*factor,np.asarray(fields["y_rad"])*factor,
                     float(fields["pixel_rad"][0])*factor,float(fields["fov_rad"][0])*factor)


def training_problem(directory,cache_dir,*,model_revision,numerics,pole,magnetic_geometry,
                     fractional_systematic,log_gain_sigma):
    """Only frozen primary training products; no access to held-out data."""
    from dataclasses import asdict
    if magnetic_geometry not in ("toroidal","vertical","helical"):
        raise ValueError("unsupported RIAF magnetic geometry")
    if not math.isfinite(log_gain_sigma) or log_gain_sigma<=0:
        raise ValueError("positive explicit log-gain prior width required")
    actual_source=source_commit()
    if actual_source is not None and actual_source!=model_revision:
        raise ValueError("model revision differs from actual source checkout")
    engine=native_engine_provenance()
    model=ModelIdentity("analytic-riaf-"+pole+"-"+magnetic_geometry,model_revision,engine["revision"])
    dataset=[(p,p.load(directory)) for p in products(role="train")]
    params=list(physical_parameters(pole)) + [
        Parameter("distance_mpc","Mpc",15.,19.,role="observation",
                  prior="normal",mean=16.8,sigma=.8),
        Parameter("pa_rad","rad",-math.pi,math.pi,role="observation"),
    ]
    for product,table in dataset:
        params.extend(Parameter(f"gain_{product.session}_{station}","ln amplitude gain",
                      -3*log_gain_sigma,3*log_gain_sigma,role="observation",
                      prior="normal",mean=0.,sigma=log_gain_sigma) for station in table.stations)
    params=tuple(params)
    adapters=[]
    source_digest=code_identity(domains=("transfer","ks","instruments"))
    for product,table in dataset:
        # Explicit full physical plasma settings, including defaults that
        # affect transfer. The source digest and actual engine revision
        # guard even an uncommitted code change or same-version wheel.
        config={**asdict(numerics),"frequency_hz":product.frequency_ghz*1e9,
                "reference_distance_mpc":REFERENCE_DISTANCE_MPC,
                "package_version":package_version(),"source_digest":source_digest,
                "engine":engine,"fixed_plasma":{"n_index":1.5,"theta_index":.84,
                "r_ref":1.,"r_max":40.,"kappa_k":.85,"kappa_ff":.25,
                "b_geometry":magnetic_geometry,"b_norm":"direct","b_index":1.,
                "helical_pitch":.5,"horizon_gap":1e-4}}
        cache=RenderCache(cache_dir,model,params,config,render_riaf_fields)
        likelihood=ConditionalEHTLikelihood(table,fractional_systematic=fractional_systematic,
                                            log_gain_sigma={s:log_gain_sigma for s in table.stations})
        def score(fields,values,likelihood=likelihood,session=product.session, frequency=product.frequency_ghz*1e9):
            grid=grid_at_distance(fields,values["distance_mpc"])
            vis=sample_separable_visibility(grid,likelihood.u,likelihood.v,
                                            position_angle_rad=values["pa_rad"])
            gains={s:values[f"gain_{session}_{s}"] for s in likelihood.log_gain_sigma}
            try:
                result=likelihood.evaluate(vis,log_gains=gains)
            except RuntimeError as exc:
                if "closure circular quadrature did not converge" in str(exc):
                    raise InvalidModelError(str(exc)) from exc
                raise
            # The generic parameter contract supplies the prior. No double
            # counting of gain priors, no observed-flux normalization.
            return DataScore(result.amplitude_nll+result.closure_nll,
                {**asdict(result),"raw_compact_flux_jy":grid.total_flux_jy,
                 "prior_used_by_adapter":False,"model_frequency_hz":frequency})
        adapters.append(InstrumentAdapter(DatasetIdentity(product.filename,product.sha256,"train","EHT"),
                                          cache,score))
    forward=ForwardObjective(adapters)
    return forward.training_problem({"pole":pole,"magnetic_geometry":magnetic_geometry,
                    "fractional_systematic":fractional_systematic,"log_gain_sigma":log_gain_sigma,
                    "numerics":asdict(numerics),"reference_distance_mpc":REFERENCE_DISTANCE_MPC,
                    "frequency_policy":"use exact measured low-band frequency",
                    "flux_policy":"raw physical flux only; positive constrained station gains"})


def coarse_design(problem,*,pole,samples,pa_count,seed):
    """Frozen Sobol physical design + nominal/axis probes, fixed gains/distance."""
    if (not isinstance(samples,int) or samples<1 or samples & (samples-1)
            or not isinstance(pa_count,int) or pa_count<1):
        raise ValueError("samples must be a positive power of two and PA count positive")
    physical=physical_parameters(pole)
    nominal=nominal_parameters(pole)
    base={**nominal,**{p.name:0. for p in problem.parameters if p.name.startswith("gain_")}}
    candidates=[{p.name:nominal[p.name] for p in physical}]
    # Explicit local probes keep the historical physical model and density
    # sensitivity represented even in a broad high-dimensional Sobol search.
    for name,factors in {"n_e0":(.6,1.5,2.5),"theta_e0":(.75,1.5),"b0":(.5,1.75)}.items():
        for factor in factors:
            candidates.append({**candidates[0],name:nominal[name]*factor})
    points=qmc.Sobol(len(physical),scramble=True,seed=seed).random_base2(int(math.log2(samples)))
    candidates.extend({p.name:p.decode(v) for p,v in zip(physical,row)} for row in points)
    return [{**base,**values,"pa_rad":float(pa)}
            for values in candidates for pa in np.linspace(-np.pi,np.pi,pa_count,endpoint=False)]


def distinct_best(trials,parameters,limit):
    """Best finite trial per distinct physical configuration, not a posterior."""
    physical=[p.name for p in parameters if p.role=="render"]
    seen=set()
    out=[]
    for trial in sorted((t for t in trials if t["valid"]),key=lambda t:t["objective"]):
        key=tuple(trial["parameters"][p] for p in physical)
        if key in seen: continue
        seen.add(key)
        out.append(trial)
        if len(out)>=limit: break
    return out
