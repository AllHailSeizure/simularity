"""Fit a compatible, predeclared GRMHD snapshot ensemble to EHT data."""
from __future__ import annotations

from dataclasses import asdict
import math
import numpy as np
from scipy.special import logsumexp

from simularity.bl.geodesic.render_identity import code_identity, package_version, source_commit
from simularity.inference import DataScore, DatasetIdentity, FitProblem, InvalidModelError, ModelIdentity, Parameter
from simularity.instruments.eht.catalog import products
from simularity.instruments.eht.likelihood import ConditionalEHTLikelihood
from simularity.instruments.eht.riaf_fit import RiafNumerics, grid_at_distance, REFERENCE_DISTANCE_MPC
from simularity.instruments.eht.visibility import sample_separable_visibility, sky_coords_from_calibrated
from simularity.ks.backend import native_engine_provenance
from simularity.ks.geometry import Geometry
from simularity.render_cache import RenderCache
from simularity.transfer.camera import far_field_observer, render_medium_image, calibrate_transfer_image
from simularity.transfer.grmhd.ensemble_provenance import ensemble
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
from simularity.transfer.units import M87_DISTANCE_CM, gravitational_radius_cm_from_msun


def mixture_nll(nll, *, shared_state=False):
    """Uniform finite-snapshot predictive mixture, not a lowest-frame score.

    Rows are physical snapshots; columns are observing sessions. Independent
    sessions are a stated latent-state approximation, with shared-state
    mixture available as sensitivity. No failed frame may be removed or
    reweighted. Return mixture cost and conditional mixture contributions.
    """
    a=np.asarray(nll,float)
    if a.ndim!=2 or a.shape[0]<2 or a.shape[1]<1 or not np.all(np.isfinite(a)):
        raise ValueError("complete finite snapshot by session score matrix required")
    if shared_state:
        logw=-a.sum(axis=1)
        norm=logsumexp(logw)
        return float(math.log(a.shape[0])-norm),np.exp(logw-norm)
    norm=logsumexp(-a,axis=0)
    return float(np.sum(math.log(a.shape[0])-norm)),np.exp(-a-norm[None,:])


def _render(dump,physical,config):
    geometry=Geometry(1.,dump.coords.a,0.)
    mass=physical["mass_billion_msun"]*1e9
    r_g=gravitational_radius_cm_from_msun(mass)
    plasma=GrmhdPlasma(dump,geometry,mass_msun=mass,m_unit_g=physical["m_unit_g"],
                       r_high=physical["r_high"],r_low=config["r_low"],
                       sigma_cut=config["sigma_cut"],gamma_proton=config["gamma_proton"],
                       gamma_electron=config["gamma_electron"])
    observer=far_field_observer(geometry,config["camera_radius"],physical["inclination_deg"])
    try:
        image=render_medium_image(observer,GrmhdMedium(plasma),size=config["size"],
                 fov_m=config["fov_m"],r_g_cm=r_g,distance_cm=M87_DISTANCE_CM,
                 nu_obs_hz=config["frequency_hz"],tau_cut=config["tau_cut"],
                 rtol=config["rtol"],atol=config["atol"],workers=config["workers"],backend="cpp",
                 n_sub=config.get("transfer_substeps",1))
    except (ValueError,RuntimeError) as exc:
        if "unsupported cold thermal synchrotron regime" in str(exc):
            raise InvalidModelError(str(exc)) from exc
        if isinstance(exc,RuntimeError) and str(exc)=="optical-depth cutoff cannot be resolved":
            # Explicit engine-reported numerical failure, not a physical
            # exclusion. Reject the whole candidate; never drop a ray or
            # snapshot, alter tolerances, or fall back to another solver.
            snapshot=config.get("snapshot", {})
            raise InvalidModelError(
                f"numerical failure: {exc}; snapshot={snapshot.get('sha256','unknown')}") from exc
        raise
    calibrated=calibrate_transfer_image(image,r_g_cm=r_g,distance_cm=M87_DISTANCE_CM,
                                         geometric_mass=1.,mass_msun=mass)
    grid=sky_coords_from_calibrated(calibrated)
    fields={"flux_jy":grid.flux_jy,"x_rad":grid.x_rad,"y_rad":grid.y_rad,
            "pixel_rad":np.asarray([grid.pixel_rad]),"fov_rad":np.asarray([grid.fov_rad]),
            "optical_depth":image.optical_depth,"intensity_nu":image.intensity_nu}
    if (any(not np.all(np.isfinite(v)) for v in fields.values())
            or np.any(grid.flux_jy<0) or np.any(image.optical_depth<0)
            or np.any(image.intensity_nu<0) or grid.total_flux_jy<=0):
        raise InvalidModelError("invalid or empty GRMHD transfer image")
    return fields


def ensemble_training_problem(directory,snapshot_dir,cache_dir,*,model_revision,numerics: RiafNumerics,
                              family,spin_label,pole,fractional_systematic,log_gain_sigma,
                              shared_state=False,transfer_substeps=1):
    """Use full compatible plasma fields, not a separate jet overlay."""
    if type(transfer_substeps) is not int or transfer_substeps<1:
        raise ValueError("transfer substeps must be a positive integer")
    actual=source_commit()
    if actual is not None and actual!=model_revision:
        raise ValueError("model revision differs from loaded checkout")
    if pole=="south": lo,hi,mean=155.,175.,163.
    elif pole=="north": lo,hi,mean=5.,25.,17.
    else: raise ValueError("invalid inclination pole")
    if not math.isfinite(log_gain_sigma) or log_gain_sigma<=0:
        raise ValueError("explicit positive log-gain prior required")
    snaps=ensemble(family,spin_label)
    # Decode and verify every file before model scoring. Retain the dumps
    # in memory during the experiment rather than trusting mutable paths
    # after verification or decompressing them on every nuisance trial.
    dumps=[s.load(snapshot_dir) for s in snaps]
    engine=native_engine_provenance()
    model=ModelIdentity("kharma-v3-"+family+"-"+spin_label+"-"+pole,model_revision,engine["revision"])
    tables=[(p,p.load(directory)) for p in products(role="train")]
    params=[
        Parameter("mass_billion_msun","10^9 Msun",4.5,8.,prior="normal",mean=6.2,sigma=.8),
        Parameter("inclination_deg","deg",lo,hi,prior="normal",mean=mean,sigma=5.),
        Parameter("m_unit_g","g",1e24,1e28,transform="log",prior="log_uniform"),
        Parameter("r_high","T_i/T_e",1.,160.,transform="log",prior="log_uniform"),
        Parameter("distance_mpc","Mpc",15.,19.,role="observation",prior="normal",mean=16.8,sigma=.8),
        Parameter("pa_rad","rad",-math.pi,math.pi,role="observation"),
    ]
    for p,t in tables:
        params.extend(Parameter(f"gain_{p.session}_{s}","ln amplitude gain",
                      -3*log_gain_sigma,3*log_gain_sigma,role="observation",prior="normal",
                      mean=0.,sigma=log_gain_sigma) for s in t.stations)
    params=tuple(params)
    likelihoods=[ConditionalEHTLikelihood(t,fractional_systematic=fractional_systematic,
                    log_gain_sigma={s:log_gain_sigma for s in t.stations}) for _,t in tables]
    cache={}
    configurations={}
    for i,(snap,dump) in enumerate(zip(snaps,dumps)):
        for j,(product,_) in enumerate(tables):
            frequency=product.frequency_ghz*1e9
            cfg={**asdict(numerics),"transfer_substeps":transfer_substeps,"frequency_hz":frequency,"snapshot":asdict(snap),
                 "reference_distance_mpc":REFERENCE_DISTANCE_MPC,"engine":engine,
                 "source_digest":code_identity(domains=("transfer","ks","instruments")),
                 "package_version":package_version(),"sigma_cut":1.,"r_low":1.,
                 "gamma_proton":5./3,"gamma_electron":4./3}
            cache[(i,j)]=RenderCache(cache_dir,model,params,cfg,
                                       lambda physical,config,d=dump:_render(d,physical,config))
            configurations[f"{i}:{j}"]=cache[(i,j)].configuration

    def objective(values):
        scores=np.empty((len(snaps),len(tables)))
        details=[]
        for i,snap in enumerate(snaps):
            for j,(product,_) in enumerate(tables):
                fields,key=cache[(i,j)].get(values)
                grid=grid_at_distance(fields,values["distance_mpc"])
                lk=likelihoods[j]
                vis=sample_separable_visibility(grid,lk.u,lk.v,position_angle_rad=values["pa_rad"])
                gains={s:values[f"gain_{product.session}_{s}"] for s in lk.log_gain_sigma}
                try:
                    result=lk.evaluate(vis,log_gains=gains)
                except RuntimeError as exc:
                    if "closure circular quadrature did not converge" in str(exc):
                        raise InvalidModelError(str(exc)) from exc
                    raise
                scores[i,j]=result.amplitude_nll+result.closure_nll
                details.append({"snapshot":snap.sha256,"time":snap.time,"session":product.session,
                                "raw_compact_flux_jy":grid.total_flux_jy,"cache":key,
                                "score":asdict(result)})
        independent,weights=mixture_nll(scores)
        shared,shared_weights=mixture_nll(scores,shared_state=True)
        return DataScore(shared if shared_state else independent,
                         {"snapshots":details,"score_matrix":scores.tolist(),
                          "session_mixture_nll":independent,"session_weights":weights.tolist(),
                          "shared_state_nll":shared,"shared_weights":shared_weights.tolist()})
    datasets=[DatasetIdentity(p.filename,p.sha256,"train","EHT") for p,_ in tables]
    return FitProblem(params,model,datasets,{"numerics":asdict(numerics),"snapshots":[asdict(s) for s in snaps],
                        "family":family,"spin_label":spin_label,"pole":pole,
                        "fractional_systematic":fractional_systematic,"log_gain_sigma":log_gain_sigma,
                        "shared_state":shared_state,"transfer_substeps":transfer_substeps,
                          "render_configurations":configurations},objective)
