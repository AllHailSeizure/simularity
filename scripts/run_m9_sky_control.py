"""Matched real-catalog finite-camera sky controls for M9.4.

Run against an installed application at the recorded immutable revision.
The same script, raw input hashes, camera and budget serve both runtimes.
No image multiplicity/completeness claim is made from the aggregate totals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from simularity.bl.observer.observer import Event
from simularity.bl.geodesic.render_identity import code_identity
from simularity.inference import write_report
from simularity.ks.backend import native_engine_provenance
from simularity.ks.camera import CartesianObserver
from simularity.sky.hipparcos import load_hipparcos_catalog
from simularity.sky.milkyway import load_milkyway_map, MILKYWAY_FILENAME, MILKYWAY_SHA256
from simularity.sky.provenance import HIPPARCOS_FILENAME, HIPPARCOS_SHA256, BINARY_CACHE_HIPPARCOS
from simularity.sky.render import render_traced_sky
from simularity.sky.schema import unit_vectors


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def run(directory,output,size,scene,revision):
    path=Path(directory)
    catalog=load_hipparcos_catalog(path,fetch=False)
    sky=load_milkyway_map(cache_dir=path,fetch=False)
    identities={name:sha(path/name) for name in (HIPPARCOS_FILENAME,BINARY_CACHE_HIPPARCOS,MILKYWAY_FILENAME)}
    if (identities[HIPPARCOS_FILENAME]!=HIPPARCOS_SHA256 or identities[MILKYWAY_FILENAME]!=MILKYWAY_SHA256
        or identities[BINARY_CACHE_HIPPARCOS]!="aad0d5f5d2b788ab2b914ebf88f08a67f4961b8ab009a0a9f6ebcc1e2cf2a613"
        or len(catalog)!=117955):
        raise ValueError("exact previous sky verification assets required")
    event=Event(M=1.,a=.998,r=20.,theta=math.pi/2,phi=math.radians(86.4))
    beta=[0.,0.,.25] if scene=="boost" else None
    obs=CartesianObserver.from_bl(event,model=scene,beta=beta)
    options={"size":size,"fov":.9,"max_refinement_depth":{128:2,256:3}[size],
             "refinement_distortion":.15,"refinement_jacobian_rtol":None,
             "image_root_ray_budget":120000,"backend":"cpp","workers":2}
    start=time.perf_counter()
    data=render_traced_sky(obs,sky_map=sky,star_vectors=unit_vectors(catalog.ra_deg,catalog.dec_deg),
                           star_flux=catalog.flux,star_temperatures_k=catalog.t_eff_k,**options)
    elapsed=time.perf_counter()-start
    # Compare actual complete partitions and masked image roots. Do not
    # treat unresolved/captured solid angle as resolved escaped flux.
    omega=data["observed_omega"]
    area=data["resolved_star_omega_grid"]+data["captured_star_omega_grid"]+data["unresolved_star_omega_grid"]
    count=data["image_root_ray_count"]
    if count>options["image_root_ray_budget"] or np.max(abs(area-omega))>1e-14:
        raise ValueError("invalid ray budget or pixel solid-angle partition")
    roots=data["image_root_verified_records"]
    if np.any(roots["residual_rad"]>1e-8) or np.any(roots["jacobian_relative_error"]>.005):
        raise ValueError("invalid verified root")
    flux=data["star_flux_by_catalog_index"]
    if not np.all(np.isfinite(flux)) or np.any(flux<0) or not np.isclose(flux.sum(),data["integrated_star_flux"],rtol=1e-10):
        raise ValueError("invalid catalog flux conservation")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    keys=("star_flux_by_catalog_index","star_image_count_by_catalog_index","image_root_verified_records",
          "image_root_verified_flux_by_catalog_index","image_root_verified_count_by_catalog_index",
          "image_root_failure_count_by_catalog_index","observed_omega","resolved_star_omega_grid",
          "captured_star_omega_grid","unresolved_star_omega_grid","g_sky","centre_valid")
    with (output/"fields.npz").open("xb") as f:
        np.savez_compressed(f,**{k:data[k] for k in keys})
    metrics=("integrated_star_flux","unresolved_star_omega","adaptive_ray_count","adaptive_leaf_count",
             "image_root_ray_count","image_root_ray_budget","image_root_verified_count",
             "image_root_verified_flux","image_root_approximate_count","image_root_unattempted_count",
             "image_root_failure_counts","image_root_failed_coarse_flux_estimate",
             "image_root_max_residual_rad","image_root_max_jacobian_relative_error")
    report={"revision":revision,"native":native_engine_provenance(),
        "sky_source_digest":code_identity(domains=("sky",)),"inputs":identities,
        "catalog":catalog.provenance,"milkyway":sky.provenance,"config":{**options,
               "spin":.998,"r":20.,"theta":math.pi/2,"phi":math.radians(86.4),"scene":scene,"beta":beta},
        "wall_seconds":elapsed,"fields_sha256":sha(output/"fields.npz"),
        "pixel_area_partition_max_abs_sr":float(np.max(abs(area-omega))),
        "metrics":{k:data[k] for k in metrics},
        "unresolved_fraction_of_fov":float(data["unresolved_star_omega_grid"].sum()/omega.sum()),
        "unresolved_visible_fraction_upper":float(data["unresolved_star_omega_grid"].sum()/(data["resolved_star_omega_grid"]+data["unresolved_star_omega_grid"]).sum()),
        "scope":"Matched numerical control; finite local roots not global multiplicity certification."}
    write_report(output/"report.json",report)
    print(json.dumps(report["metrics"],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--size",type=int,choices=(128,256),required=True)
    p.add_argument("--scene",choices=("static","boost"),required=True)
    p.add_argument("--revision",required=True)
    a=p.parse_args()
    run(a.directory,a.output,a.size,a.scene,a.revision)
