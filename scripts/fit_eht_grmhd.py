"""Fit a pinned KHARMA v3 family ensemble on frozen training data."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np

from simularity.inference import fit_multistart, write_report, digest
from simularity.instruments.eht.riaf_fit import RiafNumerics, distinct_best
from simularity.instruments.eht.grmhd_fit import ensemble_training_problem
from fit_eht_riaf import coarse


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--snapshots",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model-revision",required=True)
    parser.add_argument("--family",choices=("MAD","SANE"),required=True)
    parser.add_argument("--spin-label",required=True)
    parser.add_argument("--pole",choices=("south","north"),required=True)
    parser.add_argument("--stage",choices=("coarse","refine"),required=True)
    parser.add_argument("--size",type=int,required=True)
    parser.add_argument("--fov-m",type=float,required=True)
    parser.add_argument("--camera-radius",type=float,default=1000.)
    parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--rtol",type=float,required=True)
    parser.add_argument("--atol",type=float,required=True)
    parser.add_argument("--tau-cut",type=float,default=25.)
    parser.add_argument("--transfer-substeps",type=int,default=1,
                        help="Explicit native transfer quadrature substeps per accepted geodesic step")
    parser.add_argument("--fractional-systematic",type=float,required=True)
    parser.add_argument("--log-gain-sigma",type=float,required=True)
    parser.add_argument("--shared-state",action="store_true")
    parser.add_argument("--mass-units",nargs="+",type=float,default=[3e25,1e26,3e26])
    parser.add_argument("--r-high",nargs="+",type=float,default=[1.,10.,40.])
    parser.add_argument("--inclinations",nargs="+",type=float)
    parser.add_argument("--mass-billion-msun",nargs="+",type=float,default=[6.5])
    parser.add_argument("--pa-count",type=int,default=8)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--finalists",type=int,default=3)
    parser.add_argument("--max-evaluations",type=int,default=100)
    parser.add_argument("--free-gains",action="store_true")
    args=parser.parse_args(argv)
    if args.output.exists() or args.pa_count<1 or args.finalists<1 or args.max_evaluations<1:
        parser.error("new output and positive candidate/work limits required")
    if args.stage=="refine" and args.previous is None:
        parser.error("refinement requires a previous frozen result")
    problem=ensemble_training_problem(args.directory,args.snapshots,args.cache,
               model_revision=args.model_revision,numerics=RiafNumerics(args.size,args.fov_m,
               args.camera_radius,args.workers,args.rtol,args.atol,args.tau_cut),
               family=args.family,spin_label=args.spin_label,pole=args.pole,
               fractional_systematic=args.fractional_systematic,log_gain_sigma=args.log_gain_sigma,
               shared_state=args.shared_state,transfer_substeps=args.transfer_substeps)
    if args.stage=="coarse":
        inclinations=args.inclinations or [163. if args.pole=="south" else 17.]
        zero={p.name:0. for p in problem.parameters if p.name.startswith("gain_")}
        design=[{**zero,"mass_billion_msun":mass,"inclination_deg":incl,
                 "m_unit_g":unit,"r_high":rh,"distance_mpc":16.8,"pa_rad":float(pa)}
                for mass in args.mass_billion_msun for incl in inclinations
                for unit in args.mass_units for rh in args.r_high
                for pa in np.linspace(-np.pi,np.pi,args.pa_count,endpoint=False)]
        for point in design: problem.encode(point)
        report=coarse(problem,design,output=args.output,resume=args.resume,seed=args.seed)
    else:
        previous=json.loads(args.previous.read_text(encoding="utf-8"))
        old=previous["manifest"]; now=problem.manifest
        if (digest(old)!=previous["manifest_sha256"]
                or any(old[k]!=now[k] for k in ("parameters","model","datasets"))):
            raise ValueError("previous family/data/parameter identity does not match")
        old_cfg=old["configuration"]; new_cfg=now["configuration"]
        if ({k:v for k,v in old_cfg.items() if k not in ("numerics","render_configurations")}
                !={k:v for k,v in new_cfg.items() if k not in ("numerics","render_configurations")}):
            raise ValueError("previous physical assumptions do not match")
        for k,cfg in old_cfg["render_configurations"].items():
            new=new_cfg["render_configurations"][k]
            if any(cfg[x]!=new[x] for x in ("snapshot","source_digest","engine","frequency_hz",
                                           "sigma_cut","r_low","gamma_proton","gamma_electron")):
                raise ValueError("previous snapshot/source/engine/frequency/heating inputs differ")
        best=distinct_best(previous["trials"],problem.parameters,args.finalists)
        if not best: raise ValueError("no admissible coarse candidates")
        attempts=[]
        for i,t in enumerate(best):
            fixed={p.name:t["parameters"][p.name] for p in problem.parameters
                   if p.role=="render" or (p.name.startswith("gain_") and not args.free_gains)}
            fit=fit_multistart(problem,[t["parameters"]],seed=args.seed+i,
                               max_evaluations=args.max_evaluations,fixed=fixed,method="L-BFGS-B")
            attempts.append(fit["attempts"][0])
            print(f"refined {i+1}/{len(best)} success={attempts[-1]['success']}",flush=True)
        report={"stage":"refine","attempts":attempts,**problem.report(),
                "previous_manifest_sha256":previous["manifest_sha256"],
                "free_gains":args.free_gains,"seed":args.seed,
                "max_evaluations_per_candidate":args.max_evaluations}
    report["interpretation"]="Training-only finite snapshot mixture; no held-out score or claim of independent simulation frames beyond the stated model."
    write_report(args.output,report)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
