"""Staged native RIAF fitting on the frozen M87* EHT training products."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simularity.inference import digest, fit_multistart, profile_objective, refinement_check, write_report
from simularity.instruments.eht.riaf_fit import RiafNumerics, training_problem, coarse_design, distinct_best
from dataclasses import asdict


def coarse(problem, candidates, *, output, resume, seed):
    """Append one fully evaluated candidate at a time; restart deterministically."""
    journal=output.with_suffix(output.suffix+".jsonl")
    header={"manifest_sha256":digest(problem.manifest),"design_sha256":digest(candidates),
            "candidate_count":len(candidates),"seed":seed}
    if journal.exists():
        if not resume:
            raise ValueError("coarse journal already exists; pass --resume after verifying identity")
        with journal.open(encoding="utf-8") as handle:
            existing=[json.loads(line) for line in handle if line.strip()]
        if not existing or existing[0]!=header:
            raise ValueError("coarse journal identity mismatch")
        rows=existing[1:]
        if len(rows)>len(candidates):
            raise ValueError("journal contains extra candidates")
        for i,row in enumerate(rows):
            if row.get("index")!=i or row.get("candidate")!=candidates[i]:
                raise ValueError("coarse journal candidate mismatch")
    else:
        journal.parent.mkdir(parents=True,exist_ok=True)
        with journal.open("x",encoding="utf-8") as handle:
            handle.write(json.dumps(header,allow_nan=False)+"\n")
        rows=[]
    with journal.open("a",encoding="utf-8") as handle:
        for i,point in enumerate(candidates[len(rows):],len(rows)):
            trial=asdict(problem.physical_trial(point))
            row={"index":i,"candidate":point,"trial":trial}
            handle.write(json.dumps(row,allow_nan=False)+"\n")
            handle.flush()
            rows.append(row)
            print(f"{i+1}/{len(candidates)} objective={trial['objective']} valid={trial['valid']}",flush=True)
    return {"stage":"coarse","manifest":problem.manifest,"manifest_sha256":digest(problem.manifest),
            "design":header,"trials":[r["trial"] for r in rows]}


def compatible(previous,problem):
    now=problem.manifest
    old=previous["manifest"]
    if any(old[key]!=now[key] for key in ("model","datasets","parameters")):
        raise ValueError("previous run uses a different model, data or parameter contract")
    if digest(old)!=previous.get("manifest_sha256"):
        raise ValueError("previous run manifest checksum mismatch")
    old_cfg=old["configuration"]["experiment"]
    new_cfg=now["configuration"]["experiment"]
    if {k:v for k,v in old_cfg.items() if k!="numerics"}!={k:v for k,v in new_cfg.items() if k!="numerics"}:
        raise ValueError("previous run uses different physical-family or noise assumptions")
    # No source revision or actual engine change hidden by a same-version wheel.
    for key,cfg in old["configuration"]["render_configurations"].items():
        new=now["configuration"]["render_configurations"][key]
        if any(cfg[k]!=new[k] for k in ("source_digest","engine","frequency_hz","fixed_plasma")):
            raise ValueError("previous run source, engine or physical render inputs differ")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model-revision",required=True)
    parser.add_argument("--stage",choices=("coarse","refine","profile","convergence"),required=True)
    parser.add_argument("--pole",choices=("north","south"),required=True)
    parser.add_argument("--magnetic-geometry",choices=("toroidal","vertical","helical"),required=True)
    parser.add_argument("--fractional-systematic",type=float,required=True)
    parser.add_argument("--log-gain-sigma",type=float,required=True)
    parser.add_argument("--size",type=int,required=True)
    parser.add_argument("--fov-m",type=float,required=True)
    parser.add_argument("--camera-radius",type=float,default=1000.)
    parser.add_argument("--rtol",type=float,required=True)
    parser.add_argument("--atol",type=float,required=True)
    parser.add_argument("--tau-cut",type=float,default=25.)
    parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--samples",type=int,default=32)
    parser.add_argument("--pa-count",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--finalists",type=int,default=4)
    parser.add_argument("--max-evaluations",type=int,default=100)
    parser.add_argument("--free-gains",action="store_true")
    parser.add_argument("--profile-param")
    parser.add_argument("--profile-grid",nargs="+",type=float)
    parser.add_argument("--max-objective-delta",type=float)
    args=parser.parse_args(argv)
    if args.output.exists() or args.finalists<1 or args.max_evaluations<1:
        parser.error("new output file, positive finalists and work budget required")
    if args.stage!="coarse" and args.previous is None:
        parser.error("previous frozen result required")
    n=RiafNumerics(args.size,args.fov_m,args.camera_radius,args.workers,args.rtol,args.atol,args.tau_cut)
    def build(numerics):
        return training_problem(args.directory,args.cache,model_revision=args.model_revision,
                                numerics=numerics,pole=args.pole,
                                magnetic_geometry=args.magnetic_geometry,
                                fractional_systematic=args.fractional_systematic,
                                log_gain_sigma=args.log_gain_sigma)
    problem=build(n)
    previous=None
    if args.previous:
        previous=json.loads(args.previous.read_text(encoding="utf-8"))
        compatible(previous,problem)
    if args.stage=="coarse":
        candidates=coarse_design(problem,pole=args.pole,samples=args.samples,pa_count=args.pa_count,seed=args.seed)
        report=coarse(problem,candidates,output=args.output,resume=args.resume,seed=args.seed)
    else:
        best=distinct_best(previous["trials"],problem.parameters,args.finalists)
        if not best: raise ValueError("no valid previous candidates")
        if args.stage=="refine":
            attempts=[]
            for index,trial in enumerate(best):
                fixed={p.name:trial["parameters"][p.name] for p in problem.parameters
                       if p.role=="render" or (p.name.startswith("gain_") and not args.free_gains)}
                report=fit_multistart(problem,[trial["parameters"]],seed=args.seed+index,
                                      max_evaluations=args.max_evaluations,fixed=fixed,method="L-BFGS-B")
                attempts.append(report["attempts"][0])
                print(f"refined {index+1}/{len(best)} success={attempts[-1]['success']}",flush=True)
            report={"stage":"refine","attempts":attempts,**problem.report(),
                    "free_gains":args.free_gains,"seed":args.seed,
                    "max_evaluations_per_candidate":args.max_evaluations}
        elif args.stage=="profile":
            if not args.profile_param or not args.profile_grid:
                parser.error("profile parameter and explicit grid required")
            if previous["manifest"]!=problem.manifest:
                raise ValueError("profile requires identical numerical configuration to the reference fit")
            report={"stage":"profile","profile":profile_objective(problem,name=args.profile_param,
                        grid=args.profile_grid,best_parameters=best[0]["parameters"],
                        max_evaluations=args.max_evaluations),**problem.report()}
        else:
            if args.max_objective_delta is None:
                parser.error("predeclared objective tolerance required")
            old_n=RiafNumerics(**previous["manifest"]["configuration"]["experiment"]["numerics"])
            old=build(old_n)
            report={"stage":"convergence","comparison":refinement_check(old,problem,
                       [x["parameters"] for x in best],max_objective_delta=args.max_objective_delta),
                    **problem.report()}
        report["previous_manifest_sha256"]=previous["manifest_sha256"]
    report["interpretation"]="Training-only finite exploration; no unique physical solution or held-out fit claim."
    write_report(args.output,report)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
