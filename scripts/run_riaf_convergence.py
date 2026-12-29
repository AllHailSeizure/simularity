"""Fixed-parameter RIAF numerical convergence on training data only."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

FAMILIES=("riaf-south-toroidal","riaf-north-toroidal","riaf-south-vertical","riaf-south-helical")
GRMHD_MODELS={"MAD-094":"kharma-v3-MAD-+0.94-south",
              "MAD-05":"kharma-v3-MAD-+0.5-south",
              "SANE-094":"kharma-v3-SANE-+0.94-south"}
MAX_OBJECTIVE_DELTA=10.0


def verified_artifact(artifact, experiment, revision):
    """Accept only a matching exact-revision training artifact and wheel."""
    artifact=Path(artifact)
    if experiment not in (*FAMILIES,*GRMHD_MODELS) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("invalid experiment or immutable source revision")
    manifest=json.loads((artifact/"job-manifest.json").read_text(encoding="utf-8"))
    if manifest["experiment"]!=experiment or manifest["revision"]!=revision:
        raise ValueError("training artifact experiment/revision mismatch")
    report=json.loads((artifact/"refine-unity.json").read_text(encoding="utf-8"))
    if (report["manifest"]["model"]["revision"]!=revision
            or report["manifest"]["model"]["name"]!=GRMHD_MODELS.get(experiment,"analytic-"+experiment)
            or report["stage"]!="refine" or report["free_gains"]):
        raise ValueError("expected matching unity-gain refinement")
    wheels=list((artifact/"wheel").glob("simularity-*.whl"))
    if len(wheels)!=1:
        raise ValueError("exactly one training wheel required")
    wheel=wheels[0]
    fields=(artifact/"wheel-sha256.txt").read_text().split()
    with wheel.open("rb") as handle:
        actual=hashlib.file_digest(handle,"sha256").hexdigest()
    if len(fields)!=2 or fields[0]!=actual or Path(fields[1]).name!=wheel.name:
        raise ValueError("training wheel checksum mismatch")
    return manifest,report,wheel


def prepare(artifact, experiment, revision, requirements):
    """Pin the original package versions; reject non-pinned dependency lines."""
    manifest,report,wheel=verified_artifact(artifact,experiment,revision)
    lines=[]
    for line in (Path(artifact)/"runtime-versions.txt").read_text().splitlines():
        if line.startswith("simularity @ file:"):
            if not line.endswith("#sha256="+(Path(artifact)/"wheel-sha256.txt").read_text().split()[0]):
                raise ValueError("training installation wheel checksum mismatch")
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+",line):
            raise ValueError("non-pinned dependency in runtime manifest")
        lines.append(line)
    Path(requirements).write_text("\n".join(lines)+"\n",encoding="utf-8")
    return wheel


def run(artifact,experiment,revision,training,output):
    from simularity.inference import digest,refinement_check,write_report
    from simularity.bl.geodesic.render_identity import code_identity
    from simularity.ks.backend import native_engine_provenance
    from simularity.instruments.eht.riaf_fit import RiafNumerics,distinct_best,training_problem
    manifest,previous,_=verified_artifact(artifact,experiment,revision)
    if (manifest["native"]!=native_engine_provenance()
            or manifest["code_digest"]!=code_identity(domains=("transfer","ks","instruments"))):
        raise ValueError("installed application does not match the training runtime")
    original=previous["manifest"]
    if digest(original)!=previous["manifest_sha256"]:
        raise ValueError("training report manifest hash mismatch")
    options=original["configuration"]["experiment"]
    n=RiafNumerics(**options["numerics"])
    if n.size!=128 or n.fov_m!=24.:
        raise ValueError("expected the predeclared 128-square refinement")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    # Existing exact training arrays may be read but new arrays are saved
    # to the same artifact cache outside Git.
    cache=Path(artifact)/"cache"
    def build(numerics):
        return training_problem(training,cache,model_revision=revision,numerics=numerics,
                                pole=options["pole"],magnetic_geometry=options["magnetic_geometry"],
                                fractional_systematic=options["fractional_systematic"],
                                log_gain_sigma=options["log_gain_sigma"])
    old=build(n)
    if old.manifest!=original:
        raise ValueError("recreated training problem differs from source manifest")
    candidates=distinct_best(previous["trials"],old.parameters,3)
    points=[t["parameters"] for t in candidates]
    if not points or any(v!=0 for p in points for k,v in p.items() if k.startswith("gain_")):
        raise ValueError("convergence candidates must have fixed unity gains")
    fine=build(replace(n,size=256))
    comparison=refinement_check(old,fine,points,max_objective_delta=MAX_OBJECTIVE_DELTA)
    write_report(output/"resolution.json",{
        "comparison":comparison, "selection":"three distinct best evaluated unity-gain training points",
        "source_refinement_sha256":hashlib.sha256((Path(artifact)/"refine-unity.json").read_bytes()).hexdigest(),
        "source_attempts":[{"success":a["success"],"message":a["message"]} for a in previous["attempts"]],
        **fine.report()})
    if not comparison["fine_ranking"]:
        write_report(output/"controls-skipped.json",{"reason":"no valid 256-square candidate"})
        return
    point=points[comparison["fine_ranking"][0]]
    # Test domain extent at equal angular pixel spacing, and integration
    # tolerance separately. No fitting or changing parameters in either.
    for label,numerics in (
        ("fov",replace(n,size=320,fov_m=30.)),
        ("tolerance",replace(n,size=256,rtol=n.rtol/10,atol=n.atol/10))):
        tested=build(numerics)
        result=refinement_check(fine,tested,[point],max_objective_delta=MAX_OBJECTIVE_DELTA)
        write_report(output/f"{label}.json",{"comparison":result,**tested.report()})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact",type=Path,required=True)
    parser.add_argument("--experiment",choices=FAMILIES,required=True)
    parser.add_argument("--revision",required=True)
    parser.add_argument("--prepare",type=Path)
    parser.add_argument("--training",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args(argv)
    if args.prepare:
        if args.training or args.output:
            parser.error("prepare and convergence are separate commands")
        print(prepare(args.artifact,args.experiment,args.revision,args.prepare))
    else:
        if not args.training or not args.output:
            parser.error("training directory and new output directory required")
        run(args.artifact,args.experiment,args.revision,args.training,args.output)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
