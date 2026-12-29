"""Fixed-parameter RIAF numerical convergence on training data only."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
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


def followup_point(control, refinement_sha, original, fine_manifest, points, digest):
    """Identify the best finite 256-square point from the exact prior study."""
    if (control["source_refinement_sha256"] != refinement_sha
            or control["manifest"] != fine_manifest
            or control["manifest_sha256"] != digest(fine_manifest)):
        raise ValueError("prior resolution provenance mismatch")
    comparison=control["comparison"]
    if (comparison["coarse_manifest_sha256"] != digest(original)
            or comparison["fine_manifest_sha256"] != digest(fine_manifest)
            or comparison["max_objective_delta"] != MAX_OBJECTIVE_DELTA):
        raise ValueError("prior resolution comparison mismatch")
    rows=comparison["rows"]
    if len(rows) != len(points) or any(
        row["coarse"]["parameters"] != point or row["fine"]["parameters"] != point
        for row,point in zip(rows,points,strict=True)
    ):
        raise ValueError("prior resolution candidate mismatch")
    finite=[i for i,row in enumerate(rows) if row["fine"]["valid"]
            and row["fine"]["objective"] is not None
            and math.isfinite(row["fine"]["objective"])]
    ranking=sorted(finite,key=lambda i:rows[i]["fine"]["objective"])
    if not ranking or ranking != comparison["fine_ranking"]:
        raise ValueError("prior resolution ranking is not valid")
    return points[ranking[0]],rows[ranking[0]]["fine"]["objective"]


def followup_chain(first_raw, second_raw, refinement_sha, original, manifest256,
                   manifest512, points, digest):
    """Verify that the 512-square point is the one selected at 256 square."""
    first=json.loads(first_raw)
    second=json.loads(second_raw)
    point,_=followup_point(first,refinement_sha,original,manifest256,points,digest)
    if second.get("previous_resolution_sha256") != hashlib.sha256(first_raw).hexdigest():
        raise ValueError("512-square control does not identify its 256-square predecessor")
    return followup_point(second,refinement_sha,manifest256,manifest512,[point],digest)


def run(artifact,experiment,revision,training,output,prior_resolution=None,second_resolution=None):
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
    refinement_sha=hashlib.sha256((Path(artifact)/"refine-unity.json").read_bytes()).hexdigest()
    selection="three distinct best evaluated unity-gain training points"
    provenance={}
    if second_resolution is not None and prior_resolution is None:
        raise ValueError("both previous resolution reports are required")
    size=256
    if prior_resolution is not None:
        raw=Path(prior_resolution).read_bytes()
        control=json.loads(raw)
        old=build(replace(n,size=256))
        point,expected=followup_point(control,refinement_sha,original,old.manifest,points,digest)
        size=512
        if second_resolution is not None:
            first_manifest=old.manifest
            raw512=Path(second_resolution).read_bytes()
            old=build(replace(n,size=512))
            point,expected=followup_chain(raw,raw512,refinement_sha,original,
                                         first_manifest,old.manifest,points,digest)
            provenance["initial_resolution_sha256"]=hashlib.sha256(raw).hexdigest()
            raw=raw512
            size=1024
        points=[point]
        reproduced=old.physical_trial(point)
        if (not reproduced.valid or reproduced.objective is None
                or not math.isfinite(reproduced.objective)
                or abs(reproduced.objective-expected)>1e-6):
            raise ValueError(f"prior {size//2}-square objective did not reproduce")
        selection=f"best finite 256-square point, held fixed at {size} square"
        provenance.update({"previous_resolution_sha256":hashlib.sha256(raw).hexdigest(),
                           "reproduced_previous_objective":reproduced.objective})
    fine=build(replace(n,size=size))
    comparison=refinement_check(old,fine,points,max_objective_delta=MAX_OBJECTIVE_DELTA)
    write_report(output/"resolution.json",{
        "comparison":comparison, "selection":selection,
        "source_refinement_sha256":refinement_sha, **provenance,
        "source_attempts":[{"success":a["success"],"message":a["message"]} for a in previous["attempts"]],
        **fine.report()})
    if not comparison["fine_ranking"]:
        write_report(output/"controls-skipped.json",{"reason":f"no valid {size}-square candidate"})
        return
    if prior_resolution is not None and not comparison["passed"]:
        write_report(output/"controls-skipped.json",{"reason":f"{size}-square resolution gate failed"})
        return
    point=points[comparison["fine_ranking"][0]]
    # Test domain extent at equal angular pixel spacing, and integration
    # tolerance separately. No fitting or changing parameters in either.
    for label,numerics in (
        ("fov",replace(n,size=size*5//4,fov_m=30.)),
        ("tolerance",replace(n,size=size,rtol=n.rtol/10,atol=n.atol/10))):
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
    parser.add_argument("--prior-resolution",type=Path)
    parser.add_argument("--second-resolution",type=Path)
    args=parser.parse_args(argv)
    if args.prepare:
        if args.training or args.output or args.prior_resolution or args.second_resolution:
            parser.error("prepare and convergence are separate commands")
        print(prepare(args.artifact,args.experiment,args.revision,args.prepare))
    else:
        if not args.training or not args.output:
            parser.error("training directory and new output directory required")
        run(args.artifact,args.experiment,args.revision,args.training,args.output,args.prior_resolution,args.second_resolution)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
