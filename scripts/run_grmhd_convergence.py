"""Fixed-parameter KHARMA numerical controls on the pinned training split."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path

from run_riaf_convergence import verified_artifact,prepare,GRMHD_MODELS,MAX_OBJECTIVE_DELTA
from run_eht_training_job import _fetch_snapshot


def matched_controls(old,fine,points):
    from simularity.inference import refinement_check
    rows=[]
    for point in points:
        try:
            result=refinement_check(old,fine,[point],max_objective_delta=MAX_OBJECTIVE_DELTA)
            rows.append(result["rows"][0])
        except RuntimeError as exc:
            # Older immutable training wheels may propagate this exact native
            # numerical failure, rather than returning an invalid Trial.
            if str(exc)!="optical-depth cutoff cannot be resolved":
                raise
            rows.append({"parameters":point,"coarse":None,"fine":None,
                         "objective_delta":None,"passed":False,
                         "reason":"numerical failure: "+str(exc)})
    valid=[i for i,r in enumerate(rows) if r["fine"] and r["fine"]["valid"]]
    rank=sorted(valid,key=lambda i:rows[i]["fine"]["objective"])
    return {"rows":rows,"passed":all(r["passed"] for r in rows),
            "max_objective_delta":MAX_OBJECTIVE_DELTA,"fine_ranking":rank}


def run(artifact,experiment,revision,training,output,snapshot_dir):
    from simularity.inference import digest,write_report
    from simularity.bl.geodesic.render_identity import code_identity
    from simularity.ks.backend import native_engine_provenance
    from simularity.instruments.eht.riaf_fit import RiafNumerics,distinct_best
    from simularity.instruments.eht.grmhd_fit import ensemble_training_problem
    from simularity.transfer.grmhd.ensemble_provenance import ensemble
    manifest,previous,_=verified_artifact(artifact,experiment,revision)
    if (manifest["native"]!=native_engine_provenance()
            or manifest["code_digest"]!=code_identity(domains=("transfer","ks","instruments"))):
        raise ValueError("installed runtime differs from training")
    original=previous["manifest"]
    if digest(original)!=previous["manifest_sha256"]:
        raise ValueError("training manifest checksum mismatch")
    opts=original["configuration"]
    n=RiafNumerics(**opts["numerics"])
    if n.size!=128 or n.fov_m!=24.:
        raise ValueError("expected original 128-square model")
    for snapshot in ensemble(opts["family"],opts["spin_label"]):
        _fetch_snapshot(snapshot,Path(snapshot_dir))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cache=Path(artifact)/"cache"
    def build(num,substeps=None):
        # Old exact training wheels did not expose this option. Match their
        # original manifest rather than fabricating a transfer refinement.
        transfer_kwargs=({"transfer_substeps":substeps if substeps is not None else opts["transfer_substeps"]}
                         if "transfer_substeps" in opts else {})
        return ensemble_training_problem(training,snapshot_dir,cache,
            model_revision=revision,numerics=num,family=opts["family"],spin_label=opts["spin_label"],
            pole=opts["pole"],fractional_systematic=opts["fractional_systematic"],
            log_gain_sigma=opts["log_gain_sigma"],shared_state=opts["shared_state"],**transfer_kwargs)
    old=build(n)
    if old.manifest!=original:
        raise ValueError("recreated training problem differs")
    best=distinct_best(previous["trials"],old.parameters,3)
    points=[t["parameters"] for t in best]
    if not points or any(v!=0 for p in points for k,v in p.items() if k.startswith("gain_")):
        raise ValueError("need valid fixed-unity training candidates")
    fine=build(replace(n,size=256))
    comparison=matched_controls(old,fine,points)
    write_report(output/"resolution.json",{
        "comparison":comparison,"selection":"three distinct best evaluated unity-gain training points",
        "source_attempts":[{"success":a["success"],"message":a["message"]} for a in previous["attempts"]],
        "source_refinement_sha256":hashlib.sha256((Path(artifact)/"refine-unity.json").read_bytes()).hexdigest(),
        **fine.report()})
    if not comparison["fine_ranking"]:
        write_report(output/"controls-skipped.json",{"reason":"no valid 256-square candidate"})
        return
    point=points[comparison["fine_ranking"][0]]
    del old
    for label,numerics in (("fov",replace(n,size=320,fov_m=30.)),
                           ("tolerance",replace(n,size=256,rtol=n.rtol/10,atol=n.atol/10))):
        tested=build(numerics)
        result=matched_controls(fine,tested,[point])
        write_report(output/f"{label}.json",{"comparison":result,**tested.report()})
        del tested
    if "transfer_substeps" not in opts:
        write_report(output/"transfer-controls-skipped.json",{
            "reason":"exact original training wheel does not expose explicit transfer substeps"})
        return
    base=opts["transfer_substeps"]
    previous_problem=fine
    for factor in (2,4):
        tested=build(replace(n,size=256),substeps=base*factor)
        result=matched_controls(previous_problem,tested,[point])
        write_report(output/f"transfer-substeps-{base*factor}.json",{
            "comparison":result,"fixed_parameters":point,
            "transfer_substeps":base*factor,**tested.report()})
        previous_problem=tested


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact",type=Path,required=True)
    p.add_argument("--experiment",choices=GRMHD_MODELS,required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--prepare",type=Path)
    p.add_argument("--training",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--snapshots",type=Path)
    a=p.parse_args(argv)
    if a.prepare:
        if a.training or a.output or a.snapshots:p.error("prepare is separate")
        print(prepare(a.artifact,a.experiment,a.revision,a.prepare))
    else:
        if not all((a.training,a.output,a.snapshots)):p.error("training, output and snapshots required")
        run(a.artifact,a.experiment,a.revision,a.training,a.output,a.snapshots)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
