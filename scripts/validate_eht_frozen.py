"""Freeze, independently validate and score locked EHT candidates.

Run the prediction command against the exact installed candidate runtime,
not an unrelated checkout. No optimizer is imported or called here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import numpy as np

from eht_freeze_contract import (freeze_physical,freeze_geometry,freeze_baseline,freeze_final,freeze_candidate_set,load_json,
                                 verify_envelope,require_prediction_lock,score_receipt,file_sha)
from simularity.inference import ModelIdentity,Parameter,write_report,canonical_json,digest,InvalidModelError
from simularity.render_cache import RenderCache
from simularity.bl.geodesic.render_identity import code_identity,source_commit
from simularity.ks.backend import native_engine_provenance
from simularity.instruments.eht.catalog import products
from simularity.instruments.eht.likelihood import ConditionalEHTLikelihood
from simularity.instruments.eht.diagnostics import amplitude_diagnostics,closure_diagnostics
from simularity.instruments.eht.geometric_fit import geometric_prediction


def _verify_runtime(manifest,configs):
    identity=ModelIdentity(**manifest["model"])
    actual=source_commit()
    if actual is not None and actual!=identity.revision:
        raise ValueError("prediction runtime source revision mismatch")
    engine=native_engine_provenance()
    source=code_identity(domains=("transfer","ks","instruments"))
    if engine["revision"]!=identity.engine_revision or any(
            cfg["engine"]!=engine or cfg["source_digest"]!=source for cfg in configs):
        raise ValueError("prediction runtime engine/source digest mismatch")
    return identity


def _score(table,likelihood,vis,raw_flux):
    try:
        result=likelihood.evaluate(vis)
    except RuntimeError as exc:
        if 'closure circular quadrature did not converge' in str(exc):
            raise InvalidModelError(str(exc)) from exc
        raise
    return result.amplitude_nll+result.closure_nll, {
        **asdict(result),"raw_compact_flux_jy":raw_flux,
        "amplitude_diagnostics":amplitude_diagnostics(table.records,vis),
        "closure_diagnostics":{k:v for k,v in closure_diagnostics(table.records,vis).items() if k!="rows"}}


def score_locked(candidate,*,role,final,directory,cache,snapshot_directory,prediction_path,baseline_fields=None):
    require_prediction_lock(candidate,role,final)
    c=verify_envelope(candidate,"frozen-candidate")
    floor=c["evaluation_policy"]["fractional_systematic"]
    if prediction_path.exists(): raise FileExistsError(prediction_path)
    kind=c["model_kind"]
    # Runtime identity checks precede loading any heldout product.
    if kind in ("geometry","baseline"):
        if (source_commit() is not None and source_commit()!=c["source_revision"]
                or code_identity(domains=("instruments",))!=c["source_digest"]):
            raise ValueError("geometric runtime revision/digest mismatch")
        params=c["selected_attempt"]["parameters"] if kind=="geometry" else None
        if kind=="baseline" and (baseline_fields is None or file_sha(baseline_fields)!=c["fields_sha256"]):
            raise ValueError("exact corrected baseline field archive required")
    else:
        from simularity.instruments.eht.riaf_fit import grid_at_distance
        from simularity.instruments.eht.visibility import sample_separable_visibility
        manifest=c["training_manifest"]
        if c["training_manifest_sha256"]!=digest(manifest):
            raise ValueError("frozen manifest hash mismatch")
        config_manifest=manifest["configuration"]
        kind_cfg=config_manifest["render_configurations"]
        identity=_verify_runtime(manifest,list(kind_cfg.values()))
        parameter_contract=tuple(Parameter(**p) for p in manifest["parameters"])
        params=c["selected_trial"]["parameters"]
    tables=[(p,p.load(directory)) for p in products(role=role)]
    if not tables: raise ValueError("empty observation role")
    results=[]
    predictions={}
    if kind=="geometry":
        scores=[]
        for p,t in tables:
            lk=ConditionalEHTLikelihood(t,fractional_systematic=floor)
            model=geometric_prediction(lk,params)
            nll,detail=_score(t,lk,model,params["flux_jy"])
            results.append({"session":p.session,"sha256":p.sha256,"data_nll":nll,"diagnostics":detail})
            predictions[p.filename]=model
            scores.append(nll)
        total=sum(scores)
        details={"kind":kind,"calibration":"unity station gains"}
    elif kind=="baseline":
        from simularity.instruments.eht.visibility import ImageGrid,sample_separable_visibility
        report=c["baseline_report"]
        with np.load(baseline_fields,allow_pickle=False) as a:
            raw=a["raw_jy"]
            x,y=a["x_rad"],a["y_rad"]
        if (raw.shape!=(512,512) or x.shape!=(512,) or y.shape!=(512,)
                or np.any(raw<0) or not np.all(np.isfinite(raw))
                or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                or not math.isclose(float(raw.sum()),report["raw_jy"],rel_tol=1e-10)):
            raise ValueError("baseline archive does not reproduce frozen field metadata")
        grid=ImageGrid(raw*report["scale"],x,y,report["pixel_rad"],report["fov_rad"])
        scores=[]
        for p,t in tables:
            lk=ConditionalEHTLikelihood(t,fractional_systematic=floor)
            model=sample_separable_visibility(grid,lk.u,lk.v,position_angle_rad=0.)
            nll,detail=_score(t,lk,model,float(raw.sum()))
            results.append({"session":p.session,"sha256":p.sha256,"data_nll":nll,"diagnostics":detail})
            predictions[p.filename]=model;scores.append(nll)
        total=sum(scores)
        details={"kind":kind,"calibration":"fixed historical compact scale, unity station gains",
                 "frequency_policy":"static 230 GHz template, approximate near-band comparison"}
    elif kind=="riaf":
        from simularity.instruments.eht.riaf_fit import render_riaf_fields
        base=next(iter(kind_cfg.values()))
        scores=[]
        for p,t in tables:
            cfg={**base,"frequency_hz":p.frequency_ghz*1e9}
            arrays,key=RenderCache(cache,identity,parameter_contract,cfg,render_riaf_fields).get(params)
            grid=grid_at_distance(arrays,params["distance_mpc"])
            lk=ConditionalEHTLikelihood(t,fractional_systematic=floor)
            model=sample_separable_visibility(grid,lk.u,lk.v,position_angle_rad=params["pa_rad"])
            nll,detail=_score(t,lk,model,grid.total_flux_jy)
            results.append({"session":p.session,"sha256":p.sha256,"data_nll":nll,
                            "render":key,"diagnostics":detail})
            predictions[p.filename]=model;scores.append(nll)
        total=sum(scores)
        details={"kind":kind,"calibration":"unity station gains"}
    elif kind=="grmhd":
        from simularity.instruments.eht.grmhd_fit import _render,mixture_nll
        from simularity.transfer.grmhd.ensemble_provenance import ensemble
        if snapshot_directory is None: raise ValueError("exact snapshot directory required")
        snaps=ensemble(config_manifest["family"],config_manifest["spin_label"])
        if canonical_json([asdict(s) for s in snaps])!=canonical_json(config_manifest["snapshots"]):
            raise ValueError("frozen ensemble metadata differs from runtime")
        likelihoods=[ConditionalEHTLikelihood(t,fractional_systematic=floor) for _,t in tables]
        scores=np.empty((len(snaps),len(tables)))
        for i,snap in enumerate(snaps):
            dump=snap.load(snapshot_directory)
            for j,(p,t) in enumerate(tables):
                cfg={**kind_cfg[f"{i}:0"],"frequency_hz":p.frequency_ghz*1e9}
                arrays,key=RenderCache(cache,identity,parameter_contract,cfg,
                    lambda physical,config:_render(dump,physical,config)).get(params)
                grid=grid_at_distance(arrays,params["distance_mpc"])
                lk=likelihoods[j]
                model=sample_separable_visibility(grid,lk.u,lk.v,position_angle_rad=params["pa_rad"])
                nll,detail=_score(t,lk,model,grid.total_flux_jy)
                scores[i,j]=nll
                results.append({"snapshot":snap.sha256,"time":snap.time,"session":p.session,
                                "sha256":p.sha256,"data_nll":nll,"render":key,"diagnostics":detail})
                predictions[f"{snap.sha256}_{p.filename}"]=model
        independent,weights=mixture_nll(scores)
        shared,shared_weights=mixture_nll(scores,shared_state=True)
        total=shared if config_manifest["shared_state"] else independent
        details={"kind":kind,"calibration":"unity station gains","score_matrix":scores.tolist(),
                 "session_mixture_nll":independent,"shared_state_nll":shared,
                 "session_weights":weights.tolist(),"shared_weights":shared_weights.tolist()}
    else:
        raise ValueError("unsupported locked model kind")
    prediction_path.parent.mkdir(parents=True,exist_ok=True)
    with prediction_path.open("xb") as handle:
        np.savez_compressed(handle,**predictions)
    return score_receipt(candidate,role,results,total,raw_prediction_sha256=file_sha(prediction_path),
                         details=details)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("freeze-physical")
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--label",required=True)
    p.add_argument("--trial-index",type=int,required=True)
    p.add_argument("--qualification",required=True)
    p.add_argument("--notes",required=True)
    p.add_argument("--output",type=Path,required=True)
    g=sub.add_parser("freeze-geometry")
    g.add_argument("--reports",type=Path,nargs="+",required=True)
    g.add_argument("--label",required=True)
    g.add_argument("--source-revision",required=True)
    g.add_argument("--notes",required=True)
    g.add_argument("--output",type=Path,required=True)
    b=sub.add_parser("freeze-baseline")
    b.add_argument("--fields",type=Path,required=True)
    b.add_argument("--report",type=Path,required=True)
    b.add_argument("--label",required=True)
    b.add_argument("--source-revision",required=True)
    b.add_argument("--fractional-systematic",type=float,required=True)
    b.add_argument("--output",type=Path,required=True)
    s=sub.add_parser("score")
    s.add_argument("--candidate",type=Path,required=True)
    s.add_argument("--role",choices=("validation","heldout","external"),required=True)
    s.add_argument("--final",type=Path)
    s.add_argument("--directory",type=Path,required=True)
    s.add_argument("--cache",type=Path,required=True)
    s.add_argument("--snapshots",type=Path)
    s.add_argument("--baseline-fields",type=Path)
    s.add_argument("--predictions",type=Path,required=True)
    s.add_argument("--output",type=Path,required=True)
    k=sub.add_parser("freeze-set")
    k.add_argument("--candidates",type=Path,nargs="+",required=True)
    k.add_argument("--output",type=Path,required=True)
    f=sub.add_parser("freeze-final")
    f.add_argument("--candidates",type=Path,nargs="+",required=True)
    f.add_argument("--validation-reports",type=Path,nargs="+",required=True)
    f.add_argument("--output",type=Path,required=True)
    a=parser.parse_args(argv)
    if a.output.exists(): parser.error("output must be new")
    if a.command=="freeze-physical":
        result=freeze_physical(a.report,label=a.label,trial_index=a.trial_index,
                              numerical_qualification=a.qualification,notes=a.notes)
    elif a.command=="freeze-geometry":
        actual=source_commit()
        if actual is not None and actual!=a.source_revision:
            parser.error("geometry source revision differs from runtime")
        result=freeze_geometry(a.reports,label=a.label,source_revision=a.source_revision,
                    source_digest=code_identity(domains=("instruments",)),notes=a.notes)
    elif a.command=="freeze-baseline":
        actual=source_commit()
        if actual is not None and actual!=a.source_revision:
            parser.error("baseline scoring source revision differs from runtime")
        result=freeze_baseline(a.fields,a.report,label=a.label,
                    source_revision=a.source_revision,source_digest=code_identity(domains=("instruments",)),
                    fractional_systematic=a.fractional_systematic)
    elif a.command=="freeze-set":
        result=freeze_candidate_set([load_json(p) for p in a.candidates])
    elif a.command=="freeze-final":
        result=freeze_final([load_json(p) for p in a.candidates],
                            [load_json(p) for p in a.validation_reports])
    else:
        candidate=load_json(a.candidate)
        final=load_json(a.final) if a.final else None
        try:
            result=score_locked(candidate,role=a.role,final=final,directory=a.directory,
                                cache=a.cache,snapshot_directory=a.snapshots,prediction_path=a.predictions,baseline_fields=a.baseline_fields)
        except InvalidModelError as exc:
            # Only declared physical/numerical rejects become invalid receipts.
            # Missing bytes and unexpected software failures still block the run.
            result=score_receipt(candidate,a.role,[],None,raw_prediction_sha256=None,reason=str(exc))
    write_report(a.output,result)
    print(result["kind"],result["sha256"])
    return 0


if __name__=="__main__":
    raise SystemExit(main())
