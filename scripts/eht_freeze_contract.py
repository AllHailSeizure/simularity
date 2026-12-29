"""Hash-locked training/validation/final selection receipts.

No model evaluation occurs in this module. Receipts defend against
accidental changes and audit the ordering of research decisions. They
are content hashes, not signatures against an adversarial operator.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from simularity.inference import digest, write_report
from simularity.instruments.eht.catalog import products


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def envelope(kind,payload):
    body={"schema":1,"kind":kind,"payload":payload}
    return {**body,"sha256":digest(body)}


def verify_envelope(body,kind):
    if set(body)!={"schema","kind","payload","sha256"}:
        raise ValueError("invalid receipt fields")
    payload={k:body[k] for k in ("schema","kind","payload")}
    if body["schema"]!=1 or body["kind"]!=kind or digest(payload)!=body["sha256"]:
        raise ValueError(f"{kind} receipt identity mismatch")
    return body["payload"]


def data_identity(role):
    return [{"filename":p.filename,"sha256":p.sha256,"frequency_ghz":p.frequency_ghz}
            for p in products(role=role)]


def evaluation_policy(fractional_systematic):
    if not math.isfinite(fractional_systematic) or fractional_systematic<0:
        raise ValueError("invalid frozen systematic floor")
    # Deliberately no calibration refit on held-out products. A comparison
    # with free gains would be a different protocol, not this receipt.
    return {"primary_only":True,"log_gain_policy":"fixed_zero_unseen_session",
            "fractional_systematic":fractional_systematic,
            "likelihood":"Rice amplitude and edge-disjoint conditional circular closure",
            "validation_selection":"lowest finite validation data NLL on identical rows"}


def freeze_physical(report_path,*,label,trial_index,numerical_qualification,notes):
    report=load_json(report_path)
    manifest=report["manifest"]
    if digest(manifest)!=report.get("manifest_sha256"):
        raise ValueError("training manifest hash mismatch")
    expected={d["sha256"] for d in data_identity("train")}
    data=manifest["datasets"]
    if ({d["sha256"] for d in data}!=expected or len(data)!=len(expected)
            or any(d["role"]!="train" for d in data)):
        raise ValueError("training report must use the exact frozen primary training data")
    trials=report["trials"]
    if not 0<=trial_index<len(trials):
        raise ValueError("invalid selected trial index")
    trial=trials[trial_index]
    if not trial["valid"] or not math.isfinite(trial["data_nll"]):
        raise ValueError("a frozen candidate must be an actually evaluated finite training point")
    kind="riaf" if manifest["model"]["name"].startswith("analytic-riaf-") else (
          "grmhd" if manifest["model"]["name"].startswith("kharma-v3-") else None)
    if kind is None: raise ValueError("unknown physical model family")
    cfg=manifest["configuration"]
    assumptions=cfg["experiment"] if kind=="riaf" else cfg
    return envelope("frozen-candidate",{
        "label":label,"model_kind":kind,"training_file_sha256":file_sha(report_path),
        "training_manifest":manifest,"training_manifest_sha256":report["manifest_sha256"],
        "selected_trial_index":trial_index,"selected_trial":trial,
        "numerical_qualification":numerical_qualification,"notes":notes,
        "evaluation_policy":evaluation_policy(assumptions["fractional_systematic"])})


def freeze_geometry(report_paths,*,label,source_revision,source_digest,notes):
    reports=[load_json(p) for p in report_paths]
    if not reports: raise ValueError("at least one geometric training report required")
    expected={d["sha256"] for d in data_identity("train")}
    floor=reports[0]["fractional_systematic"]
    gain_width=reports[0]["log_gain_sigma"]
    attempts=[]
    for path,report in zip(report_paths,reports):
        if ({p["sha256"] for p in report["data"]}!=expected or len(report["data"])!=len(expected)
                or report["fractional_systematic"]!=floor or report["log_gain_sigma"]!=gain_width):
            raise ValueError("geometric training reports use different data or noise assumptions")
        for i,attempt in enumerate(report["attempts"]):
            if math.isfinite(attempt["nll"]):
                attempts.append((attempt["nll"],file_sha(path),i,attempt))
    if not attempts: raise ValueError("all geometry attempts failed")
    _,sha,index,selected=min(attempts,key=lambda a:a[0])
    return envelope("frozen-candidate",{
        "label":label,"model_kind":"geometry","training_file_sha256":sha,
        "training_attempt_index":index,"selected_attempt":selected,
        "training_files_sha256":[file_sha(p) for p in report_paths],
        "source_revision":source_revision,"source_digest":source_digest,
        "numerical_qualification":"analytic geometric control",
        "notes":notes,"evaluation_policy":evaluation_policy(floor)})


def freeze_baseline(fields, report_path, *, label, source_revision, source_digest,
                    fractional_systematic):
    """Freeze the previously reproduced *static* 230 GHz comparison image.

    The report is #225's corrected 512-square rerun, not the historical
    orientation-bugged result. No observed visibility or heldout product is
    read here. The fixed compact scale is inherited from the original control.
    """
    report=load_json(report_path)
    expected=next(p for p in products(role="train") if p.session=="101")
    cfg=report["config"]
    if (report["data_sha256"]!=expected.sha256 or cfg["size"]!=512
            or cfg["nu_obs_hz"]!=230e9 or cfg["spin"]!=.94
            or cfg["inclination_deg"]!=163. or cfg["fov_m"]!=24.
            or not math.isclose(report["raw_jy"],.38392016603740986,rel_tol=1e-8)
            or not math.isclose(report["scale"]*report["raw_jy"],.5,rel_tol=1e-10)):
        raise ValueError("baseline must reproduce corrected M7 / #225 configuration")
    return envelope("frozen-candidate",{
        "label":label,"model_kind":"baseline","source_revision":source_revision,
        "source_digest":source_digest,"fields_sha256":file_sha(fields),
        "report_sha256":file_sha(report_path),"baseline_report":report,
        "numerical_qualification":"fixed 512-square corrected M7 template",
        "notes":"Fixed 230 GHz compact template sampled at each observed baseline; "
                "small frequency offset is an explicit achromatic approximation, not a new fit.",
        "evaluation_policy":evaluation_policy(fractional_systematic)})


def score_receipt(candidate,role,results,total_nll,*,raw_prediction_sha256,details=None,reason=None):
    p=verify_envelope(candidate,"frozen-candidate")
    if role not in ("validation","heldout","external"):
        raise ValueError("prediction role must not be training")
    valid=reason is None
    if valid and (total_nll is None or not math.isfinite(total_nll) or not raw_prediction_sha256):
        raise ValueError("nonfinite candidate prediction or missing raw artifact")
    if not valid and (total_nll is not None or raw_prediction_sha256 is not None):
        raise ValueError("invalid prediction must not claim a complete score")
    return envelope("observation-score",{
        "candidate_sha256":candidate["sha256"],"label":p["label"],"role":role,
        "evaluation_policy":p["evaluation_policy"],"data":data_identity(role),
        "valid":valid,"invalid_reason":reason,"data_nll":total_nll,"raw_prediction_sha256":raw_prediction_sha256,
        "per_product":results,"details":details})


def freeze_candidate_set(candidates):
    """Commit all training-selected candidates before any validation score."""
    mapping={}
    policy=None
    for candidate in candidates:
        c=verify_envelope(candidate,"frozen-candidate")
        if candidate["sha256"] in mapping or c["label"] in mapping.values():
            raise ValueError("duplicate frozen candidate or label")
        mapping[candidate["sha256"]]=c["label"]
        if policy is None:
            policy=c["evaluation_policy"]
        if c["evaluation_policy"]!=policy:
            raise ValueError("candidate policies differ")
    if not mapping:
        raise ValueError("no frozen candidates")
    return envelope("candidate-set",{"candidates":mapping,"evaluation_policy":policy})

def freeze_final(candidates,validation_reports):
    """Lock every candidate and the comparison decision BEFORE heldout scoring."""
    c_by_id={}
    policy=None
    for c in candidates:
        p=verify_envelope(c,"frozen-candidate")
        key=c["sha256"]
        if key in c_by_id: raise ValueError("duplicate candidate")
        c_by_id[key]=p["label"]
        if policy is None: policy=p["evaluation_policy"]
        if p["evaluation_policy"]!=policy:
            raise ValueError("candidate policies differ")
    if not c_by_id: raise ValueError("no frozen candidates")
    scored={}
    for v in validation_reports:
        p=verify_envelope(v,"observation-score")
        key=p["candidate_sha256"]
        if (key not in c_by_id or key in scored or p["label"]!=c_by_id[key]
                or p["role"]!="validation" or p["data"]!=data_identity("validation")
                or p["evaluation_policy"]!=policy
                or (p["valid"] and (p["data_nll"] is None or not math.isfinite(p["data_nll"])))
                or (not p["valid"] and (p["data_nll"] is not None or not p["invalid_reason"]))):
            raise ValueError("validation receipts do not match the frozen candidate set")
        scored[key]={"validation_sha256":v["sha256"],"data_nll":p["data_nll"],
                     "valid":p["valid"],"invalid_reason":p["invalid_reason"]}
    if set(scored)!=set(c_by_id): raise ValueError("each frozen candidate needs a validation score")
    rank=sorted((k for k in scored if scored[k]["valid"]),key=lambda k:(scored[k]["data_nll"],k))
    if not rank: raise ValueError("no eligible finite validation candidate")
    return envelope("final-selection",{
        "candidates":c_by_id,"validation":scored,"validation_ranking":rank,
        "validation_winner":rank[0],"evaluation_policy":policy})


def require_prediction_lock(candidate,role,final=None):
    c=verify_envelope(candidate,"frozen-candidate")
    if role=="validation":
        if final is not None:
            raise ValueError("validation runs precede final selection")
        return
    if role not in ("heldout","external") or final is None:
        raise ValueError("heldout/external prediction requires frozen final selection")
    f=verify_envelope(final,"final-selection")
    if (candidate["sha256"] not in f["candidates"]
            or not f["validation"][candidate["sha256"]]["valid"]
            or f["evaluation_policy"]!=c["evaluation_policy"]):
        raise ValueError("candidate is not present in final locked comparison")
