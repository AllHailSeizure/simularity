"""Held-out experiment receipts and leakage gates."""
from copy import deepcopy
import json
import pytest

from scripts.eht_freeze_contract import (
    data_identity,envelope,evaluation_policy,freeze_final,freeze_geometry,
    freeze_physical,require_prediction_lock,score_receipt,verify_envelope,
)
from simularity.inference import digest


def candidate(label="one",floor=.02):
    return envelope("frozen-candidate",{"label":label,"evaluation_policy":evaluation_policy(floor)})


def test_candidate_tampering_and_holdout_gate():
    c=candidate()
    require_prediction_lock(c,"validation")
    with pytest.raises(ValueError,match="final selection"):
        require_prediction_lock(c,"heldout")
    with pytest.raises(ValueError): require_prediction_lock(c,"train")
    tampered=deepcopy(c)
    tampered["payload"]["label"]="altered"
    with pytest.raises(ValueError,match="identity mismatch"):
        verify_envelope(tampered,"frozen-candidate")


def test_final_lock_requires_all_validation_scores_and_uses_same_policy():
    a,b=candidate("analytic"),candidate("ring")
    va=score_receipt(a,"validation",[],10.,raw_prediction_sha256="a"*64)
    vb=score_receipt(b,"validation",[],5.,raw_prediction_sha256="b"*64)
    with pytest.raises(ValueError,match="each frozen candidate"): freeze_final([a,b],[va])
    f=freeze_final([a,b],[va,vb])
    assert f["payload"]["validation_winner"]==b["sha256"]
    for c in (a,b):
        for role in ("heldout","external"): require_prediction_lock(c,role,f)
    with pytest.raises(ValueError):require_prediction_lock(candidate("new"),"external",f)
    with pytest.raises(ValueError):freeze_final([a,candidate("other",.05)],[va,vb])
    with pytest.raises(ValueError):freeze_final([a,b],[va,score_receipt(b,"heldout",[],1.,raw_prediction_sha256="c"*64)])


def test_invalid_receipt_cannot_win_or_enter_final_comparison():
    a,b=candidate("valid"),candidate("invalid")
    va=score_receipt(a,"validation",[],5.,raw_prediction_sha256="a"*64)
    vb=score_receipt(b,"validation",[],None,raw_prediction_sha256=None,reason="cold regime")
    f=freeze_final([a,b],[va,vb])
    assert f["payload"]["validation_winner"]==a["sha256"]
    assert f["payload"]["validation"][b["sha256"]]["invalid_reason"]=="cold regime"
    with pytest.raises(ValueError,match="not present"):require_prediction_lock(b,"heldout",f)


def test_freeze_physical_only_verified_primary_training_manifest(tmp_path):
    manifest={"model":{"name":"analytic-riaf-south-toroidal"},
              "datasets":[{"sha256":p["sha256"],"role":"train"} for p in data_identity("train")],
              "configuration":{"experiment":{"fractional_systematic":.02}}}
    report={"manifest":manifest,"manifest_sha256":digest(manifest),
            "trials":[{"valid":True,"data_nll":3.,"parameters":{"spin":.5}}]}
    path=tmp_path/"fit.json";path.write_text(json.dumps(report))
    frozen=freeze_physical(path,label="RIAF",trial_index=0,numerical_qualification="exploratory",notes="test")
    assert verify_envelope(frozen,"frozen-candidate")["selected_trial"]["parameters"]["spin"]==.5
    manifest["datasets"][0]["role"]="heldout";report["manifest_sha256"]=digest(manifest)
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match="training data"):
        freeze_physical(path,label="RIAF",trial_index=0,numerical_qualification="exploratory",notes="test")
    report["manifest_sha256"]="0"*64
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match="hash mismatch"):
        freeze_physical(path,label="RIAF",trial_index=0,numerical_qualification="exploratory",notes="test")


def test_freeze_geometry_all_attempts_same_training_and_prior(tmp_path):
    paths=[]
    for i,score in enumerate([3.,1.]):
        p=tmp_path/f"run{i}.json"
        p.write_text(json.dumps({"data":data_identity("train"),"fractional_systematic":.02,
                   "log_gain_sigma":.1,"attempts":[{"nll":score,"success":i==0,"parameters":{"x":i}}]}))
        paths.append(p)
    c=freeze_geometry(paths,label="ring",source_revision="a"*40,source_digest="b"*64,notes="test")
    assert c["payload"]["selected_attempt"]["parameters"]["x"]==1
    assert not c["payload"]["selected_attempt"]["success"]
    r=json.loads(paths[1].read_text());r["log_gain_sigma"]=0.
    paths[1].write_text(json.dumps(r))
    with pytest.raises(ValueError,match="different data or noise"):
        freeze_geometry(paths,label="ring",source_revision="a"*40,source_digest="b"*64,notes="test")

def test_corrected_baseline_identity_is_frozen(tmp_path):
    from scripts.eht_freeze_contract import freeze_baseline,file_sha
    from simularity.instruments.eht.catalog import products
    expected=next(p for p in products(role="train") if p.session=="101")
    report={"data_sha256":expected.sha256,"config":{"size":512,"nu_obs_hz":230e9,
            "spin":.94,"inclination_deg":163.,"fov_m":24.},
            "raw_jy":.38392016603740986,"scale":1.302354093979213}
    source=tmp_path/"report.json"; source.write_text(json.dumps(report))
    fields=tmp_path/"fields.npz";fields.write_bytes(b"test field archive")
    c=freeze_baseline(fields,source,label="corrected M7",source_revision="a"*40,
                      source_digest="b"*64,fractional_systematic=.02)
    assert c["payload"]["fields_sha256"]==file_sha(fields)
    assert c["payload"]["model_kind"]=="baseline"
    report["config"]["size"]=256;source.write_text(json.dumps(report))
    with pytest.raises(ValueError,match="corrected M7"):
        freeze_baseline(fields,source,label="bad",source_revision="a"*40,
                       source_digest="b"*64,fractional_systematic=.02)
