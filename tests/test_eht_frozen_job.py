"""Frozen observation runner guards; no actual unseen data read."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import run_eht_frozen_job as runner
from eht_freeze_contract import envelope, evaluation_policy, freeze_final, score_receipt, freeze_candidate_set


def candidate(label):
    return envelope("frozen-candidate", {"label": label, "evaluation_policy": evaluation_policy(.02)})


def test_prevalidation_set_must_match_final_lock():
    a, b = candidate("ring"), candidate("riaf")
    s = freeze_candidate_set([a,b])
    assert runner.verify_set(a, s, "validation", None)["label"] == "ring"
    with pytest.raises(ValueError, match="outside"):
        runner.verify_set(candidate("new"), s, "validation", None)
    va = score_receipt(a, "validation", [], 3., raw_prediction_sha256="a"*64)
    vb = score_receipt(b, "validation", [], 5., raw_prediction_sha256="b"*64)
    f = freeze_final([a, b], [va, vb])
    runner.verify_set(b, s, "external", f)
    with pytest.raises(ValueError, match="differs from pre-validation"):
        runner.verify_set(a, s, "heldout", freeze_final([a], [va]))


def test_runtime_artifact_pins_wheel_and_requirements(tmp_path):
    wheel = tmp_path / "wheel" / "simularity-test.whl"
    wheel.parent.mkdir()
    wheel.write_bytes(b"training runtime")
    checksum = hashlib.sha256(wheel.read_bytes()).hexdigest()
    (tmp_path / "wheel-sha256.txt").write_text(checksum + " " + wheel.name)
    (tmp_path / "job-manifest.json").write_text(json.dumps({"experiment": "geometry", "revision": "a"*40}))
    versions = tmp_path / "runtime-versions.txt"
    versions.write_text("numpy==1.2.3\nsimularity @ file:///training/" + wheel.name + "#sha256=" + checksum)
    requirements = tmp_path / "requirements.txt"
    runner.prepare(tmp_path, "geometry", "a"*40, requirements)
    assert requirements.read_text() == "numpy==1.2.3\n"
    with pytest.raises(ValueError, match="identity mismatch"):
        runner.prepare(tmp_path, "geometry", "b"*40, requirements)
    wheel.write_bytes(b"altered")
    with pytest.raises(ValueError, match="wheel checksum"):
        runner.prepare(tmp_path, "geometry", "a"*40, requirements)
    wheel.write_bytes(b"training runtime")
    versions.write_text("numpy>=1.2.3\n")
    with pytest.raises(ValueError, match="non-pinned dependency"):
        runner.prepare(tmp_path, "geometry", "a"*40, requirements)
    versions.write_text("numpy==1.2.3\n")
    with pytest.raises(ValueError, match="provenance entry"):
        runner.prepare(tmp_path, "geometry", "a"*40, requirements)


def test_frozen_set_rejects_duplicate_labels_and_policies():
    a = candidate("ring")
    with pytest.raises(ValueError, match="duplicate"):
        freeze_candidate_set([a, a])
    other = envelope("frozen-candidate", {"label": "riaf", "evaluation_policy": evaluation_policy(.01)})
    with pytest.raises(ValueError, match="policies"):
        freeze_candidate_set([a,other])


def test_wrong_set_rejected_before_artifact_or_data_access(tmp_path):
    a,b = candidate("ring"), candidate("riaf")
    # There is no artifact directory or observation directory. The locked
    # candidate check must stop before any source restore or unseen data fetch.
    with pytest.raises(ValueError, match="outside"):
        runner.run(tmp_path / "missing", "geometry", "a"*40, tmp_path,
                   b,freeze_candidate_set([a]),"validation",None)
    assert not list(tmp_path.iterdir())


def test_exact_resolution_report_and_trial_bound_to_original(tmp_path,monkeypatch):
    from eht_freeze_contract import data_identity, freeze_physical
    from simularity.inference import digest
    from simularity.bl.geodesic import render_identity
    from simularity.ks import backend
    import validate_eht_frozen as validate
    monkeypatch.setattr(render_identity,"code_identity",lambda **kwargs:"code")
    monkeypatch.setattr(backend,"native_engine_provenance",lambda:{"revision":"engine"})
    monkeypatch.setattr(validate,"_verify_runtime",lambda *args:None)
    artifact={"revision":"a"*40,"native":{"revision":"engine"},"code_digest":"code"}
    def manifest(size):
        return {"model":{"revision":"a"*40,"name":"analytic-riaf-north-toroidal"},
                "datasets":[{**p,"role":"train"} for p in data_identity("train")],
                "configuration":{"experiment":{"fractional_systematic":.02},
                                 "render_configurations":{"training":{"size":size}}}}
    def trial(score):
        return {"valid":True,"data_nll":score,"parameters":{"spin":.5}}
    old=tmp_path/"refine-unity.json"
    m=manifest(128)
    old.write_text(json.dumps({"manifest":m,"manifest_sha256":digest(m),"trials":[trial(1.)]}))
    fine=tmp_path/"resolution.json"
    m=manifest(256)
    t=trial(2.)
    report={"manifest":m,"manifest_sha256":digest(m),"source_refinement_sha256":runner.sha(old),
            "trials":[t],"comparison":{"fine_ranking":[0],"rows":[{"fine":t}]}}
    fine.write_text(json.dumps(report))
    c=freeze_physical(fine,label="physical",trial_index=0,numerical_qualification="test",notes="test")["payload"]
    runner.verify_source(c,tmp_path,artifact,fine)
    with pytest.raises(ValueError,match="report required"):
        runner.verify_source(c,tmp_path,artifact)
    with pytest.raises(ValueError,match="provenance mismatch"):
        runner.verify_source(c,tmp_path,artifact,old)
    c["selected_trial"]["parameters"]["spin"]=.9
    with pytest.raises(ValueError,match="differs from selected report"):
        runner.verify_source(c,tmp_path,artifact,fine)
    c["selected_trial"]["parameters"]["spin"]=.5
    old.write_text(old.read_text()+" ")
    with pytest.raises(ValueError,match="provenance mismatch"):
        runner.verify_source(c,tmp_path,artifact,fine)
