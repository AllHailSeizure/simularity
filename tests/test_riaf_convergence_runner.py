import hashlib
import json
import pytest
from scripts.run_riaf_convergence import prepare,verified_artifact


def make_artifact(tmp_path):
    revision="a"*40
    experiment="riaf-north-toroidal"
    wheel_dir=tmp_path/"wheel"
    wheel_dir.mkdir()
    wheel=wheel_dir/"simularity-test.whl"
    wheel.write_bytes(b"test wheel")
    sha=hashlib.sha256(wheel.read_bytes()).hexdigest()
    (tmp_path/"wheel-sha256.txt").write_text(sha+"  wheel/"+wheel.name)
    (tmp_path/"job-manifest.json").write_text(json.dumps(dict(experiment=experiment,revision=revision)))
    (tmp_path/"refine-unity.json").write_text(json.dumps(dict(stage="refine",free_gains=False,
        manifest={"model":{"revision":revision,"name":"analytic-"+experiment}})))
    (tmp_path/"runtime-versions.txt").write_text("numpy==2.6.0\n"
        +"simularity @ file:///original/"+wheel.name+"#sha256="+sha+"\n")
    return experiment,revision,wheel


def test_training_runtime_integrity(tmp_path):
    experiment,revision,wheel=make_artifact(tmp_path)
    locked=tmp_path/"requirements.txt"
    assert prepare(tmp_path,experiment,revision,locked)==wheel
    assert locked.read_text()=="numpy==2.6.0\n"
    with pytest.raises(ValueError,match="revision mismatch"):
        verified_artifact(tmp_path,experiment,"b"*40)
    wheel.write_bytes(b"wrong")
    with pytest.raises(ValueError,match="wheel checksum mismatch"):
        verified_artifact(tmp_path,experiment,revision)


def test_reject_unpinned_runtime(tmp_path):
    experiment,revision,wheel=make_artifact(tmp_path)
    (tmp_path/"runtime-versions.txt").write_text("numpy>=2\n")
    with pytest.raises(ValueError,match="non-pinned dependency"):
        prepare(tmp_path,experiment,revision,tmp_path/"requirements.txt")
