import hashlib
from copy import deepcopy
import json
import pytest
from scripts.run_riaf_convergence import followup_chain,followup_point,prepare,verified_artifact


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

def test_followup_selects_best_fine_point_and_rejects_mismatches():
    def digest(x):
        return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
    original={"size":128}
    fine={"size":256}
    points=[{"x":1.},{"x":2.},{"x":3.}]
    control={"source_refinement_sha256":"a"*64,"manifest":fine,
             "manifest_sha256":digest(fine),"comparison":{
                 "coarse_manifest_sha256":digest(original),
                 "fine_manifest_sha256":digest(fine),
                 "max_objective_delta":10.,
                 "rows":[{"coarse":{"parameters":p},
                          "fine":{"parameters":p,"valid":True,"objective":value}}
                         for p,value in zip(points,[12.,3.,7.])],
                 "fine_ranking":[1,2,0]}}
    def select(report):
        return followup_point(report,"a"*64,original,fine,points,digest)
    assert select(control)==(points[1],3.)
    wrong=deepcopy(control)
    wrong["source_refinement_sha256"]="b"*64
    with pytest.raises(ValueError,match="provenance"):
        select(wrong)
    wrong=deepcopy(control)
    wrong["comparison"]["rows"][1]["fine"]["parameters"]={"x":10.}
    with pytest.raises(ValueError,match="candidate"):
        select(wrong)
    wrong=deepcopy(control)
    wrong["comparison"]["fine_ranking"]=[0,1,2]
    with pytest.raises(ValueError,match="ranking"):
        select(wrong)
    wrong=deepcopy(control)
    wrong["comparison"]["rows"][1]["fine"]["objective"]=float("nan")
    with pytest.raises(ValueError,match="ranking"):
        select(wrong)

def test_1024_chain_verifies_selected_point_and_predecessor():
    def digest(x):
        return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
    def report(a,b,points,values):
        return {"source_refinement_sha256":"a"*64,"manifest":b,
                "manifest_sha256":digest(b),"comparison":{
                    "coarse_manifest_sha256":digest(a),
                    "fine_manifest_sha256":digest(b),"max_objective_delta":10.,
                    "rows":[{"coarse":{"parameters":p},
                             "fine":{"parameters":p,"valid":True,"objective":v}}
                            for p,v in zip(points,values)],
                    "fine_ranking":sorted(range(len(values)),key=values.__getitem__)}}
    m128,m256,m512=({"size":n} for n in (128,256,512))
    points=[{"x":1.},{"x":2.}]
    raw=json.dumps(report(m128,m256,points,[9.,1.])).encode()
    second=report(m256,m512,[points[1]],[2.])
    second["previous_resolution_sha256"]=hashlib.sha256(raw).hexdigest()
    def select(value):
        return followup_chain(raw,json.dumps(value).encode(),"a"*64,
                              m128,m256,m512,points,digest)
    assert select(second)==(points[1],2.)
    wrong=deepcopy(second)
    wrong["previous_resolution_sha256"]="b"*64
    with pytest.raises(ValueError,match="predecessor"):
        select(wrong)
    wrong=deepcopy(second)
    wrong["comparison"]["rows"][0]["fine"]["parameters"]=points[0]
    with pytest.raises(ValueError,match="candidate"):
        select(wrong)
