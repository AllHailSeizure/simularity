import importlib
import sys
from pathlib import Path
import pytest

# Entry-point scripts import sibling utilities when executed directly.
sys.path.insert(0,str(Path(__file__).parents[1]/"scripts"))
runner=importlib.import_module("run_grmhd_convergence")


def test_exact_native_cutoff_reject_retains_other_trials(monkeypatch):
    from simularity import inference
    def check(old,fine,points,max_objective_delta):
        point=points[0]
        if point["x"]==1:
            raise RuntimeError("optical-depth cutoff cannot be resolved")
        return {"rows":[{"coarse":{"valid":True},"fine":{"valid":True,"objective":2.},
                         "passed":True,"objective_delta":0.}]}
    monkeypatch.setattr(inference,"refinement_check",check)
    out=runner.matched_controls(None,None,[{"x":1},{"x":2}])
    assert not out["passed"] and out["fine_ranking"]==[1]
    assert out["rows"][0]["fine"] is None and "numerical failure" in out["rows"][0]["reason"]


def test_unexpected_exception_not_a_scientific_reject(monkeypatch):
    from simularity import inference
    def fail(*args,**kwargs):raise RuntimeError("unexpected failure")
    monkeypatch.setattr(inference,"refinement_check",fail)
    with pytest.raises(RuntimeError,match="unexpected failure"):
        runner.matched_controls(None,None,[{"x":1}])
