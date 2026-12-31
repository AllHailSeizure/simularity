"""Independent snapshot identity and mixture likelihood controls."""
import math

import numpy as np
import pytest

from simularity.instruments.eht.grmhd_fit import mixture_nll
from simularity.transfer.grmhd.ensemble_provenance import ensemble


def test_mixture_is_not_minimum_snapshot_score():
    scores=np.array([[0.,8.],[8.,0.],[6.,6.]])
    nll,weights=mixture_nll(scores)
    expected=-sum(math.log(sum(math.exp(-s) for s in column)/3) for column in scores.T)
    assert nll==pytest.approx(expected)
    assert nll>0.
    np.testing.assert_allclose(weights.sum(axis=0),1.)
    shared,w=mixture_nll(scores,shared_state=True)
    assert shared==-math.log(sum(math.exp(-r.sum()) for r in scores)/3)
    assert shared>nll
    assert w.sum()==pytest.approx(1.)


def test_large_negative_scores_stable_equal_scores_and_no_dropped_frames():
    scores=np.full((3,2),-1e5)
    for state in [False,True]:
        objective,w=mixture_nll(scores,shared_state=state)
        assert objective==pytest.approx(-2e5)
        assert np.allclose(w,1/3)
    bad=scores.copy();bad[0,0]=np.inf
    with pytest.raises(ValueError,match="complete finite"):
        mixture_nll(bad)


def test_pinned_families_and_checksum_guard(tmp_path):
    for family in ("MAD","SANE"):
        selected=ensemble(family,"+0.94")
        assert len(selected)==3 and all(x.spin==.9375 for x in selected)
        assert all(abs(x.time-x.index*5)<.01 for x in selected)
        assert all(f"/{family}/a+0.94/" in x.url for x in selected)
        path=tmp_path/selected[0].relative_path
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b"wrong")
        with pytest.raises(ValueError,match="hash/size mismatch"): selected[0].load(tmp_path)
    with pytest.raises(ValueError): ensemble("unknown","+0.94")


def test_second_spin_family_is_separately_pinned():
    for family in ('MAD','SANE'):
        other=ensemble(family,'+0.5')
        assert all(s.spin==.5 for s in other)
        assert not {s.sha256 for s in other}&{s.sha256 for s in ensemble(family,'+0.94')}

@pytest.mark.parametrize("message,typ,match",[
    ("optical-depth cutoff cannot be resolved","rejected","numerical failure: optical-depth cutoff"),
    ("unsupported cold thermal synchrotron regime: sample","rejected","unsupported cold"),
    ("unexpected transfer error","runtime","unexpected transfer error"),
])
def test_explicit_numerical_reject_does_not_swallow_unexpected_errors(monkeypatch,message,typ,match):
    from types import SimpleNamespace
    from simularity.instruments.eht import grmhd_fit as fit
    from simularity.inference import InvalidModelError
    monkeypatch.setattr(fit,"GrmhdPlasma",lambda *args,**kwargs: None)
    monkeypatch.setattr(fit,"GrmhdMedium",lambda plasma: None)
    monkeypatch.setattr(fit,"far_field_observer",lambda *args: None)
    def fail(*args,**kwargs):
        raise RuntimeError(message)
    monkeypatch.setattr(fit,"render_medium_image",fail)
    dump=SimpleNamespace(coords=SimpleNamespace(a=.9375))
    physical=dict(mass_billion_msun=6.5,inclination_deg=163.,m_unit_g=3e26,r_high=10.)
    cfg=dict(r_low=1.,sigma_cut=1.,gamma_proton=5/3,gamma_electron=4/3,camera_radius=1000.,
             size=64,fov_m=24.,frequency_hz=227070700000.,tau_cut=25.,rtol=1e-8,atol=1e-10,
             workers=4,snapshot={"sha256":"known-snapshot"})
    with pytest.raises(InvalidModelError if typ=="rejected" else RuntimeError,match=match) as failure:
        fit._render(dump,physical,cfg)
    if message.startswith("optical"):
        assert "known-snapshot" in str(failure.value)


@pytest.mark.parametrize("bad",[0,-1,True,1.5,"2"])
def test_invalid_transfer_substeps_rejected_before_reading_data(bad):
    from simularity.instruments.eht.grmhd_fit import ensemble_training_problem
    from simularity.instruments.eht.riaf_fit import RiafNumerics
    with pytest.raises(ValueError,match="transfer substeps"):
        ensemble_training_problem(None,None,None,model_revision="a"*40,
            numerics=RiafNumerics(64,24.,1000.,1,1e-8,1e-10,25.),family="MAD",
            spin_label="+0.94",pole="south",fractional_systematic=.05,log_gain_sigma=.1,
            transfer_substeps=bad)


@pytest.mark.parametrize("substeps",[None,1,4])
def test_scalar_transfer_forwards_exact_substeps(monkeypatch,substeps):
    from types import SimpleNamespace
    from simularity.instruments.eht import grmhd_fit as fit
    monkeypatch.setattr(fit,"GrmhdPlasma",lambda *args,**kwargs:None)
    monkeypatch.setattr(fit,"GrmhdMedium",lambda plasma:None)
    monkeypatch.setattr(fit,"far_field_observer",lambda *args:None)
    captured={}
    def stop(*args,**kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop after capture")
    monkeypatch.setattr(fit,"render_medium_image",stop)
    dump=SimpleNamespace(coords=SimpleNamespace(a=.9375))
    physical=dict(mass_billion_msun=6.5,inclination_deg=163.,m_unit_g=3e26,r_high=10.)
    cfg=dict(r_low=1.,sigma_cut=1.,gamma_proton=5/3,gamma_electron=4/3,camera_radius=1000.,
             size=64,fov_m=24.,frequency_hz=227070700000.,tau_cut=25.,rtol=1e-8,atol=1e-10,
             workers=4,snapshot={"sha256":"known-snapshot"})
    if substeps is not None: cfg["transfer_substeps"]=substeps
    with pytest.raises(RuntimeError,match="stop after capture"):
        fit._render(dump,physical,cfg)
    assert captured["n_sub"]==(substeps if substeps is not None else 1)
    assert captured["rtol"]==1e-8 and captured["atol"]==1e-10


def test_transfer_substeps_separate_manifest_and_render_identity(monkeypatch,tmp_path):
    from dataclasses import dataclass
    from types import SimpleNamespace
    from simularity.instruments.eht import grmhd_fit as fit
    from simularity.instruments.eht.riaf_fit import RiafNumerics
    from simularity.render_cache import RenderCache
    @dataclass(frozen=True)
    class Snapshot:
        sha256:str
        def load(self,root): return None
    prod=SimpleNamespace(filename="synthetic.csv",sha256="b"*64,session="095",
                         frequency_ghz=227.0707,load=lambda root:SimpleNamespace(stations=("AA",)))
    monkeypatch.setattr(fit,"products",lambda **kwargs:(prod,))
    monkeypatch.setattr(fit,"ensemble",lambda *args:(Snapshot("c"*64),Snapshot("d"*64)))
    monkeypatch.setattr(fit,"source_commit",lambda:None)
    monkeypatch.setattr(fit,"code_identity",lambda **kwargs:"e"*64)
    monkeypatch.setattr(fit,"package_version",lambda:"0.4.0")
    monkeypatch.setattr(fit,"native_engine_provenance",lambda:{"revision":"f"*40})
    monkeypatch.setattr(fit,"ConditionalEHTLikelihood",lambda *args,**kwargs:None)
    caches=[]
    def cache(*args,**kwargs):
        c=RenderCache(*args,**kwargs);caches.append(c);return c
    monkeypatch.setattr(fit,"RenderCache",cache)
    def problem(sub):return fit.ensemble_training_problem(tmp_path,tmp_path,tmp_path,
        model_revision="a"*40,numerics=RiafNumerics(64,24.,1000.,1,1e-8,1e-10,25.),
        family="MAD",spin_label="+0.94",pole="south",fractional_systematic=.05,
        log_gain_sigma=.1,transfer_substeps=sub)
    p1,p4=problem(1),problem(4)
    for problem,sub in [(p1,1),(p4,4)]:
        cfg=problem.manifest["configuration"]
        assert cfg["transfer_substeps"]==sub
        assert all(c["transfer_substeps"]==sub for c in cfg["render_configurations"].values())
    from simularity.inference import digest
    assert digest(p1.manifest)!=digest(p4.manifest)
    point={"mass_billion_msun":6.5,"inclination_deg":163.,"m_unit_g":3e26,"r_high":10.,
           "distance_mpc":16.8,"pa_rad":0.,"gain_095_AA":0.}
    assert digest(caches[0].identity(point))!=digest(caches[2].identity(point))
