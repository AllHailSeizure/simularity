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
