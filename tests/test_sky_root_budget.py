"""Root scheduling with identity-map rays, independent of native runtime."""
from types import SimpleNamespace

import numpy as np
import pytest

from simularity.sky.roots import ImageSeed, refine_image_roots


def direction(p):
    v=np.array([p[0],p[1],1.],float)
    return v/np.linalg.norm(v)


def fixture(n):
    seeds=[]
    for i in range(n):
        point=np.array([float(i),.1])
        seeds.append(ImageSeed((i,0),point,direction(point),(i-.1,0.,i+.1,.2),
                               .2,True,float(n-i)))
    calls=[]
    def trace(keys,scale):
        calls.append(tuple(keys))
        return {key:SimpleNamespace(kind="escaped",source=direction(key),direction=direction(key),shift=1.) for key in keys}
    return seeds,trace,calls


def test_reclaim_unused_root_reservations_without_exceeding_actual_budget():
    seeds,trace,calls=fixture(8)
    results,failures,used=refine_image_roots(trace,1.,seeds,ray_budget=120)
    # A single old batch could reserve only two roots at 48 samples each.
    # Each exact identity root actually requests 5+8 samples.
    assert len(results)>2
    assert list(results)==[(i,0) for i in range(len(results))]
    assert used==sum(len(c) for c in calls)==len(results)*13
    assert used<=120 and 120-used<48
    assert set(failures)=={s.key for s in seeds}-set(results)
    assert set(failures.values())=={"budget"}
    assert all(abs(r.magnification-1)<1e-8 for r in results.values())


def test_budget_reclamation_is_deterministic_and_keeps_hard_limit():
    seeds,trace,calls=fixture(3)
    result,failed,count=refine_image_roots(trace,1.,list(reversed(seeds)),ray_budget=96)
    assert list(result)==[(0,0),(1,0),(2,0)] and not failed and count==39
    assert count==sum(map(len,calls))
    empty,failed,count=refine_image_roots(trace,1.,seeds,ray_budget=47)
    assert not empty and count==0 and len(failed)==3
    with pytest.raises(ValueError,match="distinct keys"):
        refine_image_roots(trace,1.,[seeds[0],seeds[0]],ray_budget=96)


def test_failed_early_batch_releases_budget_for_lower_priority_seed():
    seeds,trace,calls=fixture(4)
    def failing_first(keys,scale):
        rows=trace(keys,scale)
        for key,r in rows.items():
            if abs(key[0])<.2:
                r.kind="captured"
        return rows
    verified,failed,count=refine_image_roots(failing_first,1.,seeds,ray_budget=96)
    assert failed[(0,0)]=="ray_class"
    assert (1,0) in verified and (2,0) in verified
    assert count==sum(map(len,calls))<=96
