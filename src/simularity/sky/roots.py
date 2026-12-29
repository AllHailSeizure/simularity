"""Bounded point-image root and local Jacobian verification.

A tessellation provides seeds, not an exact image position. The actual
ray map is evaluated at the seed and at centered perturbations in
two image-plane coordinates. Newton solves two tangent-plane source
residuals. Acceptance requires an actual escaped source direction
within the angular residual tolerance, a small inverse-Jacobian
position correction, compatible parity throughout the local
derivative stencil, and a solid-angle Jacobian stable under halved perturbation. No result is
extrapolated from an invalid ray or accepted solely from a triangle.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class ImageSeed:
    key: tuple[int,int]
    position: np.ndarray
    target: np.ndarray
    bounds: tuple[float,float,float,float]
    width: float
    positive_parity: bool
    priority: float


@dataclass(frozen=True)
class ImageRoot:
    position: np.ndarray
    shift: float
    magnification: float
    positive_parity: bool
    residual_rad: float
    jacobian_relative_error: float


def _point(p):
    return (float(p[0]),float(p[1]))


def _rays_valid(rays):
    return all(r.kind=="escaped" and np.isfinite(r.source).all()
               and np.isfinite(r.direction).all() and np.isfinite(r.shift)
               and r.shift>0 for r in rays)


def _axes(target):
    basis=np.eye(3)[int(np.argmin(abs(target)))]
    e=np.cross(target,basis)
    e/=np.linalg.norm(e)
    return np.stack((e,np.cross(target,e)),axis=1)


def _angular_error(source,target):
    return math.atan2(np.linalg.norm(np.cross(source,target)),float(source@target))


def _keys(position,h):
    x,y=position
    return [(x+h,y),(x-h,y),(x,y+h),(x,y-h)]


def _derivatives(rays,h,attribute):
    values=[getattr(r,attribute) for r in rays]
    return np.column_stack(((values[0]-values[1])/(2*h),(values[2]-values[3])/(2*h)))


def _jacobian(centre, rays, h):
    src=_derivatives(rays,h,"source")
    obs=_derivatives(rays,h,"direction")
    signed=float(centre.source@np.cross(src[:,0],src[:,1]))
    area=abs(float(centre.direction@np.cross(obs[:,0],obs[:,1])))
    # A zero determinant is not a finite point-source image.
    if signed==0 or area<=0 or not np.isfinite([signed,area]).all():
        return None
    mu=area/abs(signed)
    if not np.isfinite(mu) or mu<=0:
        return None
    return mu,signed>0.


def _stencil_has_single_parity(centre,rays,h,positive_parity):
    # Centered derivatives alone can hide a fold inside the stencil.
    # Check all one-sided derivative pairs against the seed's orientation.
    # A mixed/zero sign is unresolved, not evidence of a finite root.
    xp,xm,yp,ym=(r.source for r in rays)
    dx=((xp-centre.source)/h,(centre.source-xm)/h)
    dy=((yp-centre.source)/h,(centre.source-ym)/h)
    sign=1. if positive_parity else -1.
    return all(sign*float(centre.source@np.cross(a,b))>0.
               for a in dx for b in dy)


def refine_image_roots(trace,scale,seeds,*,ray_budget,residual_tol=1e-8,
                       jacobian_rtol=.005,max_iterations=8):
    """Verify selected image roots; return results/failures/actual ray work.

    A worst-case per-root reservation bounds each batch
    (five samples per Newton iteration and eight final derivative samples).
    Unused reservation from finished roots is returned to the budget, so
    later seeds are attempted without increasing the hard ray limit.
    The budget conservatively counts distinct requested samples in each
    batch, even when the trace callback can reuse a cached ray.
    Seeds are ordered by estimated importance, never by an invented
    magnification for untraced regions. Failed or unattempted seeds are
    explicit. Perturbations are actual rays, even across a leaf edge.
    The solution stays within the seed's bounded local trust region.
    """
    if (isinstance(ray_budget,(bool,np.bool_)) or not isinstance(ray_budget,Integral)
            or ray_budget<0):
        raise ValueError("ray_budget must be a nonnegative integer")
    if (isinstance(max_iterations,(bool,np.bool_)) or not isinstance(max_iterations,Integral)
            or max_iterations<1):
        raise ValueError("max_iterations must be a positive integer")
    for name,value in (("residual_tol",residual_tol),("jacobian_rtol",jacobian_rtol),("scale",scale)):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not np.isfinite(value) or value<=0:
            raise ValueError(f"{name} must be positive and finite")
    reservation=5*max_iterations+8
    ordered=sorted(seeds,key=lambda seed:(-seed.priority,seed.key))
    if len({seed.key for seed in ordered})!=len(ordered):
        raise ValueError("image seeds must have distinct keys")
    results={}
    failures={}
    count=0
    next_seed=0
    while next_seed<len(ordered):
        remaining=ray_budget-count
        batch_size=min(len(ordered)-next_seed,remaining//reservation)
        if batch_size==0:
            break
        chosen=ordered[next_seed:next_seed+batch_size]
        verified,rejected,used=_refine_image_batch(
            trace,scale,chosen,ray_budget=remaining,residual_tol=residual_tol,
            jacobian_rtol=jacobian_rtol,max_iterations=max_iterations)
        results.update(verified)
        failures.update(rejected)
        count+=used
        next_seed+=batch_size
    failures.update({seed.key:"budget" for seed in ordered[next_seed:]})
    return results,failures,count


def _refine_image_batch(trace,scale,chosen,*,ray_budget,residual_tol,
                        jacobian_rtol,max_iterations):
    """Execute a single fully reserved batch; only actual requests are charged."""
    failures={}
    active={seed.key:seed for seed in chosen}
    positions={seed.key:np.array(seed.position,float) for seed in chosen}
    axes={seed.key:_axes(seed.target) for seed in chosen}
    # Scale this to the local observed cell, but retain a small physical
    # perturbation floor relative to one base pixel.
    steps={seed.key:max(seed.width*1e-4,scale*1e-6) for seed in chosen}
    centres={}
    converged={}
    count=0

    def sample(keys):
        nonlocal count
        keys=sorted(set(_point(k) for k in keys))
        if count+len(keys)>ray_budget:
            raise RuntimeError("internal image-root ray reservation exceeded")
        count+=len(keys)
        return trace(keys,scale)

    for _ in range(max_iterations):
        if not active:
            break
        requested=[]
        for key in active:
            p=positions[key]
            requested.extend([_point(p),*_keys(p,steps[key])])
        batch=sample(requested)
        for key,seed in list(active.items()):
            p=positions[key];h=steps[key]
            centre=batch[_point(p)]
            nearby=[batch[_point(k)] for k in _keys(p,h)]
            if not _rays_valid([centre,*nearby]):
                failures[key]="ray_class"
                del active[key]
                continue
            residual=_angular_error(centre.source,seed.target)
            # Tangent projection is locally one-to-one only on the same
            # hemisphere. The nonlinear angular residual is tested before
            # any root is accepted.
            if centre.source@seed.target<=0:
                failures[key]="source_hemisphere"
                del active[key]
                continue
            derivatives=_derivatives(nearby,h,"source")
            try:
                delta=np.linalg.solve(axes[key].T@derivatives,
                                      -axes[key].T@centre.source)
            except np.linalg.LinAlgError:
                failures[key]="singular_root"
                del active[key]
                continue
            if not np.isfinite(delta).all():
                failures[key]="singular_root"
                del active[key]
                continue
            norm=np.linalg.norm(delta)
            # A source-space residual alone says little about position
            # near a critical curve. Require the un-clipped Newton step
            # to be small compared with the local derivative scale.
            # The final one-sided stencil gate independently rejects a
            # root whose finite-difference neighbourhood straddles a fold.
            if residual<=residual_tol and norm<=h*min(.01,jacobian_rtol):
                centres[key]=centre
                converged[key]=(seed,residual)
                del active[key]
                continue
            if norm>seed.width*.5:
                delta*=seed.width*.5/norm
            x0,y0,x1,y1=seed.bounds
            tolerance=seed.width*1e-10
            # Backtrack to stay in the bounded local trust region. No
            # extrapolation to a different unbounded source-map branch.
            for _ in range(16):
                new=p+delta
                if x0-tolerance<=new[0]<=x1+tolerance and y0-tolerance<=new[1]<=y1+tolerance:
                    new=np.clip(new,[x0,y0],[x1,y1])
                    break
                delta*=.5
            else:
                failures[key]="leaf_bounds"
                del active[key]
                continue
            if np.array_equal(new,p):
                failures[key]="stalled"
                del active[key]
                continue
            positions[key]=new
    for key in active:
        failures[key]="root_residual"

    results={}
    if converged:
        requested=[]
        for key in converged:
            p=positions[key];h=steps[key]
            requested.extend([*_keys(p,h),*_keys(p,h*.5)])
        batch=sample(requested)
        for key,(seed,residual) in converged.items():
            p=positions[key];h=steps[key];centre=centres[key]
            coarse=[batch[_point(k)] for k in _keys(p,h)]
            fine=[batch[_point(k)] for k in _keys(p,h*.5)]
            if not _rays_valid([*coarse,*fine]):
                failures[key]="jacobian_ray_class"
                continue
            a=_jacobian(centre,coarse,h);b=_jacobian(centre,fine,h*.5)
            if a is None or b is None:
                failures[key]="singular_jacobian"
                continue
            if a[1]!=seed.positive_parity or b[1]!=seed.positive_parity:
                failures[key]="parity"
                continue
            if (not _stencil_has_single_parity(centre,coarse,h,seed.positive_parity)
                    or not _stencil_has_single_parity(centre,fine,h*.5,seed.positive_parity)):
                failures[key]="jacobian_stencil_parity"
                continue
            relative=abs(a[0]/b[0]-1.)
            if relative>jacobian_rtol:
                failures[key]="jacobian_convergence"
                continue
            results[key]=ImageRoot(p.copy(),float(centre.shift),float(b[0]),b[1],residual,relative)
    return results,failures,count
