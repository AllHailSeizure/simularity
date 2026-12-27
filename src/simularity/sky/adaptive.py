"""Adaptive, conforming image-plane tessellation for traced stellar sky.

Leaf boundaries use every cached dyadic vertex along a shared edge, including
hanging nodes introduced by finer neighbours.  Triangles approximate the
local lens map; no finite tessellation certifies a caustic or photon ring.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from numbers import Integral, Real
import numpy as np
from scipy.spatial import cKDTree

from simularity.sky.shift import star_observed_xyz
from simularity.sky.roots import ImageSeed, refine_image_roots


@dataclass(frozen=True)
class Ray:
    direction: np.ndarray
    source: np.ndarray
    shift: float
    kind: str


def _corners(cell):
    x, y, w = cell
    return [(x, y), (x+w, y), (x+w, y+w), (x, y+w)]


def _centre(cell):
    x, y, w = cell
    return (x+w//2, y+w//2)


def _children(cell):
    x, y, w = cell
    h = w//2
    return [(x, y, h), (x+h, y, h), (x, y+h, h), (x+h, y+h, h)]


def _orient(a, b, c):
    # Using differences avoids catastrophic cancellation in tiny triangles
    # after several refinement levels; algebraically the triple product
    # is unchanged.
    return float(np.dot(a, np.cross(b-a, c-a)))


def _triangle_area(a, b, c):
    numerator = abs(_orient(a,b,c))
    denominator = 1.+float(np.dot(a,b)+np.dot(b,c)+np.dot(c,a))
    # The large-angle branch is mathematically valid, but large caps
    # remain unresolved by the independent dot-product checks below.
    if numerator == 0. or (denominator <= 8.*np.finfo(float).eps and (
        np.array_equal(a,-b) or np.array_equal(b,-c) or np.array_equal(c,-a)
    )):
        return 0.
    return 2.*np.arctan2(numerator,denominator)


def _jacobian_spread(source, observed):
    """Range of triangle-average magnifications relative to the minimum.

    This is an independent local variation indicator, not a rigorous
    bound on the point-source Jacobian at an unsampled image root.
    """
    if min(source)<=0 or min(observed)<=0:
        return np.inf
    mu=np.asarray(observed)/np.asarray(source)
    if np.any(~np.isfinite(mu)) or np.min(mu)<=0:
        return np.inf
    return float(np.max(mu)/np.min(mu)-1.)


def _classify(cache, cell, distortion, jacobian_rtol):
    """A three-state sampled criterion, not a proof of image topology."""
    samples = [cache[k] for k in (*_corners(cell), _centre(cell))]
    kinds = [r.kind for r in samples]
    if all(k == "captured" for k in kinds):
        return "captured"
    if any(k != "escaped" for k in kinds):
        return "unresolved"
    corners = np.array([r.source for r in samples[:4]])
    centre = samples[-1].source
    signs = np.array([_orient(centre, corners[i], corners[(i+1)%4]) for i in range(4)])
    if not (np.all(signs > 0) or np.all(signs < 0)):
        return "unresolved"
    # Large spherical caps and excessive non-affinity require finer samples.
    if np.min(corners @ centre) <= .5:
        return "unresolved"
    mean = corners.mean(axis=0)
    mean /= np.linalg.norm(mean)
    scale = np.max(np.linalg.norm(corners - centre, axis=1))
    if np.linalg.norm(mean-centre) > distortion * scale:
        return "unresolved"
    areas = np.abs(signs)
    if np.min(areas) < .05*np.max(areas):
        return "unresolved"
    if jacobian_rtol is not None:
        src=[_triangle_area(centre,corners[i],corners[(i+1)%4]) for i in range(4)]
        obs=[_triangle_area(samples[-1].direction,samples[i].direction,samples[(i+1)%4].direction)
             for i in range(4)]
        if _jacobian_spread(src,obs)>jacobian_rtol:
            return "jacobian"
    return "escaped"


def _boundary(cell, rows, cols):
    """Clockwise image-plane polygon, retaining each hanging edge vertex."""
    x,y,w = cell
    def segment(mapping, fixed, lo, hi):
        points = mapping[fixed]
        return points[bisect_left(points, lo):bisect_right(points, hi)]
    top = [(a,y) for a in segment(rows,y,x,x+w)]
    right = [(x+w,b) for b in segment(cols,x+w,y,y+w)]
    bottom = [(a,y+w) for a in reversed(segment(rows,y+w,x,x+w))]
    left = [(x,b) for b in reversed(segment(cols,x,y,y+w))]
    return top[:-1]+right[:-1]+bottom[:-1]+left[:-1]


def _triangle_hits(tree, vectors, rays, keys):
    src = np.array([r.source for r in rays])
    centre = src.sum(axis=0)
    norm = np.linalg.norm(centre)
    if norm == 0:
        return []
    centre /= norm
    radius = np.max(np.linalg.norm(src-centre, axis=1))
    # Every minor-arc convex point is within this spherical cap (< hemisphere).
    ids = tree.query_ball_point(centre, radius+1e-12)
    if not ids:
        return []
    # Gnomonic barycentric solve in a local tangent plane avoids the
    # nearly parallel columns of a 3x3 unit-vector solve. Convert
    # barycentrics back to normalized conic weights so shared arcs retain
    # the same position interpolation from either adjacent triangle.
    dots=src@centre
    if np.min(dots)<=0:
        return []
    projected=src/dots[:,None]-centre
    edge=projected[1]-projected[0]
    norm=np.linalg.norm(edge)
    if norm<=0:
        return []
    tangent=edge/norm
    normal=np.cross(centre,tangent)
    axes=np.stack([tangent,normal],axis=1)
    vertices=projected@axes
    points=vectors[ids]
    c_dot=points@centre
    positive=c_dot>0
    if not np.any(positive):
        return []
    ids=np.asarray(ids)[positive]
    points=points[positive]/c_dot[positive,None]-centre
    rhs=points@axes-vertices[0]
    matrix=(vertices[1:]-vertices[0]).T
    try:
        uv=np.linalg.solve(matrix,rhs.T).T
    except np.linalg.LinAlgError:
        return []
    bary=np.column_stack([1.-uv.sum(axis=1),uv])
    keep=np.all(bary>=-1e-9,axis=1)
    weights=bary/dots
    weights/=weights.sum(axis=1,keepdims=True)
    coords=weights[keep]@np.asarray(keys,float)
    shifts=weights[keep]@np.asarray([r.shift for r in rays])
    return list(zip(np.asarray(ids)[keep], coords, shifts))


def adaptive_stars(size, depth, trace, star_vectors, star_flux, temperatures, omega, *,
                   distortion=.15, jacobian_rtol=None, backend="python", ray_budget=2000000,
                   root_ray_budget=0, root_residual_tol=1e-8, root_jacobian_rtol=.005):
    """Return adaptive stellar flux/radiance and explicit resolved areas.

    trace(keys, scale) returns a dict of Ray values for requested dyadic
    image-plane coordinates. Both angular areas and image ownership are
    preserved in each triangle. Equal-winding shared-edge hits are one
    image; opposite-winding folds remain distinct. A depth or ray-budget
    limit never converts an unresolved leaf to a valid one.
    """
    if jacobian_rtol is not None and (isinstance(jacobian_rtol,(bool,np.bool_))
            or not isinstance(jacobian_rtol,Real) or not np.isfinite(jacobian_rtol) or jacobian_rtol<=0):
        raise ValueError("jacobian_rtol must be positive and finite or None")
    if (isinstance(root_ray_budget,(bool,np.bool_)) or not isinstance(root_ray_budget,Integral)
            or root_ray_budget<0):
        raise ValueError("root_ray_budget must be a nonnegative integer")
    root_enabled=root_ray_budget>0
    scale = 2**(depth+1)
    cache = {}
    pending = [(i*scale,j*scale,scale) for j in range(size) for i in range(size)]
    leaves = []
    def refine_pending(pending):
        while pending:
            required = set(k for cell in pending for k in (*_corners(cell),_centre(cell))) - cache.keys()
            if len(required) + len(cache) > ray_budget:
                raise ValueError("adaptive stellar ray budget exceeded; reduce depth or increase budget explicitly")
            cache.update(trace(sorted(required), scale))
            further = []
            for cell in pending:
                kind = _classify(cache,cell,distortion,jacobian_rtol)
                if kind in ("unresolved","jacobian") and cell[2] > 2:
                    further.extend(_children(cell))
                else:
                    leaves.append((cell,kind))
            pending = further

    refine_pending(pending)

    def edge_index():
        rows,cols = defaultdict(list),defaultdict(list)
        for x,y in cache:
            rows[y].append(x)
            cols[x].append(y)
        for points in [*rows.values(),*cols.values()]:
            points.sort()
        return rows,cols

    def fan_status(boundary, centre):
        if any(cache[k].kind != "escaped" for k in [*boundary,centre]):
            return "unresolved"
        rays = [(cache[centre],cache[boundary[i]],cache[boundary[(i+1)%len(boundary)]])
                for i in range(len(boundary))]
        signs = [_orient(*(r.source for r in r3)) for r3 in rays]
        if not (min(signs)>0 or max(signs)<0):
            return "unresolved"
        src=[_triangle_area(*(r.source for r in r3)) for r3 in rays]
        if min(src)<=0 or any(np.min(np.array([r.source for r in r3]) @ r3[0].source)<=.5 for r3 in rays):
            return "unresolved"
        if jacobian_rtol is not None:
            obs=[_triangle_area(*(r.direction for r in r3)) for r3 in rays]
            if _jacobian_spread(src,obs)>jacobian_rtol:
                return "jacobian"
        return "escaped"

    # New hanging nodes are actual independent rays and can invalidate an
    # earlier coarse classification. Revisit those coarse leaves rather than
    # leaving arbitrarily large holes beside an otherwise fine tessellation.
    while True:
        rows,cols = edge_index()
        replacement = []
        pending = []
        for cell,kind in leaves:
            if cell[2] > 2:
                boundary = _boundary(cell,rows,cols)
                invalid = ((kind=="escaped" and fan_status(boundary,_centre(cell))!="escaped") or
                           (kind=="captured" and any(cache[k].kind!="captured" for k in boundary)))
                if invalid:
                    pending.extend(_children(cell))
                    continue
            replacement.append((cell,kind))
        if not pending:
            break
        leaves = replacement
        refine_pending(pending)

    resolved = np.zeros((size,size))
    unresolved = np.zeros_like(resolved)
    captured = np.zeros_like(resolved)
    jacobian_unresolved = np.zeros_like(resolved)
    source_omega = np.zeros_like(resolved)
    integrated = np.zeros_like(resolved)
    xyz = np.zeros((size,size,3))
    vectors = np.asarray(star_vectors,float).reshape(-1,3)
    flux = np.asarray(star_flux,float).reshape(-1)
    temps = np.asarray(temperatures,float)
    norms = np.linalg.norm(vectors,axis=1)
    if len(vectors) != len(flux) or np.any(~np.isfinite(vectors)) or np.any(norms<=0) or np.any(~np.isfinite(flux)) or np.any(flux<0):
        raise ValueError("star vectors/flux must match and be finite, nonnegative flux and nonzero vectors")
    if temps.shape != flux.shape:
        raise ValueError("per-star temperatures must match catalog flux shape")
    vectors = vectors / norms[:,None]
    tree = cKDTree(vectors) if len(vectors) else None
    hits = defaultdict(list)
    for cell,kind in leaves:
        x,y,w = cell
        pi,pj = x//scale,y//scale
        boundary = _boundary(cell,rows,cols)
        c = _centre(cell)
        triangles = [(c,boundary[i],boundary[(i+1)%len(boundary)]) for i in range(len(boundary))]
        rays = [[cache[k] for k in keys] for keys in triangles]
        obs_areas = [_triangle_area(*(r.direction for r in r3)) for r3 in rays]
        area = sum(obs_areas)
        boundary_kinds = {cache[k].kind for k in boundary}
        if kind == "captured" and boundary_kinds == {"captured"}:
            captured[pj,pi] += area
            continue
        if kind != "escaped" or boundary_kinds != {"escaped"}:
            unresolved[pj,pi] += area
            if kind=="jacobian":
                jacobian_unresolved[pj,pi]+=area
            continue
        # A finer neighbour may reveal structure along an otherwise accepted
        # edge. Reject the entire leaf if its conforming fan folds.
        signs = [_orient(*(r.source for r in r3)) for r3 in rays]
        source_areas = [_triangle_area(*(r.source for r in r3)) for r3 in rays]
        if (not (min(signs)>0 or max(signs)<0) or min(source_areas)<=0
            or any(np.min(np.array([r.source for r in r3]) @ r3[0].source)<=.5 for r3 in rays)):
            unresolved[pj,pi] += area
            continue
        spread=_jacobian_spread(source_areas,obs_areas) if jacobian_rtol is not None or root_enabled else 0.
        if jacobian_rtol is not None and spread>jacobian_rtol:
            unresolved[pj,pi]+=area
            jacobian_unresolved[pj,pi]+=area
            continue
        resolved[pj,pi] += area
        source_omega[pj,pi] += sum(source_areas)
        if tree is None:
            continue
        for keys,r3,oa,sa,sign in zip(triangles,rays,obs_areas,source_areas,signs):
            for idx,pos,g in _triangle_hits(tree,vectors,r3,keys):
                hits[int(idx)].append((pj,pi,pos,g,oa/sa,sign>0,cell,spread))

    # A shared edge/vertex can produce several identical image locations.
    # Average their one-sided Jacobians; distinct image coordinates remain
    # independent even within one parent pixel.
    critical_stars=set()
    per_star_flux=np.zeros(len(flux))
    per_star_images=np.zeros(len(flux),dtype=int)
    image_groups={}
    seeds=[]
    for idx,images in hits.items():
        groups=[]
        for image in images:
            for group in groups:
                if image[5]==group[0][5] and np.linalg.norm(image[2]-group[0][2])<=1e-7:
                    group.append(image)
                    break
            else:
                groups.append([image])
        critical=set()
        for i,group in enumerate(groups):
            for j in range(i):
                other=groups[j]
                if group[0][5]!=other[0][5] and np.linalg.norm(group[0][2]-other[0][2])<=1e-7:
                    critical.update((i,j))
        if critical:
            critical_stars.add(idx)
        for i,group in enumerate(groups):
            if i in critical:
                continue
            key=(idx,i)
            image_groups[key]=group
            if root_enabled:
                cells=[h[6] for h in group]
                width=max(c[2] for c in cells)
                # A small local trust margin allows actual Newton rays
                # to cross an approximated triangle/leaf edge, without
                # jumping to a distant image branch. All accepted roots
                # and both derivative stencils are directly traced.
                margin=.25*width
                bounds=(max(0,min(c[0] for c in cells)-margin),
                        max(0,min(c[1] for c in cells)-margin),
                        min(size*scale,max(c[0]+c[2] for c in cells)+margin),
                        min(size*scale,max(c[1]+c[2] for c in cells)+margin))
                mu=np.mean([h[4] for h in group])
                spread=max(h[7] for h in group)
                # Rank by potentially important local flux error; capped
                # uncertainty proxy is only used for scheduling, never
                # reported as a verified error bound.
                priority=float(flux[idx]*mu*min(1.,max(.01,spread)))
                seeds.append(ImageSeed(key,np.mean([h[2] for h in group],axis=0),vectors[idx],
                                       bounds,width,group[0][5],priority))

    roots={}
    failures={}
    root_rays=0
    if root_enabled:
        roots,failures,root_rays=refine_image_roots(
            trace,scale,seeds,ray_budget=root_ray_budget,residual_tol=root_residual_tol,
            jacobian_rtol=root_jacobian_rtol)
    # Deduplicate verified roots by actual image positions, not coarse
    # seed positions. Opposite parities coalescing at the same numerical
    # root are singular/ambiguous and not assigned finite flux.
    roots_by_star=defaultdict(list)
    for key,root in roots.items():
        roots_by_star[key[0]].append((key,root))
    duplicates=set()
    ambiguous=set()
    position_tol=max(1e-7,scale*1e-5)
    for idx,items in roots_by_star.items():
        items.sort(key=lambda pair:(pair[1].residual_rad,pair[1].jacobian_relative_error,pair[0]))
        for i,(key,root) in enumerate(items):
            for oldkey,old in items[:i]:
                if np.linalg.norm(root.position-old.position)>position_tol:
                    continue
                if root.positive_parity==old.positive_parity:
                    duplicates.add(key)
                else:
                    ambiguous.update((key,oldkey))
                    critical_stars.add(idx)
    root_verified_count=0
    root_verified_flux=0.
    verified_flux_by_star=np.zeros(len(flux))
    verified_count_by_star=np.zeros(len(flux),dtype=int)
    failed_count_by_star=np.zeros(len(flux),dtype=int)
    root_residual_max=0.
    root_jacobian_error_max=0.
    root_failed_omitted_estimate=0.
    approximate_count=0
    root_failure_counts=defaultdict(int)
    verified_records=[]
    for key,group in image_groups.items():
        idx=key[0]
        if key in duplicates:
            root_failure_counts["duplicate_verified_root"]+=1
            continue
        if key in ambiguous:
            root_failure_counts["coalescing_opposite_parity"]+=1
            failed_count_by_star[idx]+=1
            root_failed_omitted_estimate+=float(flux[idx]*np.mean([h[4] for h in group]))
            continue
        root=roots.get(key)
        if root is not None:
            pj=min(size-1,max(0,int(root.position[1]//scale)))
            pi=min(size-1,max(0,int(root.position[0]//scale)))
            contribution=float(flux[idx]*root.magnification)
            per_star_images[idx]+=1
            per_star_flux[idx]+=contribution
            integrated[pj,pi]+=contribution
            xyz[pj,pi]+=star_observed_xyz(temps[idx],root.shift,contribution,omega[pj,pi],backend=backend)
            root_verified_count+=1
            root_verified_flux+=contribution
            verified_count_by_star[idx]+=1
            verified_flux_by_star[idx]+=contribution
            root_residual_max=max(root_residual_max,root.residual_rad)
            root_jacobian_error_max=max(root_jacobian_error_max,root.jacobian_relative_error)
            verified_records.append((idx,root.position[0]/scale,root.position[1]/scale,
                                     root.magnification,root.shift,root.positive_parity,
                                     root.residual_rad,root.jacobian_relative_error,contribution))
            continue
        # Unattempted budget-limited images retain the existing geometric
        # approximation; attempted but unverified images are reported
        # and omitted rather than silently treated as actual roots.
        failure=failures.get(key)
        if failure is not None and failure!="budget":
            root_failure_counts[failure]+=1
            failed_count_by_star[idx]+=1
            root_failed_omitted_estimate+=float(flux[idx]*np.mean([h[4] for h in group]))
            continue
        # A verified root can shift toward another, unattempted seed.
        # Do not assign a second approximate image inside its nearby
        # same-parity sampled leaf: multiplicity is ambiguous there.
        overlap=False
        if root_enabled:
            for otherkey,other in roots_by_star.get(idx,[]):
                if otherkey in duplicates or otherkey in ambiguous or other.positive_parity!=group[0][5]:
                    continue
                if any(np.linalg.norm(other.position-h[2])<=.1*h[6][2] for h in group):
                    overlap=True
                    break
        if overlap:
            root_failure_counts["unverified_overlap"]+=1
            failed_count_by_star[idx]+=1
            root_failed_omitted_estimate+=float(flux[idx]*np.mean([h[4] for h in group]))
            continue
        approximate_count+=1
        per_star_images[idx]+=1
        for pj,pi,pos,g,mu,sign,cell,spread in group:
            contribution=flux[idx]*mu/len(group)
            per_star_flux[idx]+=contribution
            integrated[pj,pi]+=contribution
            xyz[pj,pi]+=star_observed_xyz(temps[idx],g,contribution,omega[pj,pi],backend=backend)
    # Coordinates are continuous pixel-edge units, x rightwards/y
    # downwards from the top-left. Flux is raw catalog flux times the
    # verified magnification, prior to spectral shifting.
    record_dtype=np.dtype([("catalog_index","i8"),("x_pixel","f8"),("y_pixel","f8"),
                           ("magnification","f8"),("g_sky","f8"),("positive_parity","?"),
                           ("residual_rad","f8"),("jacobian_relative_error","f8"),("raw_flux","f8")])
    return {"star_flux_by_catalog_index":per_star_flux,"star_image_count_by_catalog_index":per_star_images,
            "star_intensity":integrated/omega,"star_xyz":xyz,"source_omega":source_omega,
            "star_coverage":np.clip(resolved/omega,0,1),
            "unresolved_star_omega":float(unresolved.sum()),
            "unresolved_star_omega_grid":unresolved, "captured_star_omega_grid":captured,
            "resolved_star_omega_grid":resolved, "adaptive_ray_count":len(cache),
            "adaptive_leaf_count":len(leaves),
            "adaptive_max_depth":depth,"adaptive_distortion":distortion,
            "adaptive_jacobian_rtol":jacobian_rtol,
            "image_root_ray_count":root_rays,"image_root_ray_budget":root_ray_budget,
            "image_root_verified_count":root_verified_count,
            "image_root_verified_flux":root_verified_flux,
            "image_root_verified_records":np.array(verified_records,dtype=record_dtype),
            "image_root_verified_flux_by_catalog_index":verified_flux_by_star,
            "image_root_verified_count_by_catalog_index":verified_count_by_star,
            "image_root_failure_count_by_catalog_index":failed_count_by_star,
            "image_root_approximate_count":approximate_count,
            "image_root_unattempted_count":sum(v=="budget" for v in failures.values()),
            "image_root_failure_counts":dict(root_failure_counts),
            "image_root_failed_coarse_flux_estimate":root_failed_omitted_estimate,
            "image_root_max_residual_rad":root_residual_max if root_verified_count else None,
            "image_root_max_jacobian_relative_error":root_jacobian_error_max if root_verified_count else None,
            "jacobian_unresolved_omega":float(jacobian_unresolved.sum()),
            "jacobian_unresolved_omega_grid":jacobian_unresolved,
            "unresolved_critical_star_indices":np.array(sorted(critical_stars),dtype=int),
            "stellar_temperature_fallback_count":int(np.count_nonzero(~np.isfinite(temps)|(temps<=0)))}
