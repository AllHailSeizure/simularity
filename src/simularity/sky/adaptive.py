"""Adaptive, conforming image-plane tessellation for traced stellar sky.

Leaf boundaries use every cached dyadic vertex along a shared edge, including
hanging nodes introduced by finer neighbours.  Triangles approximate the
local lens map; no finite tessellation certifies a caustic or photon ring.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree

from simularity.sky.project import spherical_triangle_area
from simularity.sky.shift import star_observed_xyz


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
    return float(np.dot(a, np.cross(b, c)))


def _classify(cache, cell, distortion):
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
    # Positive conic coordinates supply exact spherical-triangle containment.
    # Their normalized values are also gnomonic barycentric coordinates.
    try:
        weights = np.linalg.solve(src.T, vectors[ids].T).T
    except np.linalg.LinAlgError:
        return []
    weights /= weights.sum(axis=1, keepdims=True)
    keep = np.all(weights >= -1e-9, axis=1)
    # Exclude antipodal solutions: a positive conic representation points
    # towards the source, rather than away from it.
    keep &= vectors[ids] @ centre > 0
    coords = weights[keep] @ np.asarray(keys, float)
    shifts = weights[keep] @ np.asarray([r.shift for r in rays])
    return list(zip(np.asarray(ids)[keep], coords, shifts))


def adaptive_stars(size, depth, trace, star_vectors, star_flux, temperatures, omega, *,
                   distortion=.15, backend="python", ray_budget=2000000):
    """Return adaptive stellar flux/radiance and explicit resolved areas.

    trace(keys, scale) returns a dict of Ray values for requested dyadic
    image-plane coordinates. Both angular areas and image ownership are
    preserved in each triangle. Equal-winding shared-edge hits are one
    image; opposite-winding folds remain distinct. A depth or ray-budget
    limit never converts an unresolved leaf to a valid one.
    """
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
                kind = _classify(cache,cell,distortion)
                if kind == "unresolved" and cell[2] > 2:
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

    def fan_valid(boundary, centre):
        if any(cache[k].kind != "escaped" for k in [*boundary,centre]):
            return False
        rays = [(cache[centre],cache[boundary[i]],cache[boundary[(i+1)%len(boundary)]])
                for i in range(len(boundary))]
        signs = [_orient(*(r.source for r in r3)) for r3 in rays]
        return (min(signs)>0 or max(signs)<0) and all(
            spherical_triangle_area(*(r.source for r in r3))>0 and
            np.min(np.array([r.source for r in r3]) @ r3[0].source)>.5
            for r3 in rays)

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
                invalid = ((kind=="escaped" and not fan_valid(boundary,_centre(cell))) or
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
        obs_areas = [spherical_triangle_area(*(r.direction for r in r3)) for r3 in rays]
        area = sum(obs_areas)
        boundary_kinds = {cache[k].kind for k in boundary}
        if kind == "captured" and boundary_kinds == {"captured"}:
            captured[pj,pi] += area
            continue
        if kind != "escaped" or boundary_kinds != {"escaped"}:
            unresolved[pj,pi] += area
            continue
        # A finer neighbour may reveal structure along an otherwise accepted
        # edge. Reject the entire leaf if its conforming fan folds.
        signs = [_orient(*(r.source for r in r3)) for r3 in rays]
        source_areas = [spherical_triangle_area(*(r.source for r in r3)) for r3 in rays]
        if (not (min(signs)>0 or max(signs)<0) or min(source_areas)<=0
            or any(np.min(np.array([r.source for r in r3]) @ r3[0].source)<=.5 for r3 in rays)):
            unresolved[pj,pi] += area
            continue
        resolved[pj,pi] += area
        source_omega[pj,pi] += sum(source_areas)
        if tree is None:
            continue
        for keys,r3,oa,sa,sign in zip(triangles,rays,obs_areas,source_areas,signs):
            for idx,pos,g in _triangle_hits(tree,vectors,r3,keys):
                hits[int(idx)].append((pj,pi,pos,g,oa/sa,sign>0))

    # A shared edge/vertex can produce several identical image locations.
    # Average their one-sided Jacobians; distinct image coordinates remain
    # independent even within one parent pixel.
    critical_stars = set()
    for idx, images in hits.items():
        groups=[]
        for image in images:
            for group in groups:
                if image[-1]==group[0][-1] and np.linalg.norm(image[2]-group[0][2]) <= 1e-7:
                    group.append(image)
                    break
            else:
                groups.append([image])
        # If opposite parities coalesce at a sampled image location the
        # point-source magnification is singular/underresolved. Report that
        # star rather than inventing a finite flux at the critical image.
        critical = set()
        for i, group in enumerate(groups):
            for j in range(i):
                other = groups[j]
                if group[0][-1] != other[0][-1] and np.linalg.norm(group[0][2]-other[0][2]) <= 1e-7:
                    critical.update((i,j))
        if critical:
            critical_stars.add(idx)
        for index, group in enumerate(groups):
            if index in critical:
                continue
            for pj,pi,pos,g,mu,sign in group:
                contribution = flux[idx]*mu/len(group)
                integrated[pj,pi] += contribution
                xyz[pj,pi] += star_observed_xyz(temps[idx],g,contribution,omega[pj,pi],backend=backend)
    return {"star_intensity":integrated/omega,"star_xyz":xyz,"source_omega":source_omega,
            "star_coverage":np.clip(resolved/omega,0,1),
            "unresolved_star_omega":float(unresolved.sum()),
            "unresolved_star_omega_grid":unresolved, "captured_star_omega_grid":captured,
            "resolved_star_omega_grid":resolved, "adaptive_ray_count":len(cache),
            "adaptive_leaf_count":len(leaves),
            "adaptive_max_depth":depth,"adaptive_distortion":distortion,
            "unresolved_critical_star_indices":np.array(sorted(critical_stars),dtype=int),
            "stellar_temperature_fallback_count":int(np.count_nonzero(~np.isfinite(temps)|(temps<=0)))}
