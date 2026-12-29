"""Training-frozen, marginal predictive coverage diagnostics on raw EHT predictions.

No fits, calibration updates, or posterior snapshot selection. Use a predeclared
uniform ensemble prior and the score's same isotropic noise model. The closure
coverage uses unconditional synthetic complex-noise draws, not the conditional
likelihood used for scoring. Coverage counts correlated rows; they are
descriptive proportions, not independent binomial experiments.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import rice
from simularity.instruments.eht.catalog import products
from simularity.instruments.eht.likelihood import ConditionalEHTLikelihood
from simularity.inference import write_report
from eht_freeze_contract import verify_envelope, file_sha, data_identity

LEVELS = (.5, .8, .9, .95)
DRAWS = 8192
SEED = 20261229


def summarize_pit(pit, *, radial=False):
    pit=np.asarray(pit)
    if not np.all(np.isfinite(pit)) or np.any((pit<0)|(pit>1)):
        raise ValueError("invalid predictive ranks")
    counts={}
    for level in LEVELS:
        included=(pit <= level) if radial else ((pit >= (1-level)/2)&(pit <= (1+level)/2))
        counts[str(level)]={"count":int(included.sum()),"fraction":float(included.mean()) if len(pit) else None}
    return {"rows":len(pit),"coverage":counts}


def amplitude_pit(observed, sigma, models, floor):
    amplitude=np.abs(models)
    noise=np.hypot(sigma[None,:],floor*amplitude)
    pit=rice.cdf(observed[None,:],amplitude/noise,scale=noise).mean(axis=0)
    if not np.all(np.isfinite(pit)) or np.any((pit < -1e-12) | (pit > 1+1e-12)):
        raise ValueError("Rice predictive CDF outside finite probability range")
    return np.clip(pit,0.,1.)


def wrap(phase):
    return (phase+np.pi)%(2*np.pi)-np.pi


def coverage_triangles(records,include):
    """Freeze edge-disjoint triangles using only timestamp and station IDs.

    The scoring likelihood's SNR-based ordering depends on measured noisy
    amplitudes. Unconditional phase-noise coverage cannot reuse that selection.
    Sort canonical station triples lexicographically, independent of amplitudes.
    """
    grouped=defaultdict(dict)
    for i,r in enumerate(records):
        if not include[i]:
            continue
        time=r.utc_datetime if r.mjd_anchor is not None else r.time_utc
        pair=tuple(sorted((r.station_1,r.station_2)))
        if pair in grouped[time]:
            raise ValueError("duplicate baseline at exact timestamp")
        grouped[time][pair]=(i,1 if pair[0]==r.station_1 else -1)
    indices,signs=[],[]
    for pairs in grouped.values():
        stations=sorted({s for pair in pairs for s in pair})
        used=set()
        for a,b,c in combinations(stations,3):
            edges=((a,b),(b,c),(a,c))
            if not all(e in pairs for e in edges):
                continue
            rows=[pairs[e] for e in edges]
            ids=tuple(i for i,_ in rows)
            if used.intersection(ids):
                continue
            used.update(ids)
            indices.append(ids)
            signs.append((rows[0][1],rows[1][1],-rows[2][1]))
    return np.asarray(indices,dtype=int).reshape(-1,3),np.asarray(signs,dtype=float).reshape(-1,3)


def closure_radial_rank(lk,models, rng, *, indices, signs, draws=DRAWS):
    # Equal prior member for the whole synthetic observation, never
    # selected from residuals. Same prior samples across all triangles.
    members=rng.integers(models.shape[0],size=draws)
    result=[]
    fallback=0
    for start in range(0,len(indices),32):
        ids=indices[start:start+32]
        factors=signs[start:start+32]
        means=models[:,ids]
        # Orientation determined by model predictions, not observed phases.
        centers=np.sum(np.angle(means)*factors[None,:,:],axis=-1)
        resultant=np.mean(np.exp(1j*centers),axis=0)
        zero=np.abs(resultant)<1e-12
        fallback+=int(zero.sum())
        center=np.where(zero,0.,np.angle(resultant))
        observed=np.sum(lk.phase[ids]*factors,axis=-1)
        distance=np.abs(wrap(observed-center))
        chosen=means[members]
        sigma=np.hypot(lk.sigma[ids][None,:,:],lk.fractional_systematic*np.abs(chosen))
        noise=sigma*(rng.standard_normal(chosen.shape)+1j*rng.standard_normal(chosen.shape))
        simulated=np.sum(np.angle(chosen+noise)*factors[None,:,:],axis=-1)
        sim_distance=np.abs(wrap(simulated-center[None,:]))
        result.extend(((np.count_nonzero(sim_distance<=distance,axis=0)+.5)/(draws+1)).tolist())
    return np.asarray(result),fallback


def run(candidate_path,score_path,predictions,directory):
    candidate=json.loads(candidate_path.read_text(encoding="utf-8"))
    receipt=json.loads(score_path.read_text(encoding="utf-8"))
    c=verify_envelope(candidate,"frozen-candidate")
    s=verify_envelope(receipt,"observation-score")
    role=s["role"]
    if (role not in ("validation","heldout","external") or not s["valid"] or s["candidate_sha256"]!=candidate["sha256"]
            or s["evaluation_policy"]!=c["evaluation_policy"] or s["data"]!=data_identity(role)
            or s["raw_prediction_sha256"]!=file_sha(predictions)):
        raise ValueError("prediction archive/protocol does not match score receipt")
    rng=np.random.default_rng(SEED)
    results=[]
    with np.load(predictions,allow_pickle=False) as arrays:
        expected=set()
        if c["model_kind"] not in ("riaf","grmhd","geometry","baseline"):
            raise ValueError("unknown frozen candidate model")
        for product in products(role=role):
            lk=ConditionalEHTLikelihood(product.load(directory),fractional_systematic=c["evaluation_policy"]["fractional_systematic"])
            if c["model_kind"]=="grmhd":
                keys=[snap["sha256"]+"_"+product.filename for snap in c["training_manifest"]["configuration"]["snapshots"]]
            else:
                keys=[product.filename]
            expected.update(keys)
            models=np.stack([arrays[key] for key in keys])
            if models.shape!=(len(keys),len(lk.records)) or not np.all(np.isfinite(models)):
                raise ValueError("invalid per-observation visibility array")
            mask=lk.include
            amp=amplitude_pit(lk.observed[mask],lk.sigma[mask],models[:,mask],lk.fractional_systematic)
            indices, signs = coverage_triangles(lk.records,lk.include)
            clo,fallback=closure_radial_rank(lk,models,rng,indices=indices,signs=signs)
            results.append({"session":product.session,"product_sha256":product.sha256,"members":len(keys),
                "amplitude":summarize_pit(amp),"closure":summarize_pit(clo,radial=True),
                "closure_zero_resultant_center_fallback":fallback,
                "likelihood_closure_rows":len(lk.triangle_indices)})
        if expected != set(arrays.files):
            raise ValueError("unexpected prediction arrays")
    return {"candidate_sha256":candidate["sha256"],"score_sha256":receipt["sha256"],
            "prediction_sha256":file_sha(predictions),"role":role,"policy":c["evaluation_policy"],
            "seed":SEED,"closure_draws":DRAWS,"notes":"Marginal predictive coverage; equal prior snapshot weights; no fit or measurement-derived member selection. Amplitudes exact Rice CDF; closure symmetric circular arcs about model-only mean orientation, unconditional complex thermal noise simulation on an observation-amplitude-independent, lexicographically selected edge-disjoint triangle subset (different from likelihood SNR selection). Correlated rows do not imply independent binomial confidence.","results":results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for option in ("candidate","score","predictions","directory","output"):
        p.add_argument("--"+option,type=Path,required=True)
    a=p.parse_args()
    write_report(a.output,run(a.candidate,a.score,a.predictions,a.directory))


if __name__=="__main__":
    main()
