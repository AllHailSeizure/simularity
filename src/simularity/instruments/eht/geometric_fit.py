"""Bounded geometric control fit, independent of the GRRT engine."""
from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np
from scipy.optimize import minimize

from simularity.instruments.eht.beam import uas_to_radians
from simularity.instruments.eht.geometric import asymmetric_ring_visibility


def geometric_prediction(likelihood, params):
    """Use physical parameters with PA measured East of North."""
    pa = params["pa_rad"]
    return asymmetric_ring_visibility(
        likelihood.u, likelihood.v, flux_jy=params["flux_jy"],
        radius_rad=uas_to_radians(params["radius_uas"]),
        width_sigma_rad=uas_to_radians(params["width_sigma_uas"]),
        asymmetry_east=params["asymmetry"]*math.sin(pa),
        asymmetry_north=params["asymmetry"]*math.cos(pa),
    )


def fit_geometric_control(likelihoods, *, starts=(0., math.pi/2, math.pi, -math.pi/2),
                          maxiter=160, fit_gains=True):
    """Fit a common static ring to the supplied products, not a physical flow.

    Each product has its own explicitly prior-constrained station amplitude
    factors. Parameters are bounded in a declared broad comparison domain;
    multiple starting orientations mitigate local minima. No held-out data
    is loaded by this function.
    """
    likelihoods=tuple(likelihoods)
    starts=tuple(starts)
    if not likelihoods or not starts or maxiter<1 or not all(math.isfinite(s) for s in starts):
        raise ValueError("nonempty likelihoods/starts and positive maxiter required")
    gain_keys=[(i,s) for i,fit in enumerate(likelihoods)
               for s in sorted(fit.log_gain_sigma)] if fit_gains else []
    # Coordinates are scaled so optimizer steps have comparable magnitudes.
    bounds=[(math.log(.08),math.log(2.)),(.4,2.25),(.02,4.),(0.,.99),(-math.pi,math.pi)]
    bounds += [(-3*likelihoods[i].log_gain_sigma[s],3*likelihoods[i].log_gain_sigma[s])
               for i,s in gain_keys]
    norm=sum(int(f.include.sum())+len(f.triangle_indices) for f in likelihoods)

    def decode(x):
        parameters={"flux_jy":math.exp(x[0]),"radius_uas":20*x[1],
                    "width_sigma_uas":5*x[2],"asymmetry":x[3],"pa_rad":x[4]}
        gains=[{} for _ in likelihoods]
        for (i,s),v in zip(gain_keys,x[5:]):
            gains[i][s]=float(v)
        return parameters,gains

    def evaluate(x):
        parameters,gains=decode(x)
        results=[f.evaluate(geometric_prediction(f,parameters),log_gains=g)
                 for f,g in zip(likelihoods,gains)]
        return sum(r.nll for r in results),parameters,gains,results

    attempts=[]
    for start in starts:
        angle=(start+np.pi)%(2*np.pi)-np.pi
        x0=[math.log(.5),1.,.7,.35,angle]+[0.]*len(gain_keys)
        # Central differences reduce the first-order gradient bias near a
        # stationary point. SciPy switches to one-sided 3-point stencils
        # at active bounds; the objective and convergence gates are unchanged.
        result=minimize(lambda x:evaluate(x)[0]/norm,x0,method="L-BFGS-B",
                        jac="3-point",bounds=bounds,
                        options={"maxiter":maxiter,"ftol":1e-10,
                                 "gtol":1e-5,"maxls":40})
        total,params,gains,details=evaluate(result.x)
        attempts.append(dict(start_pa_rad=float(angle),success=bool(result.success),
                             message=str(result.message),iterations=int(result.nit),
                             evaluations=int(result.nfev),nll=float(total),
                             parameters=params,log_gains=gains,
                             scores=[asdict(r) for r in details]))
    # A lower non-converged objective is retained and flagged rather than
    # choosing a higher objective just because the optimizer said success.
    best=min(range(len(attempts)),key=lambda i: attempts[i]["nll"])
    return {"attempts":attempts,"best_index":best,
            "bounds":{"flux_jy":[.08,2.],"radius_uas":[8.,45.],
                      "width_sigma_uas":[.1,20.],"asymmetry":[0.,.99],
                      "pa_rad":[-math.pi,math.pi],"gain_prior_widths":
                       [f.log_gain_sigma for f in likelihoods],"gain_bounds_sigma":3.},
            "fit_gains":fit_gains,"objective_terms":norm}
