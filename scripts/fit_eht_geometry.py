"""Fit the frozen training-only EHT geometric control; no held-out scoring."""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

from simularity.instruments.eht.catalog import products
from simularity.instruments.eht.geometric_fit import fit_geometric_control
from simularity.instruments.eht.likelihood import ConditionalEHTLikelihood


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fractional-systematic",type=float,required=True)
    parser.add_argument("--log-gain-sigma",type=float,required=True,
                        help="Illustrative zero-mean log-gain prior width; 0 fixes gains")
    parser.add_argument("--maxiter",type=int,default=160)
    parser.add_argument("--starts-deg",type=float,nargs="+",default=[0,90,180,-90])
    args=parser.parse_args(argv)
    if (not math.isfinite(args.log_gain_sigma) or args.log_gain_sigma<0
            or args.output.exists()):
        parser.error("log gain sigma must be finite/nonnegative; output must not exist")
    dataset=products(role="train")
    fits=[]
    for p in dataset:
        table=p.load(args.directory)
        priors={s:args.log_gain_sigma for s in table.stations} if args.log_gain_sigma>0 else {}
        fits.append(ConditionalEHTLikelihood(table,fractional_systematic=args.fractional_systematic,
                                             log_gain_sigma=priors))
    start=time.perf_counter()
    result=fit_geometric_control(fits,starts=[math.radians(x) for x in args.starts_deg],
                                maxiter=args.maxiter,fit_gains=args.log_gain_sigma>0)
    result.update(data=[{"session":p.session,"sha256":p.sha256,"frequency_ghz":p.frequency_ghz}
                        for p in dataset],fractional_systematic=args.fractional_systematic,
                  log_gain_sigma=args.log_gain_sigma,wall_seconds=time.perf_counter()-start,
                  interpretation="Static geometric training control; no held-out score. "
                                 "Thermal noise plus declared systematic/gain sensitivity assumptions; "
                                 "not a calibrated covariance for time-correlated residuals.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result["attempts"][result["best_index"]],indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
