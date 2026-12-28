"""Build and independently validate the bounded thermal coefficient table.

Run e.g. python scripts/build_thermal_table.py --work-dir /tmp/thermal-reference
Add --emit-source only to intentionally replace generated sources after the
maximum relative error gate passes. No NPZ is committed. Reference formulas
are in thermal_table_reference.py; all data generated from those equations.
"""
from __future__ import annotations
import argparse, pathlib, math, time, itertools, functools, hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import thermal_table_reference as ref
ref.leggauss=functools.lru_cache()(ref.leggauss)
SCALE=100000
def node(p):
    T,R,a=p
    last=None
    # numerical evidence target 0.2% per node, tighten both order and tail
    for order,tail in [(32,36),(64,60),(96,90),(128,135),(192,200)]:
        j,_,_,_=ref.evaluate(T,R,a,order,tail)
        if j>0 and last and abs(j/last-1)<=.002:
            return (math.log(j*ref.c/(1e5*ref.e**2*(ref.e*1000/(2*math.pi*ref.me*ref.c)))),order,tail,abs(j/last-1))
        last=j
    raise RuntimeError(f'unconverged {p}')

def val(p):
 T,R,a=p; order,tail=64,60
 last=ref.evaluate(T,R,a,order,tail)[0]
 while order<=192:
  jn=ref.evaluate(T,R,a,order*2,tail)[0]
  jt=ref.evaluate(T,R,a,order*2,tail*1.5)[0]
  if jt>0 and last>0 and jn>0 and max(abs(jn/last-1),abs(jt/jn-1))<.0005:
   return (math.log(jt*ref.c/(1e5*ref.e**2*(ref.e*1000/(2*math.pi*ref.me*ref.c)))),abs(jn/last-1),abs(jt/jn-1))
  last=jt;order*=2;tail*=1.5
 raise RuntimeError(f'unconverged {p}')

def build(work):
    T=np.geomspace(.002,.2,17);R=np.linspace(12,20,33);A=np.linspace(45,65,17)
    L=7;Rf=np.linspace(12.75,20.,59);Af=np.linspace(44.375,63.125,31)
    warm_cases=list(itertools.product(T[L:],R,A))
    fine_cases=list(itertools.product(T[:L],Rf,Af)); start=time.perf_counter()
    with ProcessPoolExecutor(2) as pool:
        warm_raw=np.asarray(list(pool.map(node,warm_cases,chunksize=16)))
        raw=np.asarray(list(pool.map(node,fine_cases,chunksize=16)))
    fine=np.rint(raw[:,0].reshape(L,len(Rf),len(Af))*SCALE)/SCALE
    coarse=np.rint(warm_raw[:,0].reshape(len(T)-L,len(R),len(A))*SCALE)/SCALE
    print("training nodes",len(warm_cases)+len(fine_cases),"elapsed",time.perf_counter()-start,
          "max successive change",max(raw[:,3].max(),warm_raw[:,3].max()))
    np.savez(work/'fine.npz',L=L,T=T,R=R,A=A,Rf=Rf,Af=Af,fine=fine,coarse=coarse,raw=raw,warm_raw=warm_raw)

def validate(work):
    d=np.load(work/'fine.npz')
    L=int(d['L']);T,R,A,Rf,Af,fine,coarse=(d[k] for k in ('T','R','A','Rf','Af','fine','coarse'))
    rng=np.random.default_rng(17904)
    pts=np.column_stack([np.exp(rng.uniform(np.log(.002),np.log(.2),512)),rng.uniform(13,20,512),rng.uniform(45,62.5,512)])
    cold=np.column_stack([np.exp(rng.uniform(np.log(.002),np.log(.0065),1024)),rng.uniform(13,20,1024),rng.uniform(45,62.5,1024)])
    tc=np.sqrt(T[:4]*T[1:5]);rc=(Rf[:-1]+Rf[1:])/2;ac=(Af[:-1]+Af[1:])/2
    # Stratified chessboard subset of fine cells, shifted from previous grid.
    mids=np.array([p for i,p in enumerate(itertools.product(tc,rc[(rc>13)&(rc<20)],ac[(ac>45)&(ac<62.5)])) if i%4==1])
    pts=np.concatenate([pts,cold,mids,[[.002,15.361263058287413,60],[.005,15.361263058287413,60],[.01,15.361263058287413,60],[.05,15.361263058287413,60]]]);start=time.perf_counter()
    with ProcessPoolExecutor(2) as pool:
       vals=np.asarray(list(pool.map(val,pts,chunksize=16)))
    def lagrange(grid,x):
       i=np.clip(np.searchsorted(grid,x)-2,0,len(grid)-4);xx=grid[i:i+4]
       w=np.array([np.prod([(x-xx[k])/(xx[j]-xx[k]) for k in range(4) if k!=j]) for j in range(4)])
       return i,w
    def predict(p):
       i,w=lagrange(np.log(T),np.log(p[0]));result=0
       for k in range(i,i+4):
         if k<L:rr,aa,v=Rf,Af,fine[k]
         else:rr,aa,v=R,A,coarse[k-L]
         j,y=lagrange(rr,p[1]);q,z=lagrange(aa,p[2]);result+=w[k-i]*np.einsum('j,k,jk',y,z,v[j:j+4,q:q+4])
       return result
    pr=np.array([predict(p) for p in pts]);err=np.expm1(pr-vals[:,0])
    print('count',len(pts),'time',time.perf_counter()-start,'max node/tail changes',vals[:,1:].max(0),'max validation',abs(err).max(),'median',np.median(abs(err)),'p95',np.quantile(abs(err),.95),flush=True)
    for p,e in zip(pts[-4:],err[-4:]):print('fixture',p,e)
    for idx in np.argsort(abs(err))[-12:]:print('bad',pts[idx],err[idx])
    np.savez(work/'validation-fine.npz',pts=pts,vals=vals,pr=pr,err=err)
    if abs(err).max()>.05: raise SystemExit("FAILED maximum relative error gate")

def emit(work,root):
    d=np.load(work/"fine.npz")
    data=np.rint(np.concatenate([d['fine'].ravel(),d['coarse'].ravel()])*1e5).astype('<i4')
    checksum=hashlib.sha256(data.tobytes()).hexdigest()
    dest=root/'src/simularity/transfer'; cxx=root/'cpp/src'
    chunks=[]
    for i in range(0,len(data),4096):
        name=f'_thermal_table_values_{i//4096}.inc'; chunks.append(name)
        lines=['// Generated #179 log coefficient values (natural logarithm times 100000).']
        # C++ and Python parse the same canonical comma-separated integer resource.
        for j in range(i,min(i+4096,len(data)),12):
            lines.append('    '+', '.join(str(int(v)) for v in data[j:min(j+12,i+4096,len(data))])+',')
        (cxx/name).write_text('\n'.join(lines)+'\n')
    meta=f'''"""Generated thermal table metadata; see scripts/build_thermal_table.py."""
    from importlib.resources import files
    from pathlib import Path

    SCALE = 100000
    CHECKSUM = "{checksum}"
    T_COUNT = {len(d['T'])}
    FINE_COUNT = {int(d['L'])}
    FINE_SHAPE = {(len(d['Rf']),len(d['Af']))}
    COARSE_SHAPE = {(len(d['R']),len(d['A']))}
    GRID_BOUNDS = ((0.002, 0.2), (12.0, 20.0), (45.0, 65.0))
    FINE_BOUNDS = ((12.75, 20.0), (44.375, 63.125))
    DOMAIN_BOUNDS = ((0.002, 0.2), (13.0, 20.0), (45.0, 62.5))
    _FILES = {tuple(chunks)!r}


    def _value_root():
        # An actual source checkout always reads its canonical native files;
        # do not prefer potentially stale data from an old editable build.
        checkout = Path(__file__).resolve().parents[3]
        source = checkout / "cpp" / "src"
        if (checkout / "cpp" / "CMakeLists.txt").is_file() and (
            checkout / "pyproject.toml"
        ).is_file():
            if all((source / name).is_file() for name in _FILES):
                return source
            raise FileNotFoundError("incomplete source thermal coefficient table")

        # Installed wheels carry exact copies, independent of any checkout.
        packaged = files(__package__)
        if all(packaged.joinpath(name).is_file() for name in _FILES):
            return packaged
        raise FileNotFoundError("incomplete packaged thermal coefficient table")


    _ROOT = _value_root()
    LOG_VALUES = tuple(
        int(value)
        for name in _FILES
        for line in _ROOT.joinpath(name).read_text(encoding="ascii").splitlines()
        if not line.startswith("//")
        for value in line.split(",") if value.strip()
    )
    '''
    (dest/'_thermal_table_data.py').write_text('\n'.join(line[4:] if line.startswith('    ') else line for line in meta.splitlines()).rstrip()+'\n')
    head='''// Generated thermal table metadata; see scripts/build_thermal_table.py.
    #pragma once
    #include <array>
    #include <cstdint>
    #include <string_view>
    namespace simularity::table_data {
    inline constexpr double scale=100000.0;
    inline constexpr std::string_view checksum="'''+checksum+'''";
    inline constexpr int t_count=17;
    inline constexpr int fine_count=7;
    inline constexpr std::array<int,2> fine_shape={59,31}, coarse_shape={33,17};
    inline constexpr std::array<std::array<double,2>,3> grid_bounds={{{.002,.2},{12.,20.},{45.,65.}}};
    inline constexpr std::array<std::array<double,2>,2> fine_bounds={{{12.75,20.},{44.375,63.125}}};
    inline constexpr std::array<std::array<double,2>,2> coarse_bounds={{{12.,20.},{45.,65.}}};
    inline constexpr std::array<std::array<double,2>,3> bounds={{{.002,.2},{13.,20.},{45.,62.5}}};
    inline constexpr std::array<std::int32_t,'''+str(len(data))+'''> log_values={
    '''
    head='\n'.join(line[4:] if line.startswith('    ') else line for line in head.splitlines()).rstrip()+'\n'
    for name in chunks:head+=f'#include "{name}"\n'
    head+='};\n}\n'
    (cxx/'thermal_table_data.hpp').write_text(head)
    print('checksum',checksum,'values',len(data),'chunks',chunks)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir",type=pathlib.Path,required=True)
    p.add_argument("--reuse",action="store_true",help="Reuse already generated training checkpoint; validation still runs")
    p.add_argument("--emit-source",action="store_true",help="Replace generated source only after successful validation")
    a=p.parse_args();a.work_dir.mkdir(parents=True,exist_ok=True)
    if not a.reuse:build(a.work_dir)
    validate(a.work_dir)
    if a.emit_source:emit(a.work_dir,pathlib.Path(__file__).resolve().parents[1])
