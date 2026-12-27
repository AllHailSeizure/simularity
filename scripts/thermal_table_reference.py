"""Independent thermal Stokes-I harmonic integration from Pandya et al. 2016,
Eqs 3-4, 8-11, 15, 22-23. No upstream Symphony code used.
Research reference only; assumes theta in (0,90), negligible plasma dispersion,
classical electrons; not a production evaluator. Check successive tail/node
convergence, do not use absent convergence as zero.
"""
import argparse, csv, math, time
import numpy as np
from scipy import special as s
from numpy.polynomial.legendre import leggauss
c=2.99792458e10; e=4.80320471257e-10; me=9.1093837139e-28; h=6.62607015e-27
def evaluate(T,R,angle,order,tail,B=1000.,ne=1e5):
    assert 0<angle<90 and T>0 and R>0
    t=time.perf_counter(); co=np.cos(np.deg2rad(angle)); si=np.sin(np.deg2rad(angle))
    nu=R*e*B/(2*np.pi*me*c); hi=1+tail*T
    harmonics=np.arange(math.ceil(R*si),math.floor(R*(hi+co*np.sqrt(hi*hi-1)))+1)
    x,w=leggauss(order); integ=0.
    for off in range(0,len(harmonics),1000):
        n=harmonics[off:off+1000];r=n/R;sr=np.sqrt(np.maximum(0,r*r-si*si))
        lo=np.maximum(1,(r-co*sr)/(si*si)); up=np.minimum(hi,(r+co*sr)/(si*si))
        k=up>lo;n=n[k,None];lo=lo[k,None];up=up[k,None]
        g=(up+lo)/2+(up-lo)/2*x[None,:]; beta=np.sqrt(1-1/g**2)
        mu=(1-n/R/g)/(beta*co); pitch=np.sqrt(np.maximum(0,1-mu**2))
        z=R*g*beta*si*pitch; M=(co-beta*mu)/si;N=beta*pitch
        j=s.jv(n,z); dj=(s.jv(n-1,z)-s.jv(n+1,z))/2
        integ+=np.sum((up-lo)*.5*w[None,:]*g*g*np.exp(-(g-1)/T)*(M*M*j*j+N*N*dj*dj))
    j=np.pi*e**2*nu*ne/(c*co*T*s.kve(2,1/T))*integ
    planck=2*h*nu**3/c**2/np.expm1(h*nu/(T*me*c**2))
    return j,j/planck,time.perf_counter()-t,len(harmonics)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sweep',action='store_true');p.add_argument('--compare-fit',action='store_true');a=p.parse_args()
    R=43e9/(e*1000/(2*np.pi*me*c))
    cases=[(R,60,T,[(48,40),(96,60),(192,80)]) for T in (.002,.005,.01,.05,.1,.2,.3,.5,1.,3.,10.)]
    if a.sweep:
        cases=[(r,ang,T,[(48,40),(96,60)]) for r,angs,ts in [(R,[30,60,80],[.05,.1,.2,.3,.5,1,3]),(100,[30,60,80],[.05,.1,.2,.3,.5,1]),(1000,[30,60,80],[.05,.1,.2])] for ang in angs for T in ts]
        cases += [(r,ang,T,[(128,t) for t in tails]) for r,ang,T,tails in [(100,30,.05,[80,120]),(1000,30,.05,[120,180]),(1000,60,.05,[120,180]),(1000,60,.1,[100,150]),(1000,60,.2,[100,150])]]
    if a.compare_fit:
        from simularity.transfer.synchrotron import thermal_synchrotron_emissivity as fit
    out=csv.writer(__import__('sys').stdout);out.writerow(['R','angle_deg','Theta','nodes','tail_Theta','j_cgs','alpha_cm-1','seconds','harmonics','fit_over_direct','change_from_previous'])
    for r,ang,T,rungs in cases:
        prev=None
        for order,tail in rungs:
            j,alpha,t,n=evaluate(T,r,ang,order,tail)
            ratio=fit(r*e*1000/(2*np.pi*me*c),1e5,T,1000,np.sin(np.deg2rad(ang)))/j if a.compare_fit and j else None
            change=abs(prev/j-1) if prev is not None and j else None
            out.writerow([r,ang,T,order,tail,j,alpha,t,n,ratio,change]);prev=j
