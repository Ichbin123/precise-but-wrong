#!/usr/bin/env python3
"""
verify_order_resolution.py  --  certifies the Order-Resolution Law.

Claim (Gaussian design N(mu,sigma^2), Gaussian kernel, rho=h/sigma):
the population order-p local-polynomial estimator attenuates the degree-q
curvature of the endpoint contrast by the leading-monomial gain

        gamma_p(q; rho) = sum_{i=0}^p C(q,i) rho^{2i} / (1+rho^2)^q
                        = P( Bin(q, theta) <= p ),   theta = rho^2/(1+rho^2).

Consequences certified here:
  (A) closed forms   gamma_0(1)=1/(1+r^2), gamma_0(2)=1/(1+r^2)^2,
                     gamma_1(2)=(1+2r^2)/(1+r^2)^2,  gamma_0(q)=1/(1+r^2)^q;
  (B) gamma_p(q;rho) equals the binomial CDF  (vs direct Gaussian quadrature);
  (C) for q<=2 the WHOLE contrast attenuation equals gamma (any endpoints);
  (D) achievability: p>=q  =>  contrast = tau exactly, and DESIGN-FREE
      (also holds for a non-Gaussian design);
  (E) rate:  gamma_p(q;rho) ~ C(q,p) rho^{-2(q-p)}  as rho->inf;
  (F) strict monotone decrease in rho (binomial stochastic order).

No GPU / no data. Pure numpy/scipy/sympy. Runtime ~30-60s.
"""
import numpy as np, sympy as sp
from scipy import integrate
from scipy.stats import binom
from math import comb

# ---------- population order-p local polynomial on a general design ----------
def localpoly_point(gstar, p, h, mcoeffs, mu, design_pdf):
    def m(g): return sum(c*(g-mu)**k for k,c in enumerate(mcoeffs))
    def w(g): return np.exp(-(g-gstar)**2/(2*h*h))*design_pdf(g)
    lo, hi = mu-16*h-2, mu+16*h+2
    A=np.zeros((p+1,p+1)); b=np.zeros(p+1)
    for j in range(p+1):
        for k in range(j,p+1):
            A[j,k]=A[k,j]=integrate.quad(lambda g: w(g)*(g-gstar)**(j+k),lo,hi,limit=200)[0]
        b[j]=integrate.quad(lambda g: w(g)*(g-gstar)**j*m(g),lo,hi,limit=200)[0]
    return np.linalg.solve(A,b)[0]

def gauss_pdf(mu,sig): return lambda g: np.exp(-(g-mu)**2/(2*sig*sig))
def contrast_ratio(p,q,rho,mu,sig,glo,ghi,pdf=None):
    h=rho*sig; mc=[0]*q+[1]; pdf=pdf or gauss_pdf(mu,sig)
    hi=localpoly_point(ghi,p,h,mc,mu,pdf); lo=localpoly_point(glo,p,h,mc,mu,pdf)
    return (hi-lo)/((ghi-mu)**q-(glo-mu)**q)
def leading_gain(p,q,rho,mu=0.5,sig=0.9):
    h=rho*sig; mc=[0]*q+[1]; xs=np.linspace(-0.35,0.35,q+3)
    ys=np.array([localpoly_point(mu+x,p,h,mc,mu,gauss_pdf(mu,sig)) for x in xs])
    return np.polyfit(xs,ys,q)[0]

def gamma_cf(p,q,rho):
    r2=rho*rho; return sum(comb(q,i)*r2**i for i in range(p+1))/(1+r2)**q

ok=True
def check(name,cond):
    global ok; ok=ok and cond; print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

print("="*72); print("ORDER-RESOLUTION LAW  --  verification"); print("="*72)

# (A) symbolic closed forms + general partial-binomial-sum form + Bin-CDF identity
rho=sp.symbols('rho',positive=True); sig,x=sp.symbols('sigma x',positive=True)
s2=sig**2*rho**2/(1+rho**2); delta=-x*rho**2/(1+rho**2)
def nmom(r,mean,var): return sum(sp.binomial(r,2*i)*sp.factorial2(2*i-1)*var**i*mean**(r-2*i) for i in range(r//2+1))
def gamma_sym(p,q):
    A=sp.zeros(p+1,p+1); b=sp.zeros(p+1,1)
    for j in range(p+1):
        for k in range(p+1): A[j,k]=nmom(j+k,delta,s2)
        b[j]=sum(sp.binomial(q,i)*x**(q-i)*nmom(j+i,delta,s2) for i in range(q+1))
    return sp.simplify(sp.expand(A.solve(b)[0]).coeff(x,q))
print("\n(A) symbolic leading gain == partial binomial sum / (1+rho^2)^q:")
allsym=True
for (p,q) in [(0,1),(0,2),(0,3),(0,4),(1,2),(1,3),(2,3),(2,4),(1,1),(3,3)]:
    g=gamma_sym(p,q); pbs=sum(sp.binomial(q,i)*rho**(2*i) for i in range(p+1))/(1+rho**2)**q
    allsym = allsym and (sp.simplify(g-pbs)==0)
check("gamma_p(q;rho) = sum_{i<=p} C(q,i) rho^2i / (1+rho^2)^q  (symbolic, 10 cases)", allsym)
check("gamma_0(1)=1/(1+r^2), gamma_0(2)=1/(1+r^2)^2, gamma_1(2)=(1+2r^2)/(1+r^2)^2",
      sp.simplify(gamma_sym(0,1)-1/(1+rho**2))==0 and
      sp.simplify(gamma_sym(0,2)-1/(1+rho**2)**2)==0 and
      sp.simplify(gamma_sym(1,2)-(1+2*rho**2)/(1+rho**2)**2)==0)
check("achievability p>=q => gamma=1 (symbolic)",
      all(sp.simplify(gamma_sym(p,q)-1)==0 for (p,q) in [(1,1),(2,2),(3,3)]))

# (B) binomial-CDF identity vs direct quadrature
print("\n(B) gamma_p(q;rho) == P(Bin(q,theta)<=p) vs direct Gaussian quadrature:")
e=0
for (p,q) in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,4),(3,3)]:
    for r in [0.3,0.87,1.5,3.0]:
        th=r*r/(1+r*r); e=max(e,abs(binom.cdf(p,q,th)-leading_gain(p,q,r)))
check(f"max|Bin-CDF - quadrature gain| = {e:.1e} (<1e-6)", e<1e-6)

# (C) whole-contrast attenuation == gamma for q<=2, ANY endpoints
print("\n(C) contrast attenuation == gamma for q<=2 (asymmetric endpoints, tau!=0):")
e=0
for (p,q,cf) in [(0,1,lambda r:1/(1+r*r)),(0,2,lambda r:1/(1+r*r)**2),(1,2,lambda r:(1+2*r*r)/(1+r*r)**2)]:
    for r in [0.3,0.87,1.5,3.0]:
        e=max(e,abs(contrast_ratio(p,q,r,0.5,0.345,0.45,0.75)-cf(r)))
check(f"max|contrast ratio - closed form| = {e:.1e} (<1e-6)", e<1e-6)

# (D) achievability is DESIGN-FREE: p>=q => ratio 1 for a non-Gaussian design too
print("\n(D) achievability design-free (Gaussian AND a non-Gaussian mixture design):")
mix=lambda g: 0.6*np.exp(-(g-0.4)**2/(2*0.2**2))+0.4*np.exp(-(g-0.75)**2/(2*0.15**2))
e=0
for (p,q) in [(1,1),(2,2),(2,1)]:
    for r in [0.3,1.0,3.0]:
        e=max(e,abs(contrast_ratio(p,q,r,0.5,0.25,0.45,0.75,pdf=mix)-1.0))
check(f"non-Gaussian design: max|ratio-1| = {e:.1e} (<1e-5)", e<1e-5)

# (E) rate  gamma ~ C(q,p) rho^{-2(q-p)}
print("\n(E) large-rho rate  gamma_p(q) ~ C(q,p) rho^{-2(q-p)}:")
good=True
for (p,q) in [(0,2),(0,3),(1,3),(2,4)]:
    r=12.0; th=r*r/(1+r*r); good=good and abs(binom.cdf(p,q,th)/(comb(q,p)*r**(-2*(q-p)))-1)<0.05
check("rate constant C(q,p) matches within 5% at rho=12", good)

# (F) strict monotone decrease in rho for p<q
print("\n(F) strict monotone decrease in rho (p<q):")
mono=True
for (p,q) in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]:
    vals=[gamma_cf(p,q,r) for r in np.linspace(0.05,6,60)]
    mono=mono and all(np.diff(vals)<0)
check("gamma strictly decreasing on rho in (0,6) for 6 (p<q) pairs", mono)

print("\n"+"="*72)
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"); print("="*72)
import sys; sys.exit(0 if ok else 1)
