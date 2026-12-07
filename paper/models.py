"""Exact full-domain two-asset score ablations; infinite endpoints are genuine."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fy_confro.optimization.two_asset_qp import TwoAssetQP

SCORES=("S1", "S2", "S3")


@dataclass(frozen=True)
class Solution:
    lower: float
    upper: float
    p: float
    robust_value: float
    nominal_value: float

    @property
    def gain(self):
        return self.nominal_value-self.robust_value


class LP:
    lo,hi,k,b=0.,1.,0.,0.

    def nominal(self,h):
        return np.asarray(h>=0,dtype=float)

    def regret(self,d,p):
        return np.maximum(d,0)-np.asarray(d)*p

    def components(self,d,h,lam=2.):
        d,h=np.broadcast_arrays(np.asarray(d,dtype=float),np.asarray(h,dtype=float))
        ph=self.nominal(h)
        pt=np.where(d>0,1.,np.where(d<0,0.,ph))
        r=(lam*h-d)/(lam-1)
        nominal=self.regret(d,ph)
        reverse=lam*self.regret(h,pt)
        stability=(lam-1)*self.regret(r,ph)
        return nominal,reverse,stability

    def scores(self,d,h,lam=2.):
        a,b,c=self.components(d,h,lam)
        return {"S1":a,"S2":a+b,"S3":a+b+c}

    def solve(self,h,eta,score,lam=2.):
        if eta<0 or not np.isfinite([h,eta,lam]).all() or lam<=1:
            raise ValueError("Finite h, eta>=0, lambda>1 required")
        pto=float(self.nominal(h))
        if score=="S1":
            lower,upper=(-eta,np.inf) if pto==1 else (-np.inf,eta)
        elif score=="S2":
            lower,upper=(min(0.,lam*h-eta),np.inf) if pto==1 else (-np.inf,max(0.,lam*h+eta))
        elif score=="S3":
            if eta<=lam*abs(h):
                lower,upper=(0.,lam*h+eta) if h>=0 else (lam*h-eta,0.)
            else:
                lower,upper=lam*h-eta,lam*h+eta
        else:
            raise ValueError(score)
        if np.isposinf(upper):
            p=1.
        elif np.isneginf(lower):
            p=0.
        elif lower>=0:
            p=pto if lower==upper==0 else 1.
        elif upper<=0:
            p=0.
        else:
            p=upper/(upper-lower)
        def worst(weight):
            if (np.isposinf(upper) and weight!=1) or (np.isneginf(lower) and weight!=0):
                return np.inf
            vals=[0.]
            if np.isfinite(lower): vals.append(float(self.regret(lower,weight)))
            if np.isfinite(upper): vals.append(float(self.regret(upper,weight)))
            return max(vals)
        return Solution(float(lower),float(upper),float(p),worst(p),worst(pto))

    def expected_regret(self,mean,sd,p):
        z=np.asarray(mean)/sd
        density=np.exp(-z*z/2)/np.sqrt(2*np.pi)
        return sd*density+np.asarray(mean)*(ndtr(z)-p)


class CappedQP:
    def __init__(self,H,cap=.8):
        self.reference=TwoAssetQP(H,cap)
        self.lo,self.hi=self.reference.lo,self.reference.hi
        self.k,self.b=self.reference.kappa,self.reference.b

    def nominal(self,h):
        return self.reference.optimizer(h)

    def regret(self,d,p):
        return self.reference.regret(d,p)

    def components(self,d,h,lam=2.):
        d,h=np.broadcast_arrays(np.asarray(d,dtype=float),np.asarray(h,dtype=float))
        ph,pt=self.nominal(h),self.nominal(d)
        r=(lam*h-d)/(lam-1)
        return self.regret(d,ph),lam*self.regret(h,pt),(lam-1)*self.regret(r,ph)

    def scores(self,d,h,lam=2.):
        a,b,c=self.components(d,h,lam)
        return {"S1":a,"S2":a+b,"S3":a+b+c}

    def solve(self,h,eta,score,lam=2.):
        if eta<0 or not np.isfinite([h,eta,lam]).all() or lam<=1:
            raise ValueError("Finite h, eta>=0, lambda>1 required")
        pto=float(self.nominal(h))
        if score=="S3":
            exact=self.reference.solve(h,eta,lam)
            return Solution(exact.lower,exact.upper,exact.p,exact.value,
                            float(self.reference.worst_regret(exact,pto)))
        if score not in ("S1","S2"):
            raise ValueError(score)
        w=0. if score=="S1" else lam
        a=float(self.reference.q(h)); level=eta/self.k
        linear=w*(pto-a)
        root=np.sqrt(linear*linear+2*(1+w)*level)
        # Stable roots of (1+w)t^2/2 + w(pto-a)t - eta/k = 0.
        left_step=(-linear-root)/(1+w) if linear>=0 else (-2*level/(root-linear) if root!=linear else 0.)
        right_step=(-linear+root)/(1+w) if linear<=0 else (2*level/(root+linear) if root!=-linear else 0.)
        qleft,qright=pto+left_step,pto+right_step
        if pto==self.lo:
            qleft=-np.inf
        elif qleft<self.lo:
            qleft=(1-w)*.5*(self.lo+pto)+w*a-level/(pto-self.lo)
        if pto==self.hi:
            qright=np.inf
        elif qright>self.hi:
            qright=(1-w)*.5*(self.hi+pto)+w*a+level/(self.hi-pto)
        lower,upper=self.b+self.k*qleft,self.b+self.k*qright
        if np.isneginf(lower):
            p=self.lo
        elif np.isposinf(upper):
            p=self.hi
        else:
            p=self.reference._mean_clipped(qleft,qright)
        def worst(weight):
            if (np.isposinf(upper) and weight!=self.hi) or (np.isneginf(lower) and weight!=self.lo):
                return np.inf
            vals=[0.]
            if np.isfinite(lower): vals.append(float(self.regret(lower,weight)))
            if np.isfinite(upper): vals.append(float(self.regret(upper,weight)))
            return max(vals)
        return Solution(float(lower),float(upper),float(p),worst(p),worst(pto))

    def expected_regret(self,mean,sd,p):
        mean=np.asarray(mean); p=np.asarray(p)
        mq=(mean-self.b)/self.k; sq=sd/self.k
        zl=(self.lo-mq)/sq; zu=(self.hi-mq)/sq
        pl,pu=ndtr(zl),ndtr(-zu)
        fl=np.exp(-zl*zl/2)/np.sqrt(2*np.pi)
        fu=np.exp(-zu*zu/2)/np.sqrt(2*np.pi)
        # Use differences of lower-tail moments; normal tails below the machine
        # precision contribute no numerically meaningful regret in this study.
        first_l=mq*pl-sq*fl
        first_u=mq*pu+sq*fu
        second_l=(mq*mq+sq*sq)*pl-sq*(mq+self.lo)*fl
        second_u=(mq*mq+sq*sq)*ndtr(zu)-sq*(mq+self.hi)*fu
        expected_value=(self.lo*first_l-.5*self.lo**2*pl
                        +.5*(second_u-second_l)
                        +self.hi*first_u-.5*self.hi**2*pu)
        return self.k*(expected_value+.5*p*p-mq*p)


def cvar(values):
    values=np.asarray(values)
    n=values.shape[-1];mass=.05*n;count=int(np.ceil(mass-1e-12))
    tail=np.partition(values,n-count,axis=-1)[...,-count:]
    return (tail.sum(axis=-1)-(count-mass)*tail.min(axis=-1))/mass
