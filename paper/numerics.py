"""Independent identity-H projection and bound-aware E4 accounting."""
import numpy as np


def project(theta,cap=.2):
    a=np.atleast_2d(np.asarray(theta,dtype=float))
    lo,hi=np.min(a-cap,axis=1),np.max(a,axis=1)
    for _ in range(80):
        middle=(lo+hi)/2
        mass=np.clip(a-middle[:,None],0,cap).sum(axis=1)
        lo,hi=np.where(mass>1,middle,lo),np.where(mass>1,hi,middle)
    x=np.clip(a-((lo+hi)/2)[:,None],0,cap)
    return x[0] if np.ndim(theta)==1 else x


def utility(theta,x):
    return np.sum(np.asarray(theta)*x,axis=-1)-.5*np.sum(np.asarray(x)**2,axis=-1)


def components(theta,center,cap=.2,lam=2.):
    theta=np.asarray(theta,dtype=float)
    center=np.asarray(center,dtype=float)
    nominal=project(center,cap)
    actual=project(theta,cap)
    reflected=(lam*center-theta)/(lam-1)
    reflected_x=project(reflected,cap)
    nominal_gap=utility(theta,actual)-utility(theta,nominal)
    reverse=lam*(utility(center,nominal)-utility(center,actual))
    stability=(lam-1)*(utility(reflected,reflected_x)-utility(reflected,nominal))
    direct=(lam-1)*(utility(reflected,reflected_x)-utility(reflected,actual))
    return dict(nominal=nominal_gap,reverse=reverse,reflected=stability,score=direct,
                identity_error=np.abs(direct-nominal_gap-reverse-stability))


def feasible_on_ray(theta,center,eta,cap=.2,lam=2.):
    theta=np.asarray(theta,dtype=float)-np.mean(theta)
    center=np.asarray(center,dtype=float)-np.mean(center)
    if float(components(theta,center,cap,lam)["score"])<=eta:
        return theta
    lo,hi=0.,1.
    direction=theta-center
    for _ in range(60):
        middle=(lo+hi)/2
        if float(components(center+middle*direction,center,cap,lam)["score"])<=eta:
            lo=middle
        else:
            hi=middle
    return center+lo*direction


def decompose(theta,center,eta,nominal_upper,reference_lower,reference_upper,cap=.2,lam=2.):
    values={k:float(v) for k,v in components(theta,center,cap,lam).items()}
    lower=values["nominal"]
    if values["score"]>eta+1e-10 or nominal_upper<lower-1e-8:
        raise ValueError("Infeasible witness or invalid nominal bound")
    if reference_lower>reference_upper+1e-10:
        raise ValueError("Invalid optimal-value bounds")
    boundary=eta-values["score"]
    signed_gain=lower-reference_upper
    result=dict(eta=eta,nominal_lower=lower,nominal_upper=nominal_upper,
                nominal_pricing_gap=nominal_upper-lower,
                reference_lower=reference_lower,reference_upper=reference_upper,
                reference_gap=reference_upper-reference_lower,
                boundary_slack=boundary,reverse_gap=values["reverse"],reflected_gap=values["reflected"],
                gain_witness_to_bound=signed_gain,
                true_gain_lower=max(0.,signed_gain),true_gain_upper=nominal_upper-reference_lower,
                total_slack_lower=eta-reference_upper,total_slack_upper=eta-reference_lower,
                witness_score=values["score"],three_gap_error=values["identity_error"],
                gain_uncertainty_width=(nominal_upper-lower)+(reference_upper-reference_lower))
    result["budget_closure_error"]=abs(boundary+values["reverse"]+values["reflected"]+signed_gain-(eta-reference_upper))
    if result["true_gain_upper"]<result["true_gain_lower"]-1e-8:
        raise ValueError("Inconsistent robust-gain bounds")
    return result
