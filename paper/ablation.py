"""Refit the predictor, recalibrate three scores and solve the exact full sets."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits
from models import LP, CappedQP, SCORES, cvar

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from fy_confro.polynomial_prediction import fit_polynomial_ridge
from fy_confro.calibration import exact_split_conformal


def inputs():
    base=np.load(ROOT/'experiments/simplex/data/base.npz')
    test=np.load(ROOT/'experiments/simplex/data/test_5000.npz')
    with threadpool_limits(limits=1):
        predictor=fit_polynomial_ridge(base['train_features'],base['train_returns'],
                                      base['tune_features'],base['tune_returns'],[10.],2)
        train=predictor.predict(base['train_features'])
        cal=predictor.predict(base['calibration_features'])
        pred=predictor.predict(test['features'])
    covariance=LedoitWolf().fit(base['train_returns']).covariance_
    v=np.array([1.,-1.])
    H=covariance*np.median(abs(train[:,0]-train[:,1]))/(v@covariance@v)
    return dict(H=H,cal_d=np.diff(base['calibration_returns'],axis=1).ravel()*-1,
                cal_h=cal[:,0]-cal[:,1],h=pred[:,0]-pred[:,1],
                d=np.diff(test['returns'],axis=1).ravel()*-1)


def run(data,alpha=.05):
    q=np.arange(0,5000,5)
    settings={
        'lp':(LP(),data['cal_d'],data['cal_h'],data['h'],data['d']),
        'qp':(CappedQP(data['H'],.8),data['cal_d'],data['cal_h'],data['h'][q],data['d'][q]),
        'boundary':(CappedQP(np.eye(2),.8),np.random.default_rng(np.random.SeedSequence([20261109,202,0])).normal(.2,.2,2000),
                    np.ones(2000),np.ones(10000),np.random.default_rng(np.random.SeedSequence([20261109,202,1])).normal(.2,.2,10000))}
    summaries={};policies={}
    for name,(model,cal_d,cal_h,h,d) in settings.items():
        nominal=model.nominal(h);rows=[]
        loss=model.regret(d,nominal)
        rows.append(dict(score='PTO',n=len(h),threshold=np.nan,coverage=np.nan,mean=loss.mean(),q95=np.quantile(loss,.95),
                         cvar95=cvar(loss),moved=0,released=0,binding=int(np.sum((nominal==model.lo)|(nominal==model.hi)))))
        for score in SCORES:
            eta=exact_split_conformal(model.scores(cal_d,cal_h)[score],alpha).threshold
            cache={float(x):model.solve(float(x),eta,score) for x in np.unique(h)}
            sols=[cache[float(x)] for x in h]
            p=np.array([s.p for s in sols]);loss=model.regret(d,p)
            bound=(nominal==model.lo)|(nominal==model.hi)
            covered=model.scores(d,h)[score]<=eta
            robust=np.array([s.robust_value for s in sols])
            assert np.max((loss-robust)[covered],initial=0)<1e-8
            if score=='S2':assert not np.any(bound&(abs(p-nominal)>1e-6))
            rows.append(dict(score=score,n=len(h),threshold=eta,coverage=covered.mean(),mean=loss.mean(),q95=np.quantile(loss,.95),
                             cvar95=cvar(loss),moved=int(np.sum(abs(p-nominal)>1e-6)),
                             released=int(np.sum(bound&(abs(p-nominal)>1e-6))),binding=int(bound.sum())))
            policies[name,score]=dict(p=p,nominal=nominal,h=h,lower=np.array([s.lower for s in sols]),
                                     upper=np.array([s.upper for s in sols]),robust=robust,
                                     gain=np.array([s.gain for s in sols]),eta=eta)
        summaries[name]=pd.DataFrame(rows)
    return summaries,policies


def sensitivity(data):
    model=LP();rows=[];h=data['h'];nominal=model.nominal(h)
    for alpha,lam in [(a,2.) for a in [.05,.1,.2,.3,.4]]+[(.1,l) for l in [1.25,1.5,3.,5.]]:
        eta=exact_split_conformal(model.scores(data['cal_d'],data['cal_h'],lam)['S3'],alpha).threshold
        p=nominal.copy()
        crossing=eta>lam*abs(h)
        if eta>0:p[crossing]=(lam*h[crossing]+eta)/(2*eta)
        lo=np.where(crossing,lam*h-eta,np.where(h>=0,0.,lam*h-eta))
        hi=np.where(crossing,lam*h+eta,np.where(h>=0,lam*h+eta,0.))
        worst=np.maximum(-lo*p,hi*(1-p))
        gain=np.maximum(-lo*nominal,hi*(1-nominal))-worst
        regret=model.regret(data['d'],p)
        rows.append(dict(alpha=alpha,lambda_=lam,threshold=eta,coverage=np.mean(model.scores(data['d'],h,lam)['S3']<=eta),
                         mean=regret.mean(),cvar95=cvar(regret),moved=np.mean(abs(p-nominal)>1e-6),mean_gain=gain.mean()))
    return pd.DataFrame(rows)
