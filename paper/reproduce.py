"""Recompute Tables 1–15 and Figures 3–4 from compact evidence and raw LP data.

No Gurobi solve is performed here. Global bounds are stored numerical certificates;
use certify.py to rerun pricing, or the experiment runners for new optimization.
"""
from pathlib import Path
import argparse,itertools,json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ablation import inputs,run,sensitivity
from models import cvar,CappedQP
from numerics import project,utility,components,decompose

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
LABELS={'pto':'PTO','fy_rr':'FY','l2_ro':'Residual L2','box_ro':'Residual Box',
        'l2_objective_ro':'Residual L2','box_objective_ro':'Residual Box',
        'residual_ellipsoid_objective_ro':'Residual Ellipsoid','knn_ellipsoid_objective_ro':'KNN RO',
        'knn_local_labels_objective_ro':'KNN RO','residual_ellipsoid_regret_ro':'Residual Ellipsoid (regret)',
        'global_ellipsoid_objective_ro':'Global Ellipsoid'}


def read(name):return pd.read_csv(DATA/(name+'.csv.gz'))


def metrics(frame,coverage):
    return pd.DataFrame([dict(method=LABELS.get(m,m),n=len(g),mean=g.regret.mean(),
        q95=g.regret.quantile(.95),cvar95=cvar(g.regret.to_numpy()),
        coverage=np.nan if LABELS.get(m,m)=='PTO' else g[coverage].mean()) for m,g in frame.groupby('method',sort=False)])


def reproduce(output):
    if output.exists():raise FileExistsError('Choose a new output directory: '+str(output))
    output.mkdir(parents=True)
    tables={}
    def save(name,frame):
        tables[name]=frame;frame.to_csv(output/(name+'.csv'),index=False)
    native=read('native_qp');extra=read('native_extra')
    k2=native[native.case_id.eq('learned_k2p0')]
    all_native=pd.concat([k2,extra],ignore_index=True)
    save('table01',metrics(all_native,'parameter_covered'))
    a=np.load(DATA/'portfolio.npz');methods=a['methods'];x=a['decisions'];h=a['centers'];theta=a['theta'];mu=a['mu']
    assert x.shape==(6,1000,20)
    np.testing.assert_allclose(x.sum(axis=2),1,atol=1e-8)
    assert x.min()>-1e-8 and x.max()<.2+1e-8
    losses=utility(theta,project(theta))[None,:]-utility(theta[None,:,:],x)
    assert np.max(a['upper'][1:]-a['lower'][1:])<=1e-6+1e-12
    for i in range(1,6):assert np.max((losses[i]-a['upper'][i])[a['covered'][i].astype(bool)],initial=0)<1e-7
    save('table02',pd.DataFrame([dict(method=str(m),n=1000,mean=losses[i].mean(),q95=np.quantile(losses[i],.95),
        cvar95=cvar(losses[i]),coverage=a['covered'][i].mean()) for i,m in enumerate(methods)]))
    eta=float(a['eta']);nominal=project(h);witness=a['nominal_witness']
    decomposition=pd.DataFrame([decompose(witness[i],h[i],eta,a['nominal_upper'][i],a['lower'][1,i],a['upper'][1,i]) for i in range(1000)])
    assert decomposition.nominal_pricing_gap.max()<1e-7
    assert decomposition.budget_closure_error.max()<1e-10
    keys=['boundary_slack','reverse_gap','reflected_gap','gain_witness_to_bound']
    save('table03',pd.DataFrame([dict(component=k,mean=decomposition[k].mean(),
        share=decomposition[k].mean()/decomposition.total_slack_lower.mean()) for k in keys]))
    solar=read('solar');vertices=np.array([v for v in itertools.product([0.,1.],repeat=4) if sum(v)>=2])
    t=solar[[f'theta_{i}' for i in range(4)]].to_numpy();z=solar[[f'z_{i}' for i in range(4)]].to_numpy()
    np.testing.assert_allclose(np.max(t@vertices.T,axis=1)-np.sum(t*z,axis=1),solar.regret,atol=1e-10)
    save('table04',metrics(solar,'covered'))
    data=inputs();abl,policies=run(data)
    save('table05',abl['lp']);save('table09',abl['qp']);save('table10',abl['boundary'])
    simplex=read('simplex');test=np.load(HERE.parent/'experiments/simplex/data/test_5000.npz')['returns']
    ids=simplex.row_id.to_numpy(int);weights=simplex.w1.to_numpy()
    np.testing.assert_allclose(np.max(test[ids],axis=1)-test[ids,0]*weights-test[ids,1]*(1-weights),simplex.regret,atol=1e-10)
    t6=metrics(simplex,'parameter_covered');pto=simplex[simplex.method.eq('pto')].sort_values('row_id').w1.to_numpy()
    moves={LABELS.get(m,m):np.mean(np.sqrt(2)*abs(g.sort_values('row_id').w1.to_numpy()-pto)) for m,g in simplex.groupby('method')}
    t6['movement']=t6.method.map(moves);save('table06',t6)
    save('table07',sensitivity(data))
    # Re-solve the full two-asset FY intervals independently at alpha=.1.
    model=CappedQP(data['H'],.8)
    scores=model.scores(data['cal_d'],data['cal_h'])['S3'];threshold=np.sort(scores)[int(np.ceil(2001*.9))-1]
    anchors=data['h'][::5];sols=[model.solve(float(v),threshold,'S3') for v in anchors]
    crossing=np.array([any(s.lower<c<s.upper for c in [model.b+model.k*model.lo,model.b+model.k*model.hi]) for s in sols])
    save('table08',pd.DataFrame([dict(crosses_regions=bool(flag),n=int(np.sum(crossing==flag)),
        positive_gain=sum(s.gain>1e-7 for s,f in zip(sols,crossing) if f==flag),
        mean_gain=np.mean([s.gain for s,f in zip(sols,crossing) if f==flag]),
        mean_displacement=np.mean([abs(s.p-model.nominal(v)) for s,v,f in zip(sols,anchors,crossing) if f==flag])) for flag in [False,True]]))
    save('table11a',pd.DataFrame([dict(group=name,n=len(g),mean_error=g.global_objective_gap.mean(),
        max_error=g.global_objective_gap.max(),max_decision_error=g.weight_error.max())
        for name,g in [('prescribed',read('geometry')),('test',read('two_asset'))]]))
    glob=read('global_qp')
    save('table11b',pd.DataFrame([dict(group=name,n=len(glob),count_at_1e6=int(np.sum(glob[col]<=1e-6)),
        mean_error=glob[col].mean(),max_error=glob[col].max()) for name,col in [('heuristic','heuristic_error_upper'),('reference','reference_gap')]]))
    save('table11c',pd.DataFrame([dict(alpha=alpha,n=len(g),count_above_1e6=int(np.sum(g.missed_value>1e-6)),
        mean_error=g.missed_value.mean(),max_error=g.missed_value.max()) for alpha,g in read('pricing').groupby('alpha')]))
    delta=x[1]-nominal;benefit=np.sum((mu-h)*delta,axis=1);cost=utility(h,nominal)-utility(h,x[1]);noise=np.sum((theta-mu)*delta,axis=1)
    np.testing.assert_allclose(losses[0]-losses[1],benefit-cost+noise,atol=1e-10)
    save('table12',pd.DataFrame([dict(component=k,mean=v.mean()) for k,v in
        [('bias_benefit',benefit),('negative_opportunity_cost',-cost),('conditional_gain',benefit-cost),('noise',noise),('realized_gain',losses[0]-losses[1])]]))
    score=components(theta,h)['score'];inside=score<=eta
    events={'score_coverage':inside,'threshold_regret':losses[1]<=eta,
            'nominal_certificate':losses[0]<=a['nominal_upper'],'fy_certificate':losses[1]<=a['upper'][1]}
    cover=[]
    for name,ev in events.items():
        count=int(ev.sum());ci=binomtest(count,1000).proportion_ci(method='wilson')
        cover.append(dict(event=name,n=1000,count=count,coverage=count/1000,low=ci.low,high=ci.high))
    save('table13',pd.DataFrame(cover))
    # Original paired, fixed-fit bootstrap protocol for Table 14 (native objectives).
    values={m:g.sort_values('index').regret.to_numpy() for m,g in all_native.groupby('method')}
    ids=np.random.default_rng(20260925).integers(0,1000,size=(2000,1000))
    fy=values['fy_rr'];fy_sample=fy[ids];paired=[]
    for name,v in values.items():
        if name=='fy_rr':continue
        sample=v[ids]
        for metric,point,draws in [('mean',(fy-v).mean(),fy_sample.mean(axis=1)-sample.mean(axis=1)),
                                 ('cvar95',cvar(fy)-cvar(v),cvar(fy_sample)-cvar(sample))]:
            lo,hi=np.quantile(draws,[.025,.975]);paired.append(dict(reference=LABELS[name],metric=metric,difference=point,low=lo,high=hi))
    save('table14',pd.DataFrame(paired))
    alphas=pd.concat([native.assign(alpha=.1),read('alpha_qp')],ignore_index=True)
    alphas['kappa']=alphas.case_id.str.replace('learned_k','').str.replace('p','.').astype(float)
    table15=pd.DataFrame([dict(kappa=k,alpha=a,method=LABELS[m],mean=g.regret.mean(),cvar95=cvar(g.regret.to_numpy()),movement=g.movement_l2.mean())
        for (k,a,m),g in alphas.groupby(['kappa','alpha','method'])])
    save('table15',table15)
    figure3(output,policies['lp','S3'])
    figure4(output,table15)
    checks={'table01_means':tables['table01'].set_index('method')['mean'].mul(1000).round(3).to_dict(),
            'table02_means':tables['table02'].set_index('method')['mean'].mul(1000).round(3).to_dict(),
            'released_qp':int(tables['table09'].set_index('score').loc['S3','released']),
            'fy_regret_coverage':int(tables['table13'].set_index('event').loc['fy_certificate','count']),
            'certificate_tightening_pct':100*decomposition.total_slack_lower.mean()/eta}
    # Displayed manuscript values, independent of the stored per-instance inputs.
    assert checks['table01_means']=={'PTO':3.172,'FY':2.888,'Residual L2':5.282,'Residual Box':3.236,'Residual Ellipsoid':5.274,'KNN RO':5.339}
    assert checks['table02_means']=={'PTO':3.172,'FY':2.888,'Residual L2':3.259,'Residual Box':4.179,'Residual Ellipsoid':3.263,'KNN RO':3.374}
    assert checks['released_qp']==838 and checks['fy_regret_coverage']==950
    assert round(checks['certificate_tightening_pct'],2)==68.64
    assert round(float(abl['boundary'].set_index('score').loc['S3','coverage'])*100,2)==95.06
    assert int(abl['lp'].set_index('score').loc['S3','moved'])==423
    assert len(t6)==8 and round(t6.set_index('method').loc['Global Ellipsoid','mean'],4)==4.2643
    assert tables['table08'].n.tolist()==[43,957] and tables['table08'].positive_gain.tolist()==[0,919]
    assert tables['table11b'].count_at_1e6.tolist()==[919,1000]
    assert tables['table11c'].count_above_1e6.tolist()==[9,2,5,0]
    assert tables['table13']['count'].tolist()==[893,1000,951,950]
    np.testing.assert_allclose(tables['table12']['mean']*1000,[.300257,-.020679,.279577,.003849,.283426],atol=5e-7,rtol=0)
    assert len(table15)==80
    asset_benefit=np.mean((mu-h)*delta,axis=0)
    pd.DataFrame({'asset':np.arange(1,21),'bias_benefit':asset_benefit}).to_csv(output/'asset_contributions.csv',index=False)
    geometry=read('solar_geometry');center=geometry[[f'center_{j}' for j in range(4)]].to_numpy()
    ratio=np.linalg.norm(center-center.mean(axis=1)[:,None],axis=1)/geometry.radius.to_numpy()
    solar_fy=solar[solar.method.eq('FY')].sort_values('date')[[f'z_{i}' for i in range(4)]].to_numpy()
    solar_l2=solar[solar.method.eq('Residual L2')].sort_values('date')[[f'z_{i}' for i in range(4)]].to_numpy()
    checks.update(positive_conditional_gain=int(np.sum(benefit-cost>0)),realized_gain_positive=int(np.sum(losses[0]>losses[1])),
                  asset3_7_benefit_share_pct=100*(asset_benefit[2]+asset_benefit[6])/asset_benefit.sum(),
                  outside_set_but_certificate_covered=int(np.sum(~inside&(losses[1]<=a['upper'][1]))),
                  solar_max_contrast_radius_ratio=float(ratio.max()),
                  solar_max_fy_l2_distance=float(np.linalg.norm(solar_fy-solar_l2,axis=1).max()))
    assert checks['positive_conditional_gain']==1000 and checks['realized_gain_positive']==921
    assert round(checks['asset3_7_benefit_share_pct'],2)==99.62
    assert checks['outside_set_but_certificate_covered']==57
    checks.update(tables_written=len(tables),all_checks_passed=True,scope='Frozen policy/certificate replay; exact ablations newly solved; no global optimizer rerun')
    (output/'validation.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(checks,indent=2))


def figure3(output,s):
    scale=abs(s['h'])/(s['eta']/2)
    mapped=np.where(scale<=1,scale,1+np.log10(np.maximum(scale,1)))
    moved=abs(s['p']-s['nominal'])
    fig,axes=plt.subplots(1,2,figsize=(8,3),layout='constrained')
    axes[0].scatter(mapped,moved,s=5,alpha=.5);axes[0].axvline(1,color='gray',ls='--')
    axes[0].set(xlabel='Normalized predicted gap (linear to 1; log thereafter)',ylabel='Allocation transferred from PTO')
    before=s['robust']+s['gain'];axes[1].scatter(before,s['robust'],s=5,alpha=.5)
    lim=max(before.max(),s['robust'].max());axes[1].plot([0,lim],[0,lim],'--',color='gray')
    axes[1].set(xlabel='PTO worst-case regret',ylabel='Optimized FY worst-case regret')
    fig.savefig(output/'figure03.pdf');plt.close(fig)


def figure4(output,frame):
    fig,axes=plt.subplots(1,2,figsize=(8,3),layout='constrained')
    for name,g in frame[frame.alpha.eq(.1)].groupby('method'):
        g=g.sort_values('kappa');axes[0].plot(g.kappa,g.cvar95*1000,'o-',label=name);axes[1].plot(g.kappa,g.movement,'o-',label=name)
    axes[0].set(xlabel='Historical shift kappa',ylabel='CVaR95 (x1000)');axes[1].set(xlabel='Historical shift kappa',ylabel='Mean distance from PTO')
    axes[0].legend(fontsize=7);fig.savefig(output/'figure04.pdf');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/revised')
    reproduce(parser.parse_args().output)
