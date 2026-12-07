"""Rerun the twelve equal-center Solar controls from Appendix B.4."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experiments/solar'))
from optimization import fy_decision,model
from gurobipy import GRB


def symmetric_l2(center,radius):
    # For c<0 and r>0, scaling any sum(z)>2 down to sum(z)=2 lowers
    # -c*sum(z)+r*||z||. On that face minimizing the norm and its square
    # is equivalent. This QP avoids a degenerate conic barrier at symmetry.
    assert np.all(center==center[0]) and center[0]<0 and radius>0
    with model('solar_symmetric_l2_qp') as m:
        z=m.addMVar(4,lb=0.,ub=1.)
        m.addConstr(z.sum()==2.)
        m.setObjective(z@z,GRB.MINIMIZE);m.optimize()
        if m.Status!=GRB.OPTIMAL:raise RuntimeError(f'Symmetric QP status {m.Status}')
        value=z.X.copy()
    np.testing.assert_allclose(-center@value+radius*np.linalg.norm(value),-2*center[0]+radius,atol=1e-8,rtol=0)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/solar_symmetry.json')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    data=pd.read_csv(HERE/'data/solar_geometry.csv.gz');rows=[]
    for _,r in data.iterrows():
        center=np.full(4,r[[f'center_{j}' for j in range(4)]].mean())
        fy,certificate=fy_decision(center,r.eta)
        l2=symmetric_l2(center,r.radius)
        np.testing.assert_allclose(fy,.5,atol=1e-7,rtol=0)
        np.testing.assert_allclose(l2,.5,atol=1e-7,rtol=0)
        rows.append(dict(year=int(r.year),fy=fy.tolist(),l2=l2.tolist(),fy_gap=certificate['global_gap']))
    assert len(rows)==12
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(windows=12,all_checks_passed=True,records=rows),indent=2)+'\n',encoding='utf-8')
    print('All twelve equal-center controls return (0.5, 0.5, 0.5, 0.5).')


if __name__=='__main__':main()
