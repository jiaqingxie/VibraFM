"""Post hoc split sensitivity check from project root. Scores fixed. No training.
The three subsets of each repeat are disjoint. Repeats share molecules.
"""
from pathlib import Path
import csv, math
import numpy as np
z=np.load('campaigns/vibratrans_v3_nmi_20261213/analysis/fig6_trustworthy_full13846_fp32.npz')
def q95(scores):
    k=math.ceil(.95*(len(scores)+1))
    if k>len(scores):return np.inf
    return np.partition(scores,k-1)[k-1]
with open(Path(__file__).with_suffix('.csv'),'w') as f:
    out=csv.writer(f)
    out.writerow('dataset,replicate,n_cut,n_cal,n_test,n_cal_selected,n_test_selected,coverage_global_scaled,coverage_group_scaled,bound_global_constant,bound_group_scaled'.split(','))
    for task in ['vb','nist']:
        e=z[task+'_true_mae'].astype(float)
        u=z[task+'_ufp'].astype(float)+1e-8
        n=len(e); rows=[]
        rng=np.random.default_rng(20261223)
        for i in range(200):
            g,c,t=np.split(rng.permutation(n),[n//5,n//5+n//2])
            cutoff=np.quantile(u[g],.25)
            C=c[u[c]<=cutoff];T=t[u[t]<=cutoff]
            assert len(T)>0
            ub0=u[T]*q95(e[c]/u[c])
            ub1=u[T]*q95(e[C]/u[C])
            row=[len(g),len(c),len(t),len(C),len(T),(e[T]<=ub0).mean(),(e[T]<=ub1).mean(),q95(e[c]),ub1.mean()]
            out.writerow([task,i]+row)
            rows.append(row)
        m=np.mean(rows,0)
        print(task, m, 'narrower_pct',100*(1-m[-1]/m[-2]))

