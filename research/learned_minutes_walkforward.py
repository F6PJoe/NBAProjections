import sys, os; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"; sys.path.insert(0,"research"); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, time; from _gbt import GBT
from concurrent.futures import ProcessPoolExecutor
D=sys.argv[1]; z=np.load(D+"/lm.npz"); X,y=z["X"],z["y"]; R=pd.read_parquet(D+"/lm.parquet"); k=~np.isnan(y); X,y,R=np.nan_to_num(X[k]),y[k],R[k].reset_index(drop=True); w=R.w.values; d=R.d.values
cuts=["2026-11-06","2026-11-14","2026-11-22","2026-11-30","2026-12-08","2026-12-16","2027-01-01"]
def job(a):
    if a[0]=="val": m=GBT(n=700,depth=5,leaf=150).fit(X[w=="2025"],y[w=="2025"],X[w=="2026"],y[w=="2026"]); return a,m.curve,None
    lo,hi=cuts[a[1]],cuts[a[1]+1]; tr=(w!="live")|(d<lo); te=(w=="live")&(d>=lo)&(d<hi)
    X1,y1=X[tr],y[tr]
    if a[1]>0: rec=np.flatnonzero((w[tr]=="live")); X1=np.r_[X1,X1[rec],X1[rec]]; y1=np.r_[y1,y1[rec],y1[rec]]       # this season counts 3x
    m=GBT(n=500,depth=5,leaf=150,seed=a[2]).fit(X1,y1); return a,te,m.predict(X[te])
if __name__=="__main__":
    t=time.time(); J=[("val",)]+[("wf",i,s) for i in range(6) for s in range(2)]
    with ProcessPoolExecutor(13) as ex: O=list(ex.map(job,J))
    c=O[0][1]; print("2025->2026 minutes miss by trees:",{i:round(c[i-1],3) for i in (100,300,500,700)}, "start",round(np.abs(y[w=='2026']).mean(),3))
    P=np.zeros(len(y)); 
    for a,te,p in O[1:]: P[te]+=p/2
    L=R[w=="live"].copy(); P=P[w=="live"]; L["m1"]=pd.read_parquet(D+"/lm_live.parquet").new_min.values
    def dk(nm): return np.where(L.proj_min>2,L.fp_DK*nm/L.proj_min.clip(lower=.1),L.fp_DK+(nm-L.proj_min)*.8)
    L["m2"]=(L.proj_min+P).clip(0,40); s=241.5/L.groupby(["d","team"]).m2.transform("sum"); s=s.clip(.95,1.06); L["m3"]=(L.m2*s).clip(0,40)
    for c in "123": L["n"+c]=dk(L["m"+c]).clip(min=0) if False else np.maximum(dk(L["m"+c]),0)
    L.to_parquet(D+"/lm_live2.parquet"); st=L.starter_tonight.astype(bool); C={"now":"fp_DK","learned (past seasons)":"n1","+ this season":"n2","+ team adds to 241":"n3","BlueCollar":"bench_BC_DK"}
    b=L[L.bench_BC_DK>0]; e=lambda x,c:(x[c]-x.a_fp_DK).abs(); bt=b.groupby("d").fp_DK.rank(ascending=False)<=20; bs=b.starter_tonight.astype(bool); lt=b.d>="2026-12-17"
    rows=[]
    for n,c in C.items():
        nb=e(b,c).groupby(b.d).mean(); bc=e(b,"bench_BC_DK").groupby(b.d).mean(); now=e(b,"fp_DK").groupby(b.d).mean(); dd=nb-now
        g15=b[(b.fp_DK>=8)|(b.bench_BC_DK>=8)]
        rows.append({"":n,"all":e(b,c).mean(),"bench":e(b,c)[~bs].mean(),"starters":e(b,c)[bs].mean(),"24+":e(b,c)[b.a_min>=24].mean(),"top20":e(b,c)[bt].mean(),"Dec17+":e(b,c)[lt].mean(),"bias":(b[c]-b.a_fp_DK).mean(),"corr all":b[c].corr(b.a_fp_DK),"corr bench":b[~bs][c].corr(b[~bs].a_fp_DK),"RMSE":((b[c]-b.a_fp_DK)**2).mean()**.5,"beats now":f"{(dd<0).sum()}/43","chg +/-":f"{dd.mean():+.3f} {dd.std()/43**.5:.3f}","beats BC":f"{(nb<bc).sum()}/43"})
    print("On BlueCollar's players, 43 nights"); print(pd.DataFrame(rows).round(3).to_string(index=False)); print(f"{time.time()-t:.0f}s")
    x=L.assign(ch=L.m2-L.proj_min); q=x[x.ch.abs()>=4]; print(f"moved 4+ min: {len(q)}, closer {((q.m2-q.a_min).abs()<(q.proj_min-q.a_min).abs()).mean():.0%}; up {(q.ch>0).sum()} down {(q.ch<0).sum()}")
    for n in ("Drummond","Malachi Smith","Jordan Hawkins","Alvarado","Okorie"): 
        v=x[(x.name.str.contains(n))&(x.d>="2026-12-17")]; print(n,[(a[5:],round(p),round(m),round(q)) for a,p,m,q in zip(v.d,v.proj_min,v.m2,v.a_min)])
