import sys, os; sys.path[:0] = [".", "research"]; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, time; from _gbt import GBT
from concurrent.futures import ProcessPoolExecutor
D=sys.argv[1]; z=np.load(D+"/lm.npz"); X,y=z["X"],z["y"]; R=pd.read_parquet(D+"/lm.parquet"); k=~np.isnan(y); X,y,R=np.nan_to_num(X[k]),y[k],R[k]; w=R.w.values
def val(c):  # choose settings on 2025 -> 2026 only
    m=GBT(n=300,depth=c[0],leaf=c[1]).fit(X[w=="2025"],y[w=="2025"],X[w=="2026"],y[w=="2026"]); return c,int(np.argmin(m.curve))+1,min(m.curve)
def fin(a): return GBT(n=a[1],depth=a[0][0],leaf=a[0][1],seed=a[2]).fit(X[w!="live"],y[w!="live"])
if __name__=="__main__":
    t=time.time()
    with ProcessPoolExecutor(6) as ex:
        c=sorted(ex.map(val,[(3,150),(4,150),(5,150),(4,400),(5,400),(6,400)]),key=lambda r:r[2]); print("no change on 2026:",round(np.abs(y[w=="2026"]).mean(),3),"| tuned:",[(a,b,round(v,3)) for a,b,v in c])
        M=list(ex.map(fin,[(c[0][0],c[0][1],s) for s in range(6)])); P=np.mean([m.predict(X[w=="live"]) for m in M],0)
    import learned; learned.save_model(M,f"trained on 2024-25 + 2025-26, depth/leaf {c[0][0]}, {c[0][1]} trees x 6"); print("saved model; max difference when reloaded:",np.abs(learned.predict(X[w=="live"])-P).max())
    L=R[R.w=="live"].copy(); L["adj"]=P; L["new_min"]=(L.proj_min+P).clip(0,40); L["new"]=L.fp_DK*np.where(L.proj_min>2,L.new_min/L.proj_min.clip(lower=.1),1); lo=L.proj_min<=2; L.loc[lo,"new"]=L.fp_DK[lo]+(L.new_min-L.proj_min)[lo]*.8
    L.to_parquet(D+"/lm_live.parquet"); st=L.starter_tonight.astype(bool); e=lambda c,x:(x[c]-x.a_fp_DK).abs()
    print(f"{time.time()-t:.0f}s\n{'':22s} minutes miss now->learned | DK miss now->learned | on BC's players: now, learned, BC | nights better")
    for lab,m in (("all",L.d>""),("bench",~st),("starters",st),("24+ min",L.a_min>=24),("our top 20",L.groupby("d").fp_DK.rank(ascending=False)<=20),("since Dec 17",L.d>="2026-12-17"),("bench since Dec 17",(L.d>="2026-12-17")&~st)):
        x=L[m]; b=x[x.bench_BC_DK>0]; n=(e("new",x)-e("fp_DK",x)).groupby(x.d).mean(); print(f"{lab:22s} {(x.proj_min-x.a_min).abs().mean():.2f} -> {(x.new_min-x.a_min).abs().mean():.2f} | {e('fp_DK',x).mean():.3f} -> {e('new',x).mean():.3f} | {e('fp_DK',b).mean():.3f}, {e('new',b).mean():.3f}, {e('bench_BC_DK',b).mean():.3f} | {(n<0).sum()}/{len(n)}")
    b=L[L.bench_BC_DK>0]; n=e("new",b).groupby(b.d).mean()<e("bench_BC_DK",b).groupby(b.d).mean(); print("nights ahead of BC: now",(e("fp_DK",b).groupby(b.d).mean()<e("bench_BC_DK",b).groupby(b.d).mean()).sum(),"learned",n.sum(),"of",len(n))
    print("bias now/learned/BC",round((b.fp_DK-b.a_fp_DK).mean(),2),round((b.new-b.a_fp_DK).mean(),2),round((b.bench_BC_DK-b.a_fp_DK).mean(),2),"| team minutes learned",round(L.groupby(["d","team"]).new_min.sum().mean(),1),"now",round(L.groupby(["d","team"]).proj_min.sum().mean(),1))
