"""Should players we have near zero minutes get more? (Joe 2026-12-29)  python research/test_deep_bench_floor.py DIR
As-published projections this season; DIR/lm.parquet (backtest) for the two past seasons."""
import glob, sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
L = pd.read_parquet(sys.argv[1] + "/lm.parquet"); L = L[(L.w != "live") & L.proj_min.notna()].rename(columns={"a_fp_DK": "a_DK"})
G = pd.concat([pd.read_csv(f).assign(d=f.replace("\\", "/").split("/")[-2]) for f in sorted(glob.glob("store/output/2026-1*/graded.csv"))], ignore_index=True)
G["w"] = "published"; G = G[G.proj_min.notna()]; C = ["w", "d", "team", "player_id", "name", "proj_min", "fp_DK", "a_DK", "a_min"]
A = pd.concat([L[C], G[C + ["bench_BC_DK"]]], ignore_index=True); k = [A.w, A.d, A.team]
A["n"] = A.groupby(["w", "d", "team"]).player_id.transform("size"); A["rate"] = np.where(A.proj_min >= 2, A.fp_DK / A.proj_min.clip(lower=.1), .8); W = ["2025", "2026", "published"]
Z = A[A.proj_min < 4]
print("Players we had under 4 min, by how many teammates dressed"); Z = Z.assign(nb=pd.cut(Z.n, [0, 9, 10, 11, 12, 13, 20], labels=["<=9", "10", "11", "12", "13", "14+"]))
print(Z.groupby(["w", "nb"], observed=True).agg(players=("a_min", "size"), our_min=("proj_min", "mean"), played_avg=("a_min", "mean"), median=("a_min", "median"), got_in=("a_min", lambda s: (s > 0).mean()), ten_plus=("a_min", lambda s: (s >= 10).mean())).round(2).to_string())
base = (A.fp_DK - A.a_DK).abs()
def tst(F, N, take):
    up = (A.proj_min < F) & (A.proj_min < 4) & (A.n <= N); add = np.where(up, F - A.proj_min, 0.); new = A.fp_DK + add * A.rate
    if take:
        tot = pd.Series(add).groupby(k).transform("sum"); oth = A.proj_min.where(~up, 0); s = oth.groupby(k).transform("sum"); new = new - np.where(~up, tot * oth / s * A.rate, 0)
    dl = (new - A.a_DK).abs() - base; r = {"floor": F, "only if dressed <=": N, "from others": take}
    for w in W:
        q = A.w == w; nn = dl[q].groupby(A.d[q]).mean(); nn = nn[nn != 0]; r[w] = round(dl[q].mean(), 4); r[w + " raised"] = round(dl[q & up].mean(), 2); r[w + " nights"] = f"{(nn < 0).sum()}/{len(nn)}"
    return r
print("\nchange in average DK miss, everyone (minus = better); 'raised' = just the raised players")
print(pd.DataFrame([tst(F, N, t) for N in (99, 12, 11, 10, 9) for F in (1, 2, 3, 5, 8) for t in (True,)] + [tst(3, 99, False), tst(5, 10, False)]).to_string(index=False))
b = G[G.team.notna()].copy(); cov = set(zip(b.d[b.bench_BC_DK > 0], b.team[b.bench_BC_DK > 0])); b = b[[x in cov for x in zip(b.d, b.team)]]; b["bc"] = b.bench_BC_DK.fillna(0)
b["eo"], b["eb"] = (b.fp_DK - b.a_DK).abs(), (b.bc - b.a_DK).abs(); b["grp"] = pd.cut(b.proj_min, [-1, 4, 12, 24, 60], labels=["0-4", "4-12", "12-24", "24+"]); b["bc0"] = b.bc == 0
t = b.groupby(["grp", "bc0"], observed=True).agg(n=("eo", "size"), ours_proj=("fp_DK", "mean"), bc_proj=("bc", "mean"), actual=("a_DK", "mean"), got_in=("a_min", lambda s: (s > 0).mean()), ours=("eo", "mean"), bc=("eb", "mean")); t["share of gap"] = (b.eo - b.eb).groupby([b.grp, b.bc0], observed=True).sum() / len(b)
print("\nWhere the gap to BlueCollar is, counting its zeros as 0 (total gap", round((b.eo - b.eb).mean(), 3), ")"); print(t.round(3).to_string())
x = b[(b.proj_min >= 4) & b.bc0]; print("\nBC exactly 0 and we had 4+ min:", len(x), "| didn't play", round((x.a_min == 0).mean(), 2), "| starters", x.starter_tonight.astype(str).eq("True").sum(), "| by minutes", x.a_min.describe().round(1).to_dict()); print(x.sort_values("proj_min", ascending=False).head(12)[["d", "name", "team", "proj_min", "a_min", "_run", "tip"]].to_string(index=False))
