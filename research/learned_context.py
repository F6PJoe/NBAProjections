"""Extra inputs for learned minutes (2026-12-29): his minutes in past games that looked like tonight (same teammates
available), minutes in close games, expected margin. Compared with the current inputs, same training.
  python research/learned_context.py DIR LIVE.parquet     DIR = learned_minutes.py output (lm.npz, lm.parquet)"""
import os, sys, time; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = [".", "research"]; sys.stdout.reconfigure(encoding="utf-8")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import backtest, learned
from _gbt import GBT
XN = ["sim_min", "sim_w", "sim_dnp", "simpos_min", "simpos_w", "last_like", "close_min", "blow_min", "extra_recent", "eff", "eff_vs_mates", "mates_near", "best_near", "exp_margin"]

def extra(R, pg, n_games=20):
    """R: day, team, player_id, proj_min, opp. Only games before that day are used."""
    pg = pg.sort_values(["game_date", "game_id"]); pg = pg.assign(dn=pg.game_date.values.astype("datetime64[D]").astype(int), fp=backtest.actual_fp(pg)[0], av=pg.status != "out")
    TG = {t: (d.dn.values, d.game_id.values, d.margin.values.astype(float)) for t, d in pg.drop_duplicates(["team", "game_id"]).groupby("team")}
    GM = {k: (d.player_id.values, d.av.values, d["min"].values.astype(float)) for k, d in pg.groupby(["game_id", "team"])}
    H = {p: (d.dn.values, d["min"].values.astype(float), d.av.values, d.fp.values.astype(float), np.abs(d.margin.values.astype(float)), float(d.pos.iloc[-1])) for p, d in pg.groupby("player_id")}
    out = np.zeros((len(R), len(XN))); R = R.assign(_i=range(len(R)))
    for (day, tm), g in R.groupby(["day", "team"], sort=False):
        T = TG.get(tm); n = np.searchsorted(T[0], day) if T else 0; ids = T[1][max(0, n - n_games):n] if T else []
        act = list(g.player_id); mg = lambda t: np.nan_to_num(TG[t][2][max(0, np.searchsorted(TG[t][0], day) - 15):np.searchsorted(TG[t][0], day)]).mean() if t in TG and np.searchsorted(TG[t][0], day) else 0.
        em = mg(tm) - mg(g.opp.iloc[0]); allp = list(dict.fromkeys(act + [p for x in ids for p in GM[(x, tm)][0]])); ix = {p: i for i, p in enumerate(allp)}
        u, pos, eff = np.zeros(len(allp)), np.full(len(allp), 3.), np.zeros(len(allp))
        for p, i in ix.items():
            h = H.get(p)
            if h is None: continue
            pos[i] = h[5]; k = np.searchsorted(h[0], day); a = h[2][:k]; m = h[1][:k][a][-10:]; f = h[3][:k][a][-25:]; mm = h[1][:k][a][-25:]
            u[i] = m.mean() if len(m) else 0; eff[i] = (f.sum() + 40 * .85) / (mm.sum() + 40)
        A = np.zeros((len(ids), len(allp)), bool); M = np.zeros((len(ids), len(allp)))
        for r, x in enumerate(ids):
            q = GM[(x, tm)]; j = [ix[p] for p in q[0]]; A[r, j] = q[1]; M[r, j] = q[2]
        now = np.zeros(len(allp), bool); now[:len(act)] = True; dif = (A != now) * u; dec = .95 ** np.arange(len(ids))[::-1]
        for i, p, pm in zip(g._i, g.player_id, g.proj_min):
            j = ix[p]; near = np.abs(pos - pos[j]) <= 1; oth = np.arange(len(allp)) != j; v = A[:, j]; m = M[v, j]; row = [pm, 0, 0, pm, 0, pm]
            if len(m):
                d = dif[v][:, oth].sum(1); dp = dif[v][:, oth & near].sum(1); w = np.exp(-d / 40) * dec[v]; wp = np.exp(-dp / 20) * dec[v]; b = np.argmax(np.exp(-dp / 15) * dec[v])
                row = [(w @ m + .3 * pm) / (w.sum() + .3), w.sum(), (w @ (m == 0)) / w.sum(), (wp @ m + .3 * pm) / (wp.sum() + .3), wp.sum(), m[b]]
            h = H.get(p); k = np.searchsorted(h[0], day) if h else 0
            if k:
                a = h[2][:k]; m, z = h[1][:k][a][-15:], np.nan_to_num(h[4][:k][a][-15:]); c, bl = m[z < 15], m[z >= 15]; row += [c.mean() if len(c) else pm, bl.mean() if len(bl) else pm, m[-3:].mean() - np.median(m) if len(m) else 0]
            else: row += [pm, pm, 0]
            q = near & oth & now; mt = eff[q] @ u[q] / u[q].sum() if u[q].sum() else .85
            out[i] = row + [eff[j], eff[j] - mt, (u[q] >= max(u[j], 1)).sum(), u[q].max() if q.any() else 0, em]
    return out
def feat(a): R, yr = a; pg, _ = backtest.load_all([yr]); return learned.features(R, pg), extra(R, pg)
def fit(a): X, y, Xt, seed = a; return GBT(n=300, depth=5, leaf=150, seed=seed).fit(X, y).predict(Xt)
if __name__ == "__main__":
    t = time.time(); D, f = sys.argv[1:3]; A = pd.read_parquet(D + "/lm.parquet"); A = A[A.w != "live"]; L = pd.read_parquet(f).assign(w="live")
    c = ["w", "d", "game_id", "team", "player_id", "name", "starter_tonight", "proj_min", "fp_DK", "a_fp_DK", "a_min"]; R = pd.concat([A[c], L[c + ["bc", "opp"]]], ignore_index=True); R = R[R.proj_min.notna()].reset_index(drop=True)
    R["day"] = pd.to_datetime(R.d).values.astype("datetime64[D]").astype(int); o = R[["game_id", "team"]].astype(str).drop_duplicates(); o = o.merge(o, on="game_id"); o = o[o.team_x != o.team_y].drop_duplicates(["game_id", "team_x"]).set_index(["game_id", "team_x"]).team_y
    miss = R.opp.isna(); R.loc[miss, "opp"] = o.reindex(pd.MultiIndex.from_arrays([R.game_id[miss].astype(str), R.team[miss]])).values
    parts = [(R[R.w == w].reset_index(drop=True), y) for w, y in (("2025", 2025), ("2026", 2026), ("live", 2027))]
    feat(( parts[2][0].head(12), 2027))     # fill the download cache once before running in parallel
    with ProcessPoolExecutor(8) as ex:
        F = list(ex.map(feat, parts)); R = pd.concat([p for p, _ in parts], ignore_index=True); X0 = np.nan_to_num(np.vstack([a for a, _ in F])); E = np.nan_to_num(np.vstack([b for _, b in F])); print(f"inputs {time.time()-t:.0f}s")
        w = R.w.values; y = (R.a_min - R.proj_min).values; V = {"current": X0, "with context": np.c_[X0, E]}; jobs = {(v, te, s): ex.submit(fit, (X[np.isin(w, tr)], y[np.isin(w, tr)], X[w == te], s)) for v, X in V.items() for tr, te in ((["2025"], "2026"), (["2025", "2026"], "live")) for s in (0, 1)}
        P = {k: j.result() for k, j in jobs.items()}
    print(f"fits {time.time()-t:.0f}s"); rate = np.where(R.proj_min >= 2, R.fp_DK / R.proj_min.clip(lower=.1), .8)
    for v in V:
        for te in ("2026", "live"): q = w == te; R.loc[q, v] = np.maximum(R.fp_DK[q] + ((R.proj_min[q] + (P[v, te, 0] + P[v, te, 1]) / 2).clip(0, 40) - R.proj_min[q]) * rate[q], 0); R.loc[q, v + "_m"] = (R.proj_min[q] + (P[v, te, 0] + P[v, te, 1]) / 2).clip(0, 40)
    R.to_parquet(D + "/ctx.parquet"); st = R.starter_tonight.astype(bool)
    for te in ("2026", "live"):
        q = R[w == te]; q = q[q.bc > 0] if te == "live" else q; s = q.starter_tonight.astype(bool); av = q.proj_min if te == "2026" else (q.proj_min + np.where(q.proj_min > 2, q.bc / (q.fp_DK / q.proj_min.clip(lower=.1)).clip(.4, 1.8), q.bc / .85)) / 2
        G = {"all": q.bc.notna() | True, "bench": ~s, "starters": s, "4-12 min": av.between(4, 12), "24+": q.a_min >= 24, "top 20": q.groupby("d").fp_DK.rank(ascending=False) <= 20}
        if te == "live": G["since 12-17"] = q.d >= "2026-12-17"
        C = {"ours now": "fp_DK", "learned current": "current", "learned + context": "with context"} | ({"BC": "bc"} if te == "live" else {})
        print("\n", te, len(q)); print(pd.DataFrame({n: {k: (q[c] - q.a_fp_DK).abs()[m].mean() for k, m in G.items()} | {"corr bench": q[c][~s].corr(q.a_fp_DK[~s]), "corr 4-12": q[c][G["4-12 min"]].corr(q.a_fp_DK[G["4-12 min"]]), "RMSE bench": ((q[c] - q.a_fp_DK)[~s] ** 2).mean() ** .5, "bias": (q[c] - q.a_fp_DK).mean()} for n, c in C.items()}).T.round(3).to_string())
        e = lambda c: (q[c] - q.a_fp_DK).abs().groupby(q.d).mean(); a = e("with context") - e("current"); print("context vs current learned:", round(a.mean(), 4), "+/-", round(a.std() / len(a) ** .5, 4), f"better {(a<0).sum()}/{len(a)}", "| vs ours now", f"{(e('with context')<e('fp_DK')).sum()}/{len(a)}", "" if te == "2026" else f"| nights beating BC: now {(e('fp_DK')<e('bc')).sum()} learned {(e('current')<e('bc')).sum()} context {(e('with context')<e('bc')).sum()}")
    print(f"{time.time()-t:.0f}s")
