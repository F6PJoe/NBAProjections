"""Prototype: learn a correction to our projected minutes from past seasons (2026-12-25).
Trains on 2024-25 + 2025-26, tested on this season's live rosters (never seen).
  python research/learned_minutes.py DIR    DIR = output of test_dnp_context.py (2025, 2026, live)"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, backtest
D = Path(sys.argv[1]); V = "context_100,_everyone"; t0 = time.time()
R = pd.concat([pd.read_parquet(D / f"{w}_{V}.parquet").assign(w=w) for w in ("2025", "2026", "live")], ignore_index=True)
pg, tg = backtest.load_all([2025, 2026, 2027]); pg = pg.sort_values(["game_date", "game_id"]); pg["dn"] = pg.game_date.values.astype("datetime64[D]").astype(int)
H = {}
for p, d in pg.groupby("player_id", sort=False):
    H[p] = (d.dn.values, d.status.values, d["min"].values.astype(float), d.starter.values.astype(bool), d.team.values, d.season.values, d.left_hurt.values.astype(bool), float(d.pos.iloc[-1]))
TG = {t: (d.dn.values, d.game_id.values) for t, d in pg.drop_duplicates(["team", "game_id"]).groupby("team")}
who = pg[pg.status == "played"].groupby(["game_id", "team"]).player_id.apply(list).to_dict(); mg = pg.drop_duplicates(["game_id", "team"]).set_index(["game_id", "team"]).margin.to_dict()
def past(p, day):
    h = H.get(p)
    if h is None: return None
    n = np.searchsorted(h[0], day); return [x[:n] for x in h[:7]] + [h[7]]
def base(h):                                   # usual minutes: last 10 games he was available
    if h is None: return 0.
    a = (h[1] != "out") & ~h[6]; m = h[2][a][-10:]; return float(m.mean()) if len(m) else 0.
F = []
R["dn"] = pd.to_datetime(R.d).values.astype("datetime64[D]").astype(int); R["i"] = range(len(R))
for (gid, tm), g in R.groupby(["game_id", "team"], sort=False):
    day = g.dn.iloc[0]; n = np.searchsorted(TG[tm][0], day); prev, pday = TG[tm][1][max(0, n - 10):n], TG[tm][0][max(0, n - 10):n]
    act = set(g.player_id); hs = {p: past(p, day) for p in act}; bs = {p: base(h) for p, h in hs.items()}
    rec = set().union(*[who.get((x, tm), []) for x in prev]) if len(prev) else set()
    outs = {p: past(p, day) for p in rec - act}; ob = {p: base(h) for p, h in outs.items()}
    last = set(who.get((prev[-1], tm), [])) if len(prev) else set()
    newout = sum(ob[p] for p in outs if p in last); back = {p: bs[p] for p in act if p not in last and bs[p] >= 15}
    tot, nact = g.proj_min.sum(), len(g); lm = abs(mg.get((prev[-1], tm), 0)) if len(prev) else 0; rest = day - pday[-1] if len(prev) else 9
    pr = g.proj_min.rank(ascending=False, method="first")
    for i, p, pm, st, rk in zip(g.i, g.player_id, g.proj_min, g.starter_tonight, pr):
        h = hs[p]; pos = h[7] if h else 3.; f = [i, pm, float(bool(st)), rk, nact, tot, pos, rest, lm, sum(ob.values()), newout, sum(v for q, v in back.items() if q != p)]
        near = lambda q: abs((H[q][7] if q in H else 3.) - pos) <= 1
        f += [sum(v for q, v in ob.items() if near(q)), sum(v for q, v in back.items() if q != p and near(q)),
              sum(1 for q, m in zip(g.player_id, g.proj_min) if q != p and m > pm and near(q)), max([m for q, m in zip(g.player_id, g.proj_min) if q != p and m <= pm and near(q)], default=0)]
        L = [-1.] * 5
        if h is not None and len(h[0]):
            s = h[5] == h[5][-1]; m = np.where(h[1] == "out", -1., h[2]); z = m[-5:][::-1]; L[:len(z)] = list(z); a = h[1] != "out"; av = h[2][a]; sv = h[2][a & s]; pl = h[2][h[1] == "played"][-10:]
            tgap = int((pday > h[0][h[1] == "played"][-1]).sum()) if (h[1] == "played").any() else 10
            f += [av[-3:].mean() if len(av) else 0, av[-5:].mean() if len(av) else 0, av[-10:].mean() if len(av) else 0, sv.mean() if len(sv) else 0, len(sv), pl.mean() if len(pl) else 0, pl.std() if len(pl) else 0,
                  pl.max() if len(pl) else 0, (av[-5:] == 0).mean() if len(av) else 1, h[3][a][-5:].mean() if a.any() else 0, tgap, day - h[0][-1], float(h[4][-1] != tm), float(h[6][-1]), av[-1] - av[-6:-1].mean() if len(av) > 5 else 0]
        else: f += [0] * 10 + [10, 30, 1, 0, 0]
        F.append(f + L)
N = ["i","proj","start","rank","n_act","tot","pos","rest","last_margin","out_min","new_out","back_min","out_pos","back_pos","ahead_pos","next_pos","avg3","avg5","avg10","season","n_season","played10","sd10","max10","dnp5","start5","gap","days","newteam","left_hurt","trend","m1","m2","m3","m4","m5"]
X = pd.DataFrame(F, columns=N).sort_values("i").drop(columns="i").to_numpy(float); N = N[1:]; R = R.sort_values("i"); y = (R.a_min - R.proj_min).to_numpy(float)
print(f"features {time.time()-t0:.0f}s", X.shape); np.savez(D / "lm.npz", X=X, y=y); R.to_parquet(D / "lm.parquet")
