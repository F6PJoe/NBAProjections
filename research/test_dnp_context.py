"""How much should a regular's unexplained DNP count? (2026-12-24, Joe: depends on who is out tonight)
  python research/test_dnp_context.py live|SEASON GROUP OUTDIR     live = exact rosters we had before tip"""
import os, sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
where, grp, d = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
C = lambda s, **k: dict(crowd_scale=float(s), crowd_low_min=0.0, crowd_floor=0.0, **k)
V = {"rule on (now)": None, "rule off: counts fully": {}, "counts 75%": {"reg_dnp_w": .75}, "counts 50%": {"reg_dnp_w": .5}, "counts 25%": {"reg_dnp_w": .25},
     "context 30, regulars": C(30, crowd_reg_only=True), "context 60, regulars": C(60, crowd_reg_only=True), "context 100, regulars": C(100, crowd_reg_only=True),
     "context 60, everyone": C(60), "context 100, everyone": C(100), "50% + context 60": C(60, crowd_reg_only=True, reg_dnp_w=.5), "75% + context 60": C(60, crowd_reg_only=True, reg_dnp_w=.75)}
N = 6; names = [k for i, k in enumerate(k for k in V if V[k] is not None) if i % (N - 1) == grp - 1] if grp else ["rule on (now)"]
os.environ["REG_DNP_KEEP"] = "0" if grp == 0 else "1"
import pandas as pd, backtest
yr = 2027 if where == "live" else int(where)
pg, tg = backtest.load_all([yr]); kw = {}
if where == "live":
    pg["d"] = pg.game_date.astype(str).str[:10]; G = []; lk = {}
    from config import OUTPUT
    for f in sorted(glob.glob(str(OUTPUT / "2026-1*" / "graded.csv"))):
        x = pd.read_csv(f); day = Path(f).parent.name; x["d"] = day; G.append(x)
        for t, tt, gt in x[["team", "team_total", "game_total"]].dropna().drop_duplicates("team").values: lk[(pd.Timestamp(day), t)] = {"total": gt, "spread": gt - 2 * tt}
    G = pd.concat(G); keys = set(zip(G.d, G.player_id)); days = sorted(G.d.unique()); m = pg.d.isin(days)
    pg.loc[m, "tonight"] = [("played" if s == "played" else "dnp_cd") if k in keys else "out" for k, s in zip(zip(pg.d[m], pg.player_id[m]), pg.status[m])]
    kw = dict(vegas_lookup=lk, only_dates=days)
for n in names:
    r = backtest.run([yr], params=V[n] or {}, use_starters=True, pg=pg, tg=tg, quiet=True, **kw)
    r["d"] = r.game_date.astype(str).str[:10]
    if where == "live":
        import props
        r = r.merge(G[["d", "player_id", "bench_BC_DK", "a_DK", "prop_pts", "prop_reb", "prop_ast", "prop_fg3m"]], on=["d", "player_id"])
        ok = r.prop_pts.notna(); r.loc[ok, "fp_DK"] = props.blend_dk(r[ok], 0.5, site="DK"); r["a_fp_DK"] = r["a_DK"]
    else: r["bench_BC_DK"] = float("nan")
    r[["d", "game_id", "player_id", "name", "team", "starter_tonight", "proj_min", "fp_DK", "a_fp_DK", "a_min", "bench_BC_DK"]].assign(v=n).to_parquet(d / f"{where}_{n.replace('%','pct').replace(':','').replace(' ','_')}.parquet")
