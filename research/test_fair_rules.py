"""Re-test of the November rotation / DNP rules with tonight's roster identical in every arm.
  python research/test_fair_rules.py run HIST_ARM SEASON OUTDIR   |   compare OUTDIR"""
import os, sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
HIST = {"cur": {}, "noreg": {"REG_DNP_MIN": "0"}, "oldavg": {"REG_PLAYED_ONLY": "0"}, "report": {"REG_DNP_USE_REPORT": "1"},
        "season": {"REG_DNP_SEASON": "1"}, "drop": {"REG_DNP_USE_REPORT": "1", "REG_DNP_REPORT_IF_DROPPED": "1"}}
MODEL = {"base": {}, "no exemption": {"rot_recent_min": 0.0}, "exemption counts every game": {"rot_exempt_clean": False},
         "no next-up": {"depth_next_up": False}, "no exemption/next-up": {"rot_recent_min": 0.0, "depth_next_up": False}}
if sys.argv[1] == "run":
    arm, yr, d = sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]); os.environ.update(HIST[arm])
    import backtest
    pg, tg = backtest.load_all([yr])
    for lab, P in MODEL.items():
        if lab != "base" and arm not in ("cur", "report"): continue
        if yr != 2027 and "next-up" in lab: continue
        r = backtest.run([yr], params=P, use_starters=True, pg=pg, tg=tg, quiet=True)
        r[["season", "game_date", "game_id", "player_id", "name", "starter_tonight", "proj_min", "fp_DK", "a_fp_DK", "a_min"]].to_parquet(d / f"fair_{yr}_{arm}_{lab.replace('/', '+')}.parquet")
else:
    sys.stdout.reconfigure(encoding="utf-8"); d = Path(sys.argv[2]); rows = {}
    for yr in (2025, 2026, 2027):
        F = {Path(f).stem.split("_", 2)[2]: pd.read_parquet(f).set_index(["game_id", "player_id"]).sort_index() for f in glob.glob(str(d / f"fair_{yr}_*.parquet"))}
        if "cur_base" not in F: continue
        b = F["cur_base"]; late = pd.to_datetime(b.game_date) > "2026-11-22"
        for k, x in F.items():
            assert x.index.equals(b.index), k
            e = (x.fp_DK - x.a_fp_DK).abs() - (b.fp_DK - b.a_fp_DK).abs(); st = b.starter_tonight.astype(bool); r = rows.setdefault(k, {})
            r[f"{yr}"] = e.mean(); r[f"{yr} 24+"] = e[b.a_min >= 24].mean(); r[f"{yr} sat"] = e[b.a_min == 0].mean()
            if yr == 2027:
                r["27 since 11-23"] = e[late].mean(); r["24+ since"] = e[late & (b.a_min >= 24)].mean()
                n = e[late].groupby(b.game_date[late]).mean(); r["better nights"] = f"{(n < 0).sum()}/{len(n)}"; r["se"] = n.std() / len(n) ** .5
        print(yr, f"{len(b)} player-games, current miss {(b.fp_DK - b.a_fp_DK).abs().mean():.3f}")
    t = pd.DataFrame(rows).T.sort_values("2027"); pd.set_option("display.width", 250); print(t.to_string(float_format=lambda v: f"{v:+.3f}")); t.to_csv(Path(__file__).with_name("test_fair_rules.csv"))
