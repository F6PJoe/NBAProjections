"""Regular-DNP rule: trust the official injury report where it exists (REG_DNP_USE_REPORT).
  python research/test_reg_dnp_report.py run 0|1 OUTDIR
  python research/test_reg_dnp_report.py compare OUTDIR"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
SEASONS = [2025, 2026, 2027]
if sys.argv[1] == "run":
    lv = sys.argv[2]
    os.environ["REG_DNP_USE_REPORT"] = "1" if lv in ("1", "drop") else "0"
    os.environ["REG_DNP_SEASON"] = "1" if lv == "season" else "0"
    os.environ["REG_DNP_REPORT_IF_DROPPED"] = "1" if lv == "drop" else "0"
    import backtest
    r = backtest.run(SEASONS, use_starters=True, quiet=True)
    r[["season", "game_id", "player_id", "fp_DK", "a_fp_DK", "a_min", "a_status"]].to_parquet(Path(sys.argv[3]) / f"rep{sys.argv[2]}.parquet")
else:
    d = Path(sys.argv[2])
    R = {l: pd.read_parquet(d / f"rep{l}.parquet").drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"]) for l in ("0", "1", "season", "drop") if (d / f"rep{l}.parquet").exists()}
    truth = R["1"][R["1"]["a_status"].isin(["played", "dnp_cd"])]
    idx = truth.index
    for x in R.values():
        idx = idx.intersection(x.index)
    rows = []
    for l, lab in (("0", "current (regular-DNP guess everywhere)"), ("1", "trust official report where it exists"),
                   ("season", "guess uses this season's games only"), ("drop", "trust report only if recent minutes already dropped")):
        if l not in R:
            continue
        x = R[l].loc[idx]; e = (x["fp_DK"] - truth.loc[idx, "a_fp_DK"]).abs(); s = truth.loc[idx, "season"]; a = truth.loc[idx, "a_min"]
        o = {"label": lab}
        for yr in SEASONS:
            o[str(yr)] = e[s == yr].mean(); o[f"{yr}_24+"] = e[(s == yr) & (a >= 24)].mean()
        rows.append(o)
    df = pd.DataFrame(rows).set_index("label")
    for c in list(df.columns):
        df["d" + c] = df[c] - df[c].iloc[0]
    extra = truth.index.difference(R["0"].index)
    x1 = R["1"].loc[extra]
    print(f"{len(idx)} common player-games; {len(extra)} healthy-scratch games only the new version projects "
          f"(its miss on them {(x1.fp_DK - x1.a_fp_DK).abs().mean():.2f}, avg projection {x1.fp_DK.mean():.1f})")
    print(df[[c for c in df if c.startswith("d")]].round(3).to_string())
    df.round(4).to_csv(Path(__file__).with_name("test_reg_dnp_report.csv"))
