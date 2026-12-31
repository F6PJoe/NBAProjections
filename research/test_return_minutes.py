"""Are we too high on players coming back from injury? (2026-12-31)  python research/test_return_minutes.py DIR CTXLIVE"""
import sys; sys.path[:0] = ["."]; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, learned
D, f = sys.argv[1:3]; R = pd.read_parquet(D + "/lm.parquet").reset_index(drop=True); F = pd.DataFrame(np.load(D + "/lm.npz")["X"], columns=learned.NAMES).add_prefix("f_"); R = pd.concat([R, F], axis=1); R = R[R.w != "live"]
c = ["d", "name", "player_id", "starter_tonight", "proj_min", "fp_DK", "a_fp_DK", "a_min"] + list(F.columns); L = pd.read_parquet(f).assign(w="live"); R = pd.concat([R[c + ["w"]], L[c + ["w", "bc"]]], ignore_index=True); R = R[R.proj_min.notna()]
R["lm"] = (R.proj_min + learned.predict(np.nan_to_num(R[list(F.columns)].to_numpy(float)))).clip(0, 40)     # note: trained on 2025+2026, so only 'live' is a fair test of it
R["n"] = np.select([(R.f_m1 == -1) & (R.f_gap >= 1), (R.f_m1 >= 0) & (R.f_m2 == -1), (R.f_m1 >= 0) & (R.f_m2 >= 0) & (R.f_m3 == -1)], [1, 2, 3], 0)
R["miss"] = np.where(R.n == 1, pd.cut(R.f_gap, [0, 1, 2, 4, 9, 11], labels=["1", "2", "3-4", "5-9", "10+"]).astype(str), "any"); R = R[(R.proj_min >= 12) & (R.f_season > 0) | (R.n > 0) & (R.proj_min >= 12)]
R["dm"] = R.a_min - R.proj_min; R["lmd"] = R.a_min - R.lm; R["dd"] = R.a_fp_DK - R.fp_DK
t = R.groupby(["n", "miss", "w"]).agg(players=("dm", "size"), proj=("proj_min", "mean"), played=("a_min", "mean"), off=("dm", "mean"), se=("dm", "sem"), median_off=("dm", "median"), DK_off=("dd", "mean"), learned_off=("lmd", "mean")).round(2); print("n = game back (0 = not returning); we project 12+ min\n", t.to_string())
print("\nmultiply projection by k: change in average DK miss for those players")
for lab, m in (("1st game, missed 1-2", (R.n == 1) & R.miss.isin(["1", "2"])), ("1st game, missed 3-4", (R.n == 1) & (R.miss == "3-4")), ("1st game, missed 5-9", (R.n == 1) & (R.miss == "5-9")), ("1st game, missed 10+", (R.n == 1) & (R.miss == "10+")), ("2nd game back", R.n == 2), ("3rd game back", R.n == 3)):
    print(f"{lab:22s}", {k: [round(((q.fp_DK * k - q.a_fp_DK).abs() - (q.fp_DK - q.a_fp_DK).abs()).mean(), 2) for q in (R[m & (R.w == w)] for w in ("2025", "2026", "live"))] for k in (.95, .9, .85, .8)})
