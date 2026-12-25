"""Prototype: learn a correction to our projected minutes from past seasons (2026-12-25).
Trains on 2024-25 + 2025-26, tested on this season's live rosters (never seen).
  python research/learned_minutes.py DIR    DIR = output of test_dnp_context.py (2025, 2026, live)"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, backtest, learned
D = Path(sys.argv[1]); V = "context_100,_everyone"; t0 = time.time()
R = pd.concat([pd.read_parquet(D / f"{w}_{V}.parquet").assign(w=w) for w in ("2025", "2026", "live")], ignore_index=True)
pg, tg = backtest.load_all([2025, 2026, 2027])
R["day"] = pd.to_datetime(R.d).values.astype("datetime64[D]").astype(int); y = (R.a_min - R.proj_min).to_numpy(float)
X = learned.features(R, pg)
print(f"features {time.time()-t0:.0f}s", X.shape); np.savez(D / "lm.npz", X=X, y=y); R.to_parquet(D / "lm.parquet")
