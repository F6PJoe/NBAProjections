"""Do news notes about a player's own minutes restriction tell us he'll play less? (2026-12-31)
  python research/test_minutes_restriction.py PARQUET   (published projections + results). Adjustments learned on the other nights."""
import re, sys, unicodedata; sys.path.insert(0, "."); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, newsfeed
g = pd.read_parquet(sys.argv[1]); n = newsfeed.load()
norm = lambda x: re.sub(r"[^a-z ]", " ", unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower())
key = lambda x: " ".join(w for w in norm(x).split() if w not in ("jr", "sr", "ii", "iii", "iv")); last = lambda x: key(x).split()[-1]
YES = re.compile(r"minutes? (?:restriction|limit|cap)\b|(?:limited|capped|restricted) to (?:about |around |roughly )?\d+|playing time (?:will|could|may|might) be (?:limited|monitored|capped)|on (?:a )?restriction|(?:be|being|is|likely) eased (?:back|in)|ramp(?:ing)?[- ]up", re.I)
NO = re.compile(r"\b(?:no|not|won't|without|isn't|lifted|removed|free of|no longer|previously|initially|was on|were on|off his)\b", re.I)
g["t"] = pd.to_datetime(g.tip, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None); g["k"] = g.name.map(key); team = {t: set(map(last, x)) for t, x in g.groupby("team").name}
n["k"] = n.player.map(key); by = dict(list(n.groupby("k"))); hit, txt = [], []
for r in g.itertuples():
    q = by.get(r.k); s = ""
    if q is not None:
        q = q[(q.posted_et < r.t - pd.Timedelta(minutes=5)) & (q.posted_et >= r.t - pd.Timedelta(hours=24))]
        for a in q.itertuples():
            for z in re.split(r"(?<=[a-z0-9)])\.\s+|\n+|\r+|»", f"{a.headline}. {a.text}"):
                w = set(norm(z).split())
                if YES.search(z) and not NO.search(z) and not (team[r.team] - {last(r.name)}) & w: s = z.strip()
    hit.append(bool(s)); txt.append(s[:110])
g["hit"], g["txt"] = hit, txt; g["e"] = (g.fp_DK - g.a_DK).abs(); m = g.hit; x = g[m]; b = x[x.bench_BC_DK > 0]
c = g[~m & (g.missed_in_row >= 3) & (g.proj_min >= 8)]
print(f"flagged {len(x)} on {x.date.nunique()} nights | projected {x.proj_min.mean():.1f} played {x.a_min.mean():.1f} ({x.rm.mean():+.1f} +/- {x.rm.std()/len(x)**.5:.1f}), under our minutes {(x.rm<0).mean():.0%} | DK {x.rd.mean():+.1f} +/- {x.rd.std()/len(x)**.5:.1f}")
print(f"on BC's list {len(b)}: miss us {b.e.mean():.2f} BC {(b.bench_BC_DK-b.a_DK).abs().mean():.2f}; BC off {(b.a_DK-b.bench_BC_DK).mean():+.1f}")
print(f"compare: back from 3+ missed games, no such note: n {len(c)} min {c.rm.mean():+.1f} +/- {c.rm.std()/max(len(c),1)**.5:.1f}")
f = pd.Series(1., index=g.index)
for d in g.date.unique():
    q = x[x.date != d]; r = q.a_min.sum() / q.proj_min.sum(); f[m & (g.date == d)] = 1 - (1 - r) * len(q) / (len(q) + 10)
e2 = (g.fp_DK * f - g.a_DK).abs(); dd = (e2 - g.e)[m]; print(f"cut learned from other nights ~{1-f[m].mean():.0%}: their miss {g.e[m].mean():.2f} -> {e2[m].mean():.2f} ({dd.mean():+.2f} +/- {dd.std()/len(dd)**.5:.2f}), better {(dd<0).sum()}/{len(dd)}; minutes miss {x.rm.abs().mean():.2f} -> {(x.proj_min*f[m]-x.a_min).abs().mean():.2f}; everyone {g.e.mean():.3f} -> {e2.mean():.3f}")
pd.set_option("display.width", 230); pd.set_option("display.max_colwidth", 110); print(x[["date", "name", "missed_in_row", "proj_min", "a_min", "fp_DK", "bench_BC_DK", "a_DK", "txt"]].round(1).to_string(index=False))
