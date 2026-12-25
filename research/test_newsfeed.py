"""Does the news feed know something our published projections don't? (nights since 2026-11-30)
Items posted 5 min - 24 h before each player's tip, tagged by wording; residual = actual - ours.
Adjustments are fitted on the OTHER nights only (leave one night out).
  python research/test_newsfeed.py"""
import glob, re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
import newsfeed
from config import OUTPUT

# first match wins; headline + full text
TAGS = [
 ("limit",   r"minutes? (?:restriction|limit)|limited minutes|on a (?:pitch|minutes?) count|eased? (?:back )?in|ramp(?:ed|ing)? up|workload (?:limit|managed|monitored)"),
 ("gleague_up", r"recall(?:ed|s)|back with (?:the )?parent club|returns? to (?:the )?parent club|rejoin\w* .{0,30}parent"),
 ("out_rot", r"out of the rotation|fall\w* out of|fell out of|outside (?:of )?the rotation|healthy scratch|coach'?s decision|did not (?:play|see the (?:floor|court))|DNP|not in the rotation"),
 ("to_bench", r"(?:heading|headed|moving|sliding|slides?|shift\w*|retreat\w*|returning|returns?|going|reverts?|back) (?:back )?to (?:the )?(?:bench|second unit|reserve)|won'?t start|not starting|coming off the bench|(?:will|to) come off (?:the )?bench"),
 ("starting", r"(?:will|to|set to|expected to|gets?|getting|draws?|drawing|enters?|entering|joins?|joining|makes?|in for|remains? in) .{0,25}(?:start\b|starting|spot start|first unit)|starting (?:lineup|wednesday|monday|tuesday|thursday|friday|saturday|sunday|tonight|sans|for)"),
 ("bigger",  r"(?:increased|expanded|larger|bigger|extended|additional|more) (?:role|minutes|playing time|run|workload|opportunit|responsib)|uptick|in line for|step(?:ping)? up|pick up the slack"),
 ("avail",   r"available|cleared|good to go|will play|suit\w* up|off (?:the )?injury report|upgraded|will return|expected to play|set to (?:play|return)"),
 ("ques",    r"questionable|game-time|iffy|doubtful|uncertain|probable"),
]
TAGS = [(k, re.compile(p, re.I)) for k, p in TAGS]
norm = lambda x: re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()).replace(" jr", "").replace(" iii", "").replace(" ii", "").strip()

news = newsfeed.load(); news["key"] = news.player.map(norm)
news["body"] = news.headline.fillna("") + " " + news.text.fillna("")
by = {k: d for k, d in news.groupby("key")}
G = []
for f in sorted(glob.glob(str(OUTPUT / "2026-1*" / "graded.csv"))):
    d = Path(f).parent.name
    if d < "2026-11-30": continue
    g = pd.read_csv(f); g = g[g.a_status.isin(["played", "dnp_cd"])].copy(); g["date"] = d; G.append(g)
g = pd.concat(G, ignore_index=True)
tip = pd.to_datetime(g.tip, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
tag, head, n = [], [], []
for nm, t in zip(g.name, tip):
    d = by.get(norm(nm))
    d = d[(d.posted_et < t - pd.Timedelta(minutes=5)) & (d.posted_et >= t - pd.Timedelta(hours=24))] if d is not None else None
    if d is None or d.empty: tag.append("none"); head.append(""); n.append(0); continue
    d = d.sort_values("posted_et", ascending=False); n.append(len(d)); hit = None
    for k, p in TAGS:                       # strongest tag among his items, newest first
        m = d[d.body.str.contains(p)]
        if len(m): hit = (k, m.headline.iloc[0]); break
    tag.append(hit[0] if hit else "recap/other"); head.append(hit[1] if hit else d.headline.iloc[0])
g["tag"], g["head"], g["n_items"] = tag, head, n
g["start"] = g.starter_tonight.astype(str).eq("True")
g["rm"], g["rd"] = g.a_min - g.proj_min, g.a_DK - g.fp_DK
bc = g.bench_BC_DK > 0
print(f"{g.date.nunique()} nights, {len(g)} player-games; {len(news)} items; {(g.n_items>0).mean():.0%} of player-games had pregame news\n")
big = g.rm.abs() >= 8
print(f"big minutes misses (8+): {big.sum()}, {(g.n_items>0)[big].mean():.0%} had news | everyone else: {(g.n_items>0)[~big].mean():.0%} had news\n")
rows = []
for (k, s), x in g.groupby(["tag", "start"]):
    b = x[x.bench_BC_DK > 0]
    rows.append({"tag": k, "starter": s, "n": len(x), "min off": x.rm.mean(), "+/-": x.rm.std()/np.sqrt(max(len(x),1)), "DK off": x.rd.mean(), "DK+/-": x.rd.std()/np.sqrt(max(len(x),1)),
                 "BC off": (b.a_DK-b.bench_BC_DK).mean() if len(b) else np.nan, "BC-us": (b.bench_BC_DK-b.fp_DK).mean() if len(b) else np.nan})
print("average (actual - projected): + = played/scored more than we said"); print(pd.DataFrame(rows).round(2).to_string(index=False))

print("\nleave-one-night-out: shift each tag x starter group by its average miss on the other nights (shrunk n/(n+k))")
base = g.rd.abs()
def loo(col, groups, k):
    adj = pd.Series(0.0, index=g.index)
    for d in g.date.unique():
        tr, te = g[g.date != d], g.date == d
        ref = tr.loc[tr.tag == "none"].groupby("start")[col].agg("median")
        for (t, s), x in tr[tr.tag.isin(groups)].groupby(["tag", "start"]):
            m = te & (g.tag == t) & (g.start == s)
            adj[m] = (x[col].median() - ref.get(s, 0)) * len(x) / (len(x) + k)   # median: what average-miss rewards
    return adj
alltags = [k for k, _ in TAGS] + ["recap/other"]
for lab, grp in [("all tags", alltags), ("role tags only", ["limit","gleague_up","out_rot","to_bench","starting","bigger"])] + [(k, [k]) for k, _ in TAGS]:
    for k in ((10, 40) if lab in ("all tags", "role tags only") else (20,)):
        a = loo("rd", grp, k); p = (g.fp_DK + a).clip(lower=0); e = (g.a_DK - p).abs(); m = g.tag.isin(grp)
        nights = (pd.DataFrame({"d": g.date, "x": e - base}).groupby("d").x.mean() < 0).sum()
        print(f"  {lab:15s} k={k:2d}: tagged n={m.sum():4d} miss {base[m].mean():.2f} -> {e[m].mean():.2f} | all players {base.mean():.3f} -> {e.mean():.3f} ({e.mean()-base.mean():+.3f}) | 24+ {(e-base)[g.a_min>=24].mean():+.3f} | better {nights}/{g.date.nunique()} nights")
g.to_parquet(Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT.parent / "cache" / "newsfeed_test.parquet")
