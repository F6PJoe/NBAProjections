"""Would the Bluesky posts have fixed our bench-minute misses? (2026-27 season, injuries known)
  python research/test_bluesky.py BACKTEST_PARQUET
For each player-game: pregame posts (30h before tip -> 5 min before tip) that name him, tagged
'up' (bigger role / starting / back) or 'down' (out of rotation / smaller role)."""
import glob, re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import bluesky
from config import OUTPUT

UP = re.compile(r"increased (?:role|playing time|minutes|usage)|uptick|expanded role|bigger role|more minutes|"
                r"step into|elevated role|starting|will start|to start|gets? the start|in the starting|"
                r"first career start|(?:will|set to|expected to) return|cleared to play|back in the lineup|"
                r"available|upgraded|will play|in the rotation|backup (?:center|point|minutes)|see minutes|"
                r"extended minutes|more run|increased run", re.I)
DOWN = re.compile(r"out of the rotation|fell out of|dnp|coach'?s decision|did not play|didn't play|healthy scratch|"
                  r"won't see the floor|reduced role|fewer minutes|limited role|lost (?:his|a) spot|moved to the bench|"
                  r"minutes? (?:restriction|limit)|limited minutes|not expected to play|won't play|g league|assigned", re.I)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", s)


bt = pd.read_parquet(sys.argv[1])
bt = bt[bt["a_status"].isin(["played", "dnp_cd"])].copy()
bt["date"] = pd.to_datetime(bt["game_date"]).dt.date
# tip times from saved runs (Nov 6+); otherwise assume 7:00 PM ET
tips = {}
for f in glob.glob(str(OUTPUT / "2026-1*" / "projections_all_*.csv")):
    d = pd.read_csv(f, usecols=["team", "tip"]).dropna().drop_duplicates("team")
    for t, tp in zip(d.team, d.tip):
        tp = pd.Timestamp(tp); tips[(tp.tz_convert("America/New_York").date(), t)] = tp
bt["tip"] = [tips.get((d, t), pd.Timestamp(f"{d} 19:00", tz="America/New_York")) for d, t in zip(bt.date, bt.team)]

acc = pd.read_csv(Path(__file__).resolve().parents[1] / "bluesky_accounts.csv")
covered = set(acc.team) - {"ALL"}
posts = bluesky.load()
posts = posts[posts["repost_of"].isna()] if "repost_of" in posts else posts
posts["n"] = posts["text"].map(norm)
posts = posts.sort_values("created")
print(f"{len(posts)} posts, {posts.handle.nunique()} accounts, {posts.created.min():%Y-%m-%d} -> {posts.created.max():%Y-%m-%d}")

up = []; down = []; ment = []
for row in bt.itertuples():
    full = norm(row.name).split()
    if not full:
        up.append(False); down.append(False); ment.append(False); continue
    last = full[-1] if full[-1] not in ("jr", "sr", "ii", "iii", "iv") else full[-2]
    w = posts[(posts.created > row.tip - pd.Timedelta(hours=30)) & (posts.created < row.tip - pd.Timedelta(minutes=5))
              & (posts.team.isin([row.team, "ALL"]))]
    pat = re.compile(r"\b" + re.escape(" ".join(full)) + r"\b|\b" + re.escape(last) + r"\b") if len(last) >= 4 else \
          re.compile(r"\b" + re.escape(" ".join(full)) + r"\b")
    hits = w[w.n.str.contains(pat)]
    if len(hits):  # national accounts need the full name
        hits = hits[(hits.team != "ALL") | hits.n.str.contains(r"\b" + re.escape(" ".join(full)) + r"\b")]
    ment.append(len(hits) > 0)
    up.append(bool(hits.text.str.contains(UP).any()))
    down.append(bool(hits.text.str.contains(DOWN).any()))
bt["mention"], bt["up"], bt["down"] = ment, up, down
bt["covered"] = bt.team.isin(covered)
bt["miss"] = bt.a_min - bt.proj_min
bench = bt[bt.starter_tonight != True]

print(f"\nBench player-games: {len(bench)} ({bench.covered.mean():.0%} on teams with a Bluesky beat writer)")
for lab, sel in (("covered teams", bench.covered), ("uncovered teams (national accounts only)", ~bench.covered)):
    b = bench[sel]
    big_up = b[b.miss >= 8]; big_dn = b[b.miss <= -8]; ok = b[b.miss.abs() < 4]
    print(f"\n{lab}: {len(b)} bench player-games")
    print(f"  played 8+ min MORE than we said: {len(big_up)} | named pregame {big_up.mention.mean():.0%} | tagged 'up' {big_up.up.mean():.0%} | tagged 'down' {big_up.down.mean():.0%}")
    print(f"  played 8+ min LESS than we said: {len(big_dn)} | named pregame {big_dn.mention.mean():.0%} | tagged 'down' {big_dn.down.mean():.0%} | tagged 'up' {big_dn.up.mean():.0%}")
    print(f"  we were within 4 min:            {len(ok)} | named pregame {ok.mention.mean():.0%} | tagged up {ok.up.mean():.0%} / down {ok.down.mean():.0%}")

# what a simple rule would have done: 'up' only -> +k minutes; 'down' only -> x factor (bench players, all teams)
def apply(k, f):
    m = bench.proj_min.copy()
    u = bench.up & ~bench.down; d = bench.down & ~bench.up
    m[u] = m[u] + k; m[d] = m[d] * f
    fp = bench.fp_DK * (m / bench.proj_min.clip(lower=0.5)).where(bench.proj_min > 0.5, 1.0)
    fp[u & (bench.proj_min <= 0.5)] = bench.fp_DK[u & (bench.proj_min <= 0.5)] + k * 0.9
    return (m - bench.a_min).abs().mean(), (fp - bench.a_fp_DK).abs().mean(), int(u.sum()), int(d.sum())
base = ((bench.proj_min - bench.a_min).abs().mean(), (bench.fp_DK - bench.a_fp_DK).abs().mean())
print(f"\nSimple rule on all bench players (season so far, {bench.date.nunique()} nights):")
print(f"  current: minutes miss {base[0]:.3f}, DK miss {base[1]:.3f}")
for k, f in ((3, 0.7), (5, 0.5), (8, 0.4)):
    mm, dk, nu, nd = apply(k, f)
    print(f"  'up' +{k} min / 'down' x{f}: minutes {mm:.3f} ({mm-base[0]:+.3f}), DK {dk:.3f} ({dk-base[1]:+.3f})  [{nu} up, {nd} down tags]")
bench.to_parquet(Path(sys.argv[1]).with_name("bsky_bench.parquet"))
