"""Score past nights' projections against the real box scores.

  python grade.py                 # every graded-able date in output/
  python grade.py --date 2026-11-06

Uses the LAST projections file saved before that night's first tip-off (what the
site was showing at lock) and appends one line per date to output/accuracy_log.csv.
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd

import sdv
from backtest import actual_fp
from config import CURRENT_SEASON, OUTPUT
from history import load_player_games


def pick_file(folder):
    files = sorted(folder.glob("projections_all_*.csv"))
    if not files:
        return None
    first = pd.read_csv(files[-1], usecols=["tip"])["tip"].dropna()
    if first.empty:
        return files[-1]
    lock = pd.to_datetime(first, utc=True).min().tz_convert("America/New_York")
    before = [f for f in files if f.stem[-4:] < lock.strftime("%H%M")]
    return before[-1] if before else files[0]


def lock_projections(folder):
    """Each player's row from the last run saved before HIS game tipped (later games keep
    updating after the first tip, e.g. starters confirmed 5 min before an 8 PM game)."""
    files = sorted(folder.glob("projections_all_*.csv"))
    if not files:
        return None
    rows = []
    for f in files:
        d = pd.read_csv(f)
        d["_run"] = f.stem[-4:]
        rows.append(d)
    allp = pd.concat(rows, ignore_index=True)
    tip = pd.to_datetime(allp["tip"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    allp["_tip"] = tip.dt.strftime("%H%M")
    pre = allp[allp["_tip"].isna() | (allp["_run"] < allp["_tip"])]
    first = allp.sort_values("_run").drop_duplicates("player_id")      # fallback: earliest run
    out = pre.sort_values("_run").drop_duplicates("player_id", keep="last")
    out = pd.concat([out, first[~first["player_id"].isin(out["player_id"])]])
    return out.drop(columns=["_tip"])


def grade(date, pg):
    folder = OUTPUT / f"{date:%Y-%m-%d}"
    f = pick_file(folder)
    if f is None:
        return None
    proj = lock_projections(folder)
    act = pg[pg["game_date"] == pd.Timestamp(date)]
    if act.empty:
        return None
    act = act.assign(a_DK=actual_fp(act)[0], a_FD=actual_fp(act)[1])
    act = act.rename(columns={"min": "a_min", "status": "a_status"})
    m = proj.merge(act[["player_id", "a_min", "a_status", "a_DK", "a_FD"]], on="player_id", how="inner")
    m = m[m["a_status"].isin(["played", "dnp_cd"]) & (m["Status"].fillna("") != "OUT")]
    e_dk = m["fp_DK"] - m["a_DK"]
    big = m["proj_min"] >= 20
    row = {"date": f"{date:%Y-%m-%d}", "file": f"per-player lock (first tip {f.stem[-4:]})", "players": len(m),
           "DK_MAE": e_dk.abs().mean(), "FD_MAE": (m["fp_FD"] - m["a_FD"]).abs().mean(),
           "DK_MAE_proj20plus": e_dk[big].abs().mean(), "min_MAE": (m["proj_min"] - m["a_min"]).abs().mean(),
           "DK_bias": e_dk.mean(),
           "missed_scratches": int(((m["a_status"] == "dnp_cd") & (m["proj_min"] >= 15)).sum())}
    m = fill_benchmarks(m, date)
    for src in ("DFF", "FP", "BC"):
        for site, actual in (("DK", "a_DK"), ("FD", "a_FD")):
            col = f"bench_{src}_{site}"
            if col not in m.columns or not (m[col] > 0).any():
                continue
            b = m[m[col] > 0]
            row[f"{src}_{site}_players"] = len(b)
            row[f"ours_{site}_MAE_vs_{src}"] = (b[f"fp_{site}"] - b[actual]).abs().mean()
            row[f"{src}_{site}_MAE"] = (b[col] - b[actual]).abs().mean()
    m.assign(err_DK=e_dk).to_csv(folder / "graded.csv", index=False)
    return row


def fill_benchmarks(m, date):
    """Projection files saved before a source was added can still be graded against it,
    for sources that keep past dates (DFF, FantasyPros). BlueCollar cannot be back-filled."""
    import benchmark
    from names import Matcher
    mt = Matcher(zip(m["player_id"], m["name"], m["team"]))
    for site in ("DK", "FD"):
        col = f"bench_DFF_{site}"
        if col not in m.columns or not (m[col] > 0).any():
            df = benchmark.dff(date, site)
            if not df.empty:
                ids = [mt.match(n, t) for n, t in zip(df["name"], df["team"])]
                vals = {i: v for i, v in zip(ids, df["ppg_proj"]) if i is not None}
                m[col] = m["player_id"].map(vals)
    if benchmark.USE_FP and ("bench_FP_DK" not in m.columns or not (m["bench_FP_DK"] > 0).any()):
        fp = benchmark.fantasypros(date, CURRENT_SEASON)
        if not fp.empty:
            fp = fp.drop_duplicates("player_id").set_index("player_id")
            m["bench_FP_DK"] = m["player_id"].map(fp["fp_DK"])
            m["bench_FP_FD"] = m["player_id"].map(fp["fp_FD"])
    return m


def regrade(date, use_starters=True):
    """Re-project a past night as if the final inactive list (and, by default, confirmed
    starters) had been known, with that day's saved Vegas lines; score vs benchmarks."""
    import backtest
    import benchmark
    import live
    import model
    from names import Matcher

    pg, tg = backtest.load_all([CURRENT_SEASON])
    games = live.saved_games(date)
    lookup = {}
    for g in games.itertuples():
        if g.total and g.spread_home is not None:
            lookup[(pd.Timestamp(date), g.home)] = {"total": g.total, "spread": g.spread_home}
            lookup[(pd.Timestamp(date), g.away)] = {"total": g.total, "spread": -g.spread_home}
    if not lookup:   # no run saved that day: use the lines DailyFantasyFuel lists per game
        for site in ("DK", "FD"):
            df = benchmark.dff(date, site)
            if not df.empty:
                for t, sp, ou in df.dropna(subset=["spread", "ou"])[["team", "spread", "ou"]].drop_duplicates("team").values:
                    lookup.setdefault((pd.Timestamp(date), t), {"total": ou, "spread": sp})
        games = pd.DataFrame({"home": sorted({k[1] for k in lookup})[::2]}) if lookup else games
    r = backtest.run([CURRENT_SEASON], pg=pg, tg=tg, quiet=True, vegas_lookup=lookup,
                     use_starters=use_starters, only_dates=[date])
    if r.empty:
        return None
    r["a_fp_DK"], r["a_fp_FD"] = r["a_fp_DK"], r["a_fp_FD"]
    mt = Matcher(zip(r["player_id"], r["name"], r["team"]))

    def by_name(df, col):
        ids = [mt.match(n, t) for n, t in zip(df["name"], df["team"])]
        return {i: v for i, v in zip(ids, df[col]) if i is not None}

    sg = live.saved_games(date)
    tips_by_team = {}
    for g in sg.itertuples():
        tips_by_team[g.home] = tips_by_team[g.away] = f"{g.tip:%H%M}"
    notes = {}
    for site in ("DK", "FD"):
        d = benchmark.dff(date, site)
        r[f"bench_DFF_{site}"] = r["player_id"].map(by_name(d, "ppg_proj")) if not d.empty else np.nan
        bc, stamp = benchmark.bluecollar_saved(date, site, tips_by_team=tips_by_team)
        r[f"bench_BC_{site}"] = r["player_id"].map(by_name(bc, "proj")) if not bc.empty else np.nan
        if stamp:
            notes["BC"] = f"BlueCollar snapshot saved {stamp[:2]}:{stamp[2:]} ET"
    fp = benchmark.fantasypros(date, CURRENT_SEASON) if benchmark.USE_FP else pd.DataFrame()
    if not fp.empty:
        fp = fp.drop_duplicates("player_id").set_index("player_id")
        r["bench_FP_DK"], r["bench_FP_FD"] = r["player_id"].map(fp["fp_DK"]), r["player_id"].map(fp["fp_FD"])
    import props
    r, pstamp = props.attach(r, date)
    if pstamp:
        notes["props"] = f"props pulled {pstamp[:2]}:{pstamp[2:]} ET"
    r.to_csv(OUTPUT / f"{date:%Y-%m-%d}" / "regraded_injuries_known.csv", index=False)
    return r, notes, len(lookup) // 2, len(games)


def print_regrade(date, r, notes, n_lines, n_games):
    e = r["fp_DK"] - r["a_fp_DK"]
    print(f"\n=== {date} re-graded as if injuries were known "
          f"(real inactives + starters, Vegas lines for {n_lines}/{n_games} games) ===")
    print(f"all {len(r)} players who dressed: DK MAE {e.abs().mean():.2f} | FD MAE "
          f"{(r['fp_FD'] - r['a_fp_FD']).abs().mean():.2f} | minutes MAE "
          f"{(r['proj_min'] - r['a_min']).abs().mean():.2f} | bias {e.mean():+.2f}")
    for src, label in (("BC", "BlueCollar"), ("DFF", "DailyFantasyFuel"), ("FP", "FantasyPros")):
        for site in ("DK", "FD"):
            col = f"bench_{src}_{site}"
            if col not in r.columns or not (r[col] > 0).any():
                continue
            b = r[r[col] > 0]
            ours = (b[f"fp_{site}"] - b[f"a_fp_{site}"]).abs()
            theirs = (b[col] - b[f"a_fp_{site}"]).abs()
            print(f"  vs {label:16s} {site}: same {len(b):3d} players | ours {ours.mean():.2f}  "
                  f"theirs {theirs.mean():.2f} | we were closer on {100 * (ours < theirs).mean():.0f}%")
    for v in notes.values():
        print(f"  ({v})")
    print_props_test(r)


def log_props_test(date, r):
    """Keep every player's projection, props-implied numbers and result in output/props_test_log.csv
    (one row per player-night, re-written if a night is re-graded) and print season-to-date totals."""
    import props
    if "prop_pts" not in r.columns:
        return
    b = r.dropna(subset=["prop_pts"]).copy()
    if b.empty:
        return
    b["night"] = f"{date:%Y-%m-%d}"
    for w in (0.25, 0.5, 0.75, 1.0):
        b[f"fp_DK_props{int(w * 100)}"] = props.blend_dk(b, w)
    keep = ["night", "player_id", "name", "team", "proj_min", "a_min", "fp_DK", "a_fp_DK",
            "fp_DK_props25", "fp_DK_props50", "fp_DK_props75", "fp_DK_props100"]
    keep += [c for s in ("pts", "reb", "ast", "fg3m") for c in (s, f"prop_{s}", f"a_{s}") if c in b.columns]
    f = OUTPUT / "props_test_log.csv"
    log = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(log):
        log = log[log["night"] != b["night"].iloc[0]]
    log = pd.concat([log, b[keep]]).sort_values(["night", "player_id"])
    log.to_csv(f, index=False)
    big = log["a_min"] >= 24
    print()
    print(f"  PROPS TEST SEASON TO DATE: {log['night'].nunique()} nights, {len(log)} players "
          f"({int(big.sum())} played 24+)")
    for lab, col in (("ours", "fp_DK"), ("25% toward props", "fp_DK_props25"), ("50% toward props", "fp_DK_props50"),
                     ("75% toward props", "fp_DK_props75"), ("100% props", "fp_DK_props100")):
        e = (log[col] - log["a_fp_DK"]).abs()
        nights_better = (log.assign(e=e, e0=(log["fp_DK"] - log["a_fp_DK"]).abs())
                         .groupby("night").apply(lambda g: g["e"].mean() < g["e0"].mean(), include_groups=False).sum())
        extra = "" if col == "fp_DK" else f" | beat ours on {nights_better}/{log['night'].nunique()} nights"
        print(f"    {lab:18s} all {e.mean():.2f} | 24+ {e[big].mean():.2f}{extra}")


def print_props_test(r):
    """TEST: would moving our pts/reb/ast/3s toward the prop-implied averages have helped?"""
    import props
    if "prop_pts" not in r.columns:
        return
    b = r.dropna(subset=["prop_pts"])
    if b.empty:
        return
    print(f"  props test ({len(b)} players with a points prop; 24+ min = {int((b['a_min'] >= 24).sum())}):")
    for s in ("pts", "reb", "ast", "fg3m"):
        c = b.dropna(subset=[f"prop_{s}"])
        print(f"    {s:4s} {len(c):3d}: ours miss {(c[s] - c[f'a_{s}']).abs().mean():.2f}  "
              f"props miss {(c[f'prop_{s}'] - c[f'a_{s}']).abs().mean():.2f}")
    for w in (0, 0.25, 0.5, 0.75, 1.0):
        e = props.blend_dk(b, w) - b["a_fp_DK"]
        big = b["a_min"] >= 24
        print(f"    DK with {int(w * 100):3d}% toward props: all {e.abs().mean():.2f} | 24+ min {e[big].abs().mean():.2f}")


def _fmt(v):
    return f"{v:5.1f}" if pd.notna(v) else "    -"     # blank = that site didn't cover the game


def _closest(ours, bc, dff, actual):
    opts = {k: abs(v - actual) for k, v in {"us": ours, "BC": bc, "DFF": dff}.items() if pd.notna(v)}
    best = min(opts.values())
    return "/".join(k for k, v in opts.items() if abs(v - best) < 0.05)


def _unlisted_as_zero(d, col):
    """A site that covered his team but left him off its list projected him at 0 (Joe 2026-12-05:
    if they didn't list him and he didn't play, they got it right). Teams a site didn't cover stay blank."""
    covered = set(d.loc[d[col] > 0, "team"])
    return d[col].where(d[col] > 0, d["team"].isin(covered).map({True: 0.0, False: float("nan")}))


def top_players(date, n_top=12, n_stars=20):
    """As published (each player's last projection before his tip): how close everyone was on our
    biggest projections and on the night's top scorers - the players DFS lineups are built around."""
    f = OUTPUT / f"{date:%Y-%m-%d}" / "graded.csv"
    if not f.exists():
        return
    g = pd.read_csv(f)
    g = g[g["a_status"].isin(["played", "dnp_cd"])].copy()
    for c in ("bench_BC_DK", "bench_DFF_DK"):
        if c not in g:
            g[c] = float("nan")
    err = lambda col, d: (d[col] - d["a_DK"]).abs()

    def summary(label, d):
        line = f"    {label}: ours {err('fp_DK', d).mean():.2f}"
        for lab, col in (("BC", "bench_BC_DK"), ("DFF", "bench_DFF_DK")):
            b = d[d[col] > 0]
            if len(b):
                line += f" | vs {lab} on same {len(b)}: ours {err('fp_DK', b).mean():.2f} {lab} {err(col, b).mean():.2f}"
        print(line)

    print("\n  TOP PLAYERS (as published, DK)")
    summary(f"our top {n_stars} projections", g.sort_values("fp_DK", ascending=False).head(n_stars))
    top = g.sort_values("a_DK", ascending=False).head(n_top)
    # did we have the big scorers ranked near the top? (an average miss here just rewards projecting high)
    b = g[g["bench_BC_DK"] > 0]
    if len(b) >= 60:
        best = set(b.nlargest(n_top, "a_DK").index)
        hit = lambda col, n: len(best & set(b.nlargest(n, col).index))
        print(f"    night's top {n_top} scorers we had ranked in our own top 12 / 20 / 30: "
              + " | ".join(f"{lab} {' / '.join(str(hit(c, n)) for n in (12, 20, 30))}"
                           for lab, c in (("ours", "fp_DK"), ("BC", "bench_BC_DK"))))
    print(f"    {'player':22s} {'team':4s} | {'DK ours':>7s} {'BC':>5s} {'DFF':>5s} {'actual':>6s} | closest")
    top = top.assign(bc0=_unlisted_as_zero(g, "bench_BC_DK").loc[top.index], dff0=top["bench_DFF_DK"].where(top["bench_DFF_DK"] > 0))
    for q in top.itertuples():
        print(f"    {q.name[:22]:22s} {q.team:4s} | {q.fp_DK:7.1f} {_fmt(q.bench_BC_DK)} {_fmt(q.bench_DFF_DK)} {q.a_DK:6.1f} | "
              f"{_closest(q.fp_DK, q.bc0, q.dff0, q.a_DK)}")


def _stat_frame(date, pg, S):
    f = OUTPUT / f"{date:%Y-%m-%d}" / "graded.csv"
    if not f.exists():
        return pd.DataFrame()
    g = pd.read_csv(f)
    g = g[g["a_status"].isin(["played", "dnp_cd"])].drop(columns=["a_min"], errors="ignore")
    act = pg[pg["game_date"] == pd.Timestamp(date)][["player_id"] + S + ["min"]].drop_duplicates("player_id")
    act.columns = ["player_id"] + [f"a_{c}" for c in S + ["min"]]
    return g.merge(act, on="player_id", how="inner").assign(date=f"{date}")


def stat_lines(date, pg):
    """As published: how close each projected stat came to the box score (all players and 24+ min),
    with the prop lines on the same players where we have them; tonight and season to date."""
    S = ["pts", "reb", "ast", "stl", "blk", "tov", "fg3m"]
    g = _stat_frame(date, pg, S)
    if g.empty:
        return
    days = sorted(dt.date.fromisoformat(p.name) for p in OUTPUT.glob("20*-*-*") if p.is_dir()
                  and dt.date.fromisoformat(p.name) <= date)
    allg = pd.concat([_stat_frame(d, pg, S) for d in days], ignore_index=True)
    names = {"pts": "PTS", "reb": "REB", "ast": "AST", "stl": "STL", "blk": "BLK", "tov": "TOV", "fg3m": "3PM", "min": "MIN"}
    print(f"\n  STAT LINES (as published, average miss per player; 'vs props' = same players with a prop line)")
    print(f"    {'':4s} {'tonight':>8s} {'24+ min':>8s} {'bias':>6s} | {'vs props (ours/props)':>21s} | "
          f"{'season':>7s} {'24+':>6s}  ({allg['date'].nunique()} nights)")
    for st in S + ["min"]:
        ours = "proj_min" if st == "min" else st
        e = (g[ours] - g[f"a_{st}"]).abs()
        ea = (allg[ours] - allg[f"a_{st}"]).abs()
        vp = ""
        if f"prop_{st}" in g and g[f"prop_{st}"].notna().any():
            m = g[f"prop_{st}"].notna()
            vp = f"{e[m].mean():5.2f} / {(g[f'prop_{st}'] - g[f'a_{st}']).abs()[m].mean():5.2f}"
        print(f"    {names[st]:4s} {e.mean():8.2f} {e[g['a_min'] >= 24].mean():8.2f} {(g[ours] - g[f'a_{st}']).mean():+6.2f} | "
              f"{vp:>21s} | {ea.mean():7.2f} {ea[allg['a_min'] >= 24].mean():6.2f}")


def learned_check(date, show=8):
    """SILENT TEST: learned minutes (learned.py) against what we published, from the very same run for each
    player, on the players BlueCollar listed. Tonight and test to date; log in output/learned_test_log.csv."""
    folder = OUTPUT / f"{date:%Y-%m-%d}"
    files = sorted(folder.glob("learned_*.csv"))
    if not files or not (folder / "graded.csv").exists():
        return
    g = pd.read_csv(folder / "graded.csv")
    for c in ("bench_BC_DK", "bench_DFF_DK"):
        if c not in g:
            g[c] = float("nan")
    lm = pd.concat([pd.read_csv(f).assign(_run=int(f.stem[-4:])) for f in files], ignore_index=True)
    g["_run"] = g["_run"].astype(int)
    m = g.merge(lm[["player_id", "_run", "learned_min", "learned_DK", "learned_FD"]], on=["player_id", "_run"], how="left")
    missing = int(m["learned_DK"].isna().sum())
    m = m.dropna(subset=["learned_DK"]).assign(night=f"{date:%Y-%m-%d}")
    if m.empty:
        return
    keep = ["night", "player_id", "name", "team", "starter_tonight", "proj_min", "learned_min", "a_min", "fp_DK", "learned_DK",
            "bench_BC_DK", "bench_DFF_DK", "a_DK", "fp_FD", "learned_FD", "a_FD"]
    f = OUTPUT / "learned_test_log.csv"
    log = pd.read_csv(f) if f.exists() else pd.DataFrame()
    log = log[log["night"] != m["night"].iloc[0]] if len(log) else log
    log = pd.concat([log, m[keep]]).sort_values(["night", "player_id"])
    log.to_csv(f, index=False)

    def line(label, d):
        if d.empty:
            return
        e = lambda c: (d[c] - d["a_DK"]).abs().mean()
        print(f"    {label:22s} {len(d):5d} | {e('fp_DK'):6.2f} {e('learned_DK'):8.2f} {e('bench_BC_DK'):6.2f}")

    print("\n  LEARNED MINUTES, SILENT TEST (not in the projections; average DK miss, players BC listed)")
    if missing:
        print(f"    ({missing} players had no learned number from their last run: left out)")
    for title, d in ((f"{date}", m), ("test to date", log[log["night"] <= f"{date:%Y-%m-%d}"])):
        d = d[d["bench_BC_DK"] > 0]
        if d.empty:
            continue
        st = d["starter_tonight"].astype(str).isin(["True", "1", "1.0"])
        n = d["night"].nunique()
        print(f"    {title + (f' ({n} nights)' if title == 'test to date' else ''):22s} {'':5s} | {'ours':>6s} {'learned':>8s} {'BC':>6s}")
        line("all", d)
        line("bench", d[~st])
        line("starters", d[st])
        line("played 24+ min", d[d["a_min"] >= 24])
        line("our top 20", d[d.groupby("night")["fp_DK"].rank(ascending=False, method="first") <= 20])
        by = d.assign(o=(d["fp_DK"] - d["a_DK"]).abs(), l=(d["learned_DK"] - d["a_DK"]).abs(),
                      b=(d["bench_BC_DK"] - d["a_DK"]).abs()).groupby("night")[["o", "l", "b"]].mean()
        if title == "test to date":
            print(f"    nights learned beat ours {int((by.l < by.o).sum())}/{n} | learned beat BC {int((by.l < by.b).sum())}/{n} "
                  f"| ours beat BC {int((by.o < by.b).sum())}/{n}")
    x = m.assign(ch=m["learned_min"] - m["proj_min"])
    x = x[x["ch"].abs() >= 3].sort_values("ch", key=abs, ascending=False)
    if len(x):
        better = ((x["learned_min"] - x["a_min"]).abs() < (x["proj_min"] - x["a_min"]).abs()).sum()
        print(f"    minutes moved 3+: {len(x)} players, closer on {better}")
        for q in x.head(show).itertuples():
            print(f"      {q.name[:22]:22s} {q.team:4s} ours {q.proj_min:4.1f} -> learned {q.learned_min:4.1f} | played {q.a_min:4.1f}")


def news_flags_check(date):
    """SILENT TEST: news notes (news_flags.py) against what we published, from each player's own last run.
    Tonight's players and the test to date; log in output/newsflags_test_log.csv."""
    folder = OUTPUT / f"{date:%Y-%m-%d}"
    files = sorted(folder.glob("newsflags_*.csv"))
    if not files or not (folder / "graded.csv").exists():
        return
    g = pd.read_csv(folder / "graded.csv")
    if "bench_BC_DK" not in g:
        g["bench_BC_DK"] = float("nan")
    nf = [pd.read_csv(f).assign(_run=int(f.stem[-4:])) for f in files]
    nf = pd.concat([x for x in nf if len(x)] or nf[:1], ignore_index=True)
    g["_run"] = g["_run"].astype(int)
    m = g.merge(nf[["player_id", "_run", "flag", "posted_et", "note", "news_min", "news_DK", "news_FD"]], on=["player_id", "_run"])
    m = m.assign(night=f"{date:%Y-%m-%d}", players_that_night=len(g))
    keep = ["night", "player_id", "name", "team", "flag", "proj_min", "news_min", "a_min", "fp_DK", "news_DK", "bench_BC_DK",
            "a_DK", "fp_FD", "news_FD", "a_FD", "posted_et", "note", "players_that_night"]
    f = OUTPUT / "newsflags_test_log.csv"
    log = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=keep)
    old = log[log["night"] != f"{date:%Y-%m-%d}"]
    log = pd.concat([x for x in (old, m[keep]) if len(x)]) if len(old) or len(m) else old
    log.sort_values(["night", "player_id"]).to_csv(f, index=False)
    print("\n  NEWS NOTES, SILENT TEST (not in the projections; minutes restrictions -8%, 'not expected to play' = 0)")
    if m.empty:
        print("    no players flagged tonight")
    for q in m.itertuples():
        print(f"    {q.name[:22]:22s} {q.team:4s} {q.flag:11s} | min ours {q.proj_min:4.1f} news {q.news_min:4.1f} played {q.a_min:4.1f} | "
              f"DK ours {q.fp_DK:4.1f} news {q.news_DK:4.1f} BC {_fmt(q.bench_BC_DK)} actual {q.a_DK:4.1f}")
    t = log[log["night"] <= f"{date:%Y-%m-%d}"]
    for kind, d in t.groupby("flag"):
        eo, en = (d["fp_DK"] - d["a_DK"]).abs(), (d["news_DK"] - d["a_DK"]).abs()
        print(f"    test to date, {kind}: {len(d)} players | average DK miss ours {eo.mean():.2f} news {en.mean():.2f} | "
              f"news closer on {int((en < eo).sum())} | minutes projected {d['proj_min'].mean():.1f} played {d['a_min'].mean():.1f}")


def news_check(date, r, min_miss=8.0, show=12):
    """Big minutes misses (injuries known) and the news-feed items about each player posted in the
    24 hours before his tip (newsfeed.py; TEST ONLY). Prints, and logs to output/news_check_log.csv."""
    import unicodedata
    import live
    import newsfeed
    news = newsfeed.load()
    if news.empty:
        return
    norm = lambda x: unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower().strip()
    news["key"] = news["player"].map(norm)
    tips = {}
    for g in live.saved_games(date).itertuples():
        t = pd.Timestamp(g.tip).tz_convert("America/New_York").tz_localize(None)
        tips[g.home] = tips[g.away] = t
    x = r[r["a_status"].isin(["played", "dnp_cd"])].copy()
    for c in ("bench_BC_DK", "bench_DFF_DK"):
        if c not in x:
            x[c] = float("nan")
    # BlueCollar lists nearly everyone, so leaving a player off = a 0 projection. DFF lists only part of
    # each team, so a missing DFF number stays blank.
    x["bc0"], x["dff0"] = _unlisted_as_zero(x, "bench_BC_DK"), x["bench_DFF_DK"].where(x["bench_DFF_DK"] > 0)
    x["miss"] = x["a_min"] - x["proj_min"]
    x = x[x["miss"].abs() >= min_miss].sort_values("miss", key=abs, ascending=False)
    rows = []
    for p in x.itertuples():
        tip = tips.get(p.team)
        if tip is None:
            continue
        items = news[(news["key"] == norm(p.name)) & (news["posted_et"] < tip) & (news["posted_et"] >= tip - pd.Timedelta(hours=24))]
        last = items.sort_values("posted_et").tail(2)
        rows.append({"date": f"{date}", "player": p.name, "team": p.team, "proj_min": round(p.proj_min, 1),
                     "a_min": round(p.a_min, 1), "ours_dk": round(p.fp_DK, 1),
                     "bc_dk": round(p.bc0, 1), "dff_dk": round(p.dff0, 1),
                     "actual_dk": round(p.a_fp_DK, 1), "items_before_tip": len(items),
                     "latest": " || ".join(f"[{t:%I:%M %p}] {h}" for t, h in zip(last["posted_et"], last["headline"]))})
    if not rows:
        return
    df = pd.DataFrame(rows)
    print(f"\n  BIG MISSES + news check (as published): {len(df)} players missed by {min_miss:.0f}+ min; "
          f"{int((df.items_before_tip > 0).sum())} had news-feed items in the 24 h before tip")
    print(f"    {'player':22s} {'team':4s} {'min proj/act':>12s} | {'DK ours':>7s} {'BC':>5s} {'DFF':>5s} {'actual':>6s} | {'closest':9s} | news")
    for q in df.head(show).itertuples():
        print(f"    {q.player[:22]:22s} {q.team:4s} {q.proj_min:5.1f}/{q.a_min:<5.1f}  | {q.ours_dk:7.1f} {_fmt(q.bc_dk)} {_fmt(q.dff_dk)} "
              f"{q.actual_dk:6.1f} | {_closest(q.ours_dk, q.bc_dk, q.dff_dk, q.actual_dk):9s} | {q.items_before_tip} {q.latest[:100]}")
    f = OUTPUT / "news_check_log.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    old = old[old["date"] != f"{date}"] if len(old) else old
    pd.concat([old, df]).to_csv(f, index=False)


def main(dates=None):
    sdv.refresh([CURRENT_SEASON])
    pg = load_player_games([CURRENT_SEASON])
    if not dates:
        dates = sorted(dt.date.fromisoformat(p.name) for p in OUTPUT.glob("20*-*-*") if p.is_dir())
    log_f = OUTPUT / "accuracy_log.csv"
    log = pd.read_csv(log_f) if log_f.exists() else pd.DataFrame()
    rows = []
    for d in dates:
        r = grade(d, pg)
        if r:
            rows.append(r)
            print(f"{r['date']}: {r['players']} players | DK MAE {r['DK_MAE']:.2f} "
                  f"(proj 20+ min {r['DK_MAE_proj20plus']:.2f}) | min MAE {r['min_MAE']:.2f}")
            names = {"DFF": "DailyFantasyFuel", "FP": "FantasyPros", "BC": "BlueCollar"}
            for src, label in names.items():
                for site in ("DK", "FD"):
                    if r.get(f"{src}_{site}_players"):
                        print(f"    vs {label:16s} {site}: same {r[f'{src}_{site}_players']:3d} players | "
                              f"ours {r[f'ours_{site}_MAE_vs_{src}']:.2f}  theirs {r[f'{src}_{site}_MAE']:.2f}")
            out = regrade(d)               # model-only re-run (behind the scenes: props test + logs)
            if out:
                for v in out[1].values():
                    print(f"  ({v})")
                print_props_test(out[0])
                log_props_test(d, out[0])
                try:
                    stat_lines(d, pg)
                except Exception as e:
                    print(f"  stat lines: failed - {e}")
                try:
                    top_players(d)
                except Exception as e:
                    print(f"  top players: failed - {e}")
                try:
                    learned_check(d)
                except Exception as e:     # TEST ONLY: never break the grade
                    print(f"  learned minutes test: failed - {e}")
                try:
                    news_flags_check(d)
                except Exception as e:     # TEST ONLY: never break the grade
                    print(f"  news notes test: failed - {e}")
                try:
                    pub = pd.read_csv(OUTPUT / f"{d:%Y-%m-%d}" / "graded.csv").rename(columns={"a_DK": "a_fp_DK"})
                    news_check(d, pub)         # as published: what was on the sheet
                except Exception as e:     # TEST ONLY: never break the grade
                    print(f"  news check: failed - {e}")
        else:
            print(f"{d}: no box scores yet")
    if rows:
        new = pd.DataFrame(rows)
        log = pd.concat([log[~log.get("date", pd.Series(dtype=str)).isin(new["date"])] if len(log) else log, new])
        log.sort_values("date").round(3).to_csv(log_f, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    a = ap.parse_args()
    main([dt.date.fromisoformat(a.date)] if a.date else None)
