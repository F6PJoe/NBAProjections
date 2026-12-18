"""Player prop lines from SportsGameOdds (free plan) - TEST ONLY, not a model input yet.

  python props.py                  # pull tonight's NBA props (if the pull rules allow)
  python props.py --date 2026-11-11

Free plan = 2,500 "objects" a month; one game returned = one object, however many
props it carries. A night of 8 games costs ~8, so one or two pulls a day is cheap.
Their terms are fine for evaluation; ask them before props drive published numbers.

Each prop (fair line + fair over odds, bookmaker margin removed) is turned into an
implied average: the mean of a normal(mu, c*sqrt(mu)) that puts that much chance
above the line (c = the model's sd_coef). grade.py compares those with our numbers.
"""
import argparse
import datetime as dt
import gzip
import json
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq
from scipy.stats import norm

from config import LIVE, PARAMS, secret, team_code

URL = "https://api.sportsgameodds.com/v2/events"
ET = ZoneInfo("America/New_York")
# their statID -> our stat name
STAT_MAP = {"points": "pts", "rebounds": "reb", "assists": "ast", "threePointersMade": "fg3m",
            "steals": "stl", "blocks": "blk", "turnovers": "tov"}
SD_COEF = {**PARAMS["sd_coef"], "fg3m": 1.1, "tov": 1.0}
FIRST_PULL_HOUR = 12  # books post most player props by midday; earlier pulls cost the same and return little
MIDDAY_HOURS = (12, 16)       # all of tonight's games at noon and 4 PM (gives early runs a blend)
NEAR_TIP_MIN = (75, 40, 15)   # + pulls 75, 40 and 15 minutes before each tip group, THAT group's games only
GROUP_GAP_MIN = 120           # games within 2 hours of a group's first tip count as one group
MONTH_SOFT_CAP = 2000         # free plan = 2,500 objects/month: past 2,000, only the 40-minute pull runs
# typical 10-game night: 10 + 10 + 3 x ~10 = ~50 objects; 15-game night ~75 -> ~1,500-2,000 a month


def _american_to_prob(o):
    o = float(o)
    return -o / (-o + 100) if o < 0 else 100 / (o + 100)


def implied_mean(line, p_over, c):
    """Mean of normal(mu, c*sqrt(mu)) with P(X > line) = p_over."""
    p_over = min(max(p_over, 0.03), 0.97)
    f = lambda mu: (1 - norm.cdf((line - mu) / (c * np.sqrt(mu)))) - p_over
    try:
        return brentq(f, 0.05, max(3 * line + 10, 10))
    except ValueError:
        return np.nan


def fetch(date, until=None):
    key = secret("SPORTSGAMEODDS_API_KEY")
    if not key:
        raise SystemExit("SPORTSGAMEODDS_API_KEY missing from .env")
    start = dt.datetime.combine(date, dt.time(6), ET)          # 6 AM ET .. 6 AM ET next day
    params = {"leagueID": "NBA", "oddsAvailable": "true", "limit": 50,
              # games already under way are skipped: their lines are live in-game lines (and cost objects)
              "startsAfter": max(start, dt.datetime.now(ET)).astimezone(dt.timezone.utc).isoformat(),
              "startsBefore": min(start + dt.timedelta(days=1), until or start + dt.timedelta(days=1))
                              .astimezone(dt.timezone.utc).isoformat()}
    events, cursor = [], None
    for _ in range(5):
        if cursor:
            params["cursor"] = cursor
        r = requests.get(URL, params=params, headers={"x-api-key": key}, timeout=60)
        r.raise_for_status()
        j = r.json()
        events += j.get("data", [])
        cursor = j.get("nextCursor")
        if not cursor or not j.get("data"):
            break
        time.sleep(7)                                               # 10 requests/minute
    # keep only games that start on this ET date
    keep = [e for e in events
            if dt.datetime.fromisoformat(e["status"]["startsAt"].replace("Z", "+00:00")).astimezone(ET).date() == date]
    return keep


def tidy(events):
    rows = []
    for ev in events:
        st = ev.get("status", {})
        if st.get("started") or st.get("live"):        # in-game lines already know the score - never use
            continue
        teams = {side: team_code(ev["teams"][side]["names"]["short"]) for side in ("home", "away")}
        by_id = {ev["teams"][s]["teamID"]: t for s, t in teams.items()}
        players = ev.get("players", {})
        for oid, o in ev.get("odds", {}).items():
            if (o.get("betTypeID") != "ou" or o.get("sideID") != "over" or o.get("periodID") != "game"
                    or o.get("started")):
                continue
            stat = STAT_MAP.get(o.get("statID"))
            pid = o.get("playerID")
            if not stat or not pid or not o.get("fairOddsAvailable"):
                continue
            try:
                line, p = float(o["fairOverUnder"]), _american_to_prob(o["fairOdds"])
            except (KeyError, TypeError, ValueError):
                continue
            books = o.get("byBookmaker", {})
            pl = players.get(pid, {})
            rows.append({"event": ev["eventID"], "tip": ev["status"]["startsAt"],
                         "home": teams["home"], "away": teams["away"],
                         "team": by_id.get(pl.get("teamID")), "name": pl.get("name", pid),
                         "sgo_player": pid, "stat": stat, "line": line, "p_over": round(p, 4),
                         "book_line": o.get("bookOverUnder"), "n_books": len(books),
                         "mean": implied_mean(line, p, SD_COEF[stat])})
    return pd.DataFrame(rows)


def month_objects(date):
    """Objects (games returned) used so far this month, counted from the saved pulls."""
    n = 0
    for f in LIVE.glob(f"{date:%Y-%m}-*/props_[0-9]*.csv"):
        try:
            n += pd.read_csv(f, usecols=["event"])["event"].nunique()
        except Exception:
            pass
    return n


def _groups(tips):
    """[(first tip, last tip)] per tip group, ET."""
    out = []
    for t in sorted(pd.to_datetime(pd.Series(list(tips)).dropna(), utc=True).dt.tz_convert(ET)):
        if out and (t - out[-1][0]).total_seconds() <= GROUP_GAP_MIN * 60:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


def _due(folder, date, now, tips):
    """(due?, pull only games starting before this time or None for all of tonight's)."""
    if date != now.date():
        return False, None
    files = sorted(folder.glob("props_[0-9]*.csv"))
    last = None
    if files:
        hhmm = files[-1].stem[-4:]
        last = pd.Timestamp(dt.datetime.combine(date, dt.time(int(hhmm[:2]), int(hhmm[2:])), ET))
    now = pd.Timestamp(now)
    tight = month_objects(date) >= MONTH_SOFT_CAP
    near = (40,) if tight else NEAR_TIP_MIN
    groups = _groups(tips) if tips is not None and len(tips) else []
    for first, lastt in groups:                 # next group not yet tipped
        if first <= now:
            continue
        opened = [first - pd.Timedelta(minutes=m) for m in near if first - pd.Timedelta(minutes=m) <= now]
        if opened and (last is None or last < max(opened)):
            return True, (lastt + pd.Timedelta(minutes=1)).to_pydatetime()
        break
    if tight or now.hour < FIRST_PULL_HOUR:
        return False, None
    if groups and now >= groups[-1][0] - pd.Timedelta(minutes=max(near)):
        return False, None                      # last group's near-tip pulls take over
    # (weekend/holiday day games: noon/4 PM still pull every game not yet tipped for the later groups)
    marks = [pd.Timestamp(dt.datetime.combine(date, dt.time(h), ET)) for h in MIDDAY_HOURS]
    opened = [m for m in marks if m <= now]
    return (bool(opened) and (last is None or last < max(opened))), None


def pull(date=None, force=False, tips=None):
    """Tonight's props (one row per player x stat), pulled only when due; saved under cache/live/<date>/."""
    now = dt.datetime.now(ET)
    date = date or now.date()
    folder = LIVE / f"{date:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    due, until = (True, None) if force else _due(folder, date, now, tips)
    if not due:
        return saved(date)[0]
    events = fetch(date, until)
    stamp = f"{now:%H%M}"
    with gzip.open(folder / f"props_raw_{stamp}.json.gz", "wt") as f:
        json.dump(events, f)
    df = tidy(events)
    if df.empty:                          # nothing left to pull (e.g. every game already tipped)
        return saved(date)[0]
    df.to_csv(folder / f"props_{stamp}.csv", index=False)
    return df


def saved(date, before=None):
    """All of a date's pulls combined, latest line per player x stat (games drop out of the
    feed once they tip, so the last pull alone misses early games). Optionally only pulls before HHMM."""
    files = sorted((LIVE / f"{date:%Y-%m-%d}").glob("props_[0-9]*.csv"))
    if before:
        files = [f for f in files if f.stem[-4:] < before] or files[:1]
    if not files:
        return pd.DataFrame(), None
    files = [f for f in files if f.stat().st_size > 10]          # skip empty pulls
    if not files:
        return pd.DataFrame(), None
    df = pd.concat([pd.read_csv(f, dtype={"pulled": str}).assign(pulled=f.stem[-4:]) for f in files])
    # each player's line from the last pull BEFORE his own game tipped
    tip_hhmm = pd.to_datetime(df["tip"], utc=True).dt.tz_convert(ET).dt.strftime("%H%M")
    df = df[df["pulled"] < tip_hhmm]
    df = df.sort_values("pulled").drop_duplicates(["sgo_player", "stat"], keep="last")
    return df, files[-1].stem[-4:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = dt.date.fromisoformat(a.date) if a.date else None
    df = pull(d, a.force)
    if df.empty:
        print("no props found")
    else:
        print(f"{df['event'].nunique()} games, {df['sgo_player'].nunique()} players, {len(df)} player-stat lines")
        print(df.groupby("stat").size().to_string())


def attach(df, date, before=None):
    """Add prop_<stat> (implied averages) and prop_line_<stat> columns to a table of our players."""
    from names import Matcher
    p, stamp = saved(date, before)
    if p.empty:
        return df, None
    mt = Matcher(zip(df["player_id"], df["name"], df["team"]))
    p = p.assign(player_id=[mt.match(n, t) for n, t in zip(p["name"], p["team"])]).dropna(subset=["player_id"])
    df = df.copy()
    for stat, g in p.groupby("stat"):
        g = g.drop_duplicates("player_id").set_index("player_id")
        df[f"prop_{stat}"] = df["player_id"].map(g["mean"])
        df[f"prop_line_{stat}"] = df["player_id"].map(g["line"])
    return df, stamp


def blend_dk(df, w, stats=("pts", "reb", "ast", "fg3m"), ours="", site="DK"):
    """Our DK points with each stat moved w of the way toward the prop's implied average
    (only where a prop exists). Double-double bonus left as projected."""
    from config import SCORING
    fp = df[f"fp_{site}"].copy()
    for s in stats:
        c = f"prop_{s}"
        if c in df.columns:
            d = (df[c] - df[f"{ours}{s}"]).fillna(0)
            fp += w * SCORING[site][s] * d
    return fp
