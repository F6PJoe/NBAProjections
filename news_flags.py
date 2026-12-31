"""News notes, SILENT TEST (Joe OK 2026-12-31): two kinds of note about a player HIMSELF in the 24 h before tip.
  restriction   minutes restriction / being eased back   -> 8% off (21 past cases: played 3 min under us)
  wont_play     "not expected to play" but not listed out -> 0
project.py saves the flagged players to output/<date>/newsflags_<HHMM>.csv after its own files are written;
grade.py compares them. The published projections never change. Rules are frozen for the test."""
import re
import unicodedata

import pandas as pd

RESTRICT_CUT = 0.08
RESTRICT = re.compile(r"minutes? (?:restriction|limit|cap)\b|(?:limited|capped|restricted) to (?:about |around |roughly )?\d+"
                      r"|playing time (?:will|could|may|might) be (?:limited|monitored|capped)|on (?:a )?restriction"
                      r"|(?:be|being|is|likely) eased (?:back|in)|ramp(?:ing)?[- ]up", re.I)
NEGATED = re.compile(r"\b(?:no|not|won't|without|isn't|lifted|removed|free of|no longer|previously|initially|was on|were on|off his)\b", re.I)
WONT = re.compile(r"not expected to play|won't play|will not play|unlikely to play|emergency (?:situation|only)|only (?:in|be used in) an emergency", re.I)
BACK_ON = re.compile(r"available|cleared|good to go|green light|will play|starting|drawing start|off injury report", re.I)
SENTENCE = re.compile(r"(?<=[a-z0-9)])\.\s+|\n+|\r+|»")
SUFFIX = {"jr", "sr", "ii", "iii", "iv"}


def _words(x):
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", x).split()


def _key(x):
    return " ".join(w for w in _words(x) if w not in SUFFIX)


def flags(players, news, now, everyone=None):
    """players: player_id, name, team, tip (everyone available); everyone: the same plus players ruled out, so
    "Hartenstein won't play, so Mara will start" isn't read as Mara. now: naive Eastern time; later items are ignored."""
    p = players.dropna(subset=["name", "team", "tip"])
    if p.empty or news.empty:
        return pd.DataFrame(columns=["player_id", "flag", "posted_et", "note"])
    tip = pd.to_datetime(p["tip"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    mates = {t: {_key(n).split()[-1] for n in g} for t, g in p.groupby("team")["name"]}
    full = p if everyone is None else everyone.dropna(subset=["name", "team"])
    squad = {t: {_key(n).split()[-1] for n in g} for t, g in full.groupby("team")["name"]}
    news = news[(news["posted_et"] <= now) & (news["posted_et"] >= tip.min() - pd.Timedelta(hours=24))]
    items = dict(list(news.assign(k=news["player"].map(_key)).sort_values("posted_et").groupby("k")))
    rows = []
    for pid, name, team, t in zip(p["player_id"], p["name"], p["team"], tip):
        q = items.get(_key(name))
        if q is None:
            continue
        me, flag = {_key(name).split()[-1]}, None
        for a in q[(q["posted_et"] < t) & (q["posted_et"] >= t - pd.Timedelta(hours=24))].itertuples():
            if flag and flag[0] == "wont_play" and BACK_ON.search(str(a.headline)):
                flag = None                                    # a later note says he's in
            for z in SENTENCE.split(f"{a.headline}. {a.text}"):
                w = set(_words(z)) - me
                if w & mates[team]:                            # the sentence is (also) about a teammate
                    continue
                if WONT.search(z) and not w & squad[team] and not re.search(r"\bif\b|\brole\b", z, re.I):
                    flag = ("wont_play", a.posted_et, z.strip())
                elif RESTRICT.search(z) and not NEGATED.search(z) and not (flag and flag[0] == "wont_play"):
                    flag = ("restriction", a.posted_et, z.strip())
        if flag:
            rows.append((pid, *flag))
    return pd.DataFrame(rows, columns=["player_id", "flag", "posted_et", "note"])


def shadow(allp, now):
    """Flagged players with their published numbers and what the news version would say. allp is not touched."""
    import newsfeed
    a = allp[(allp["Status"].fillna("") != "OUT") & (allp["proj_min"] > 0)]
    f = flags(a, newsfeed.load(), now, everyone=allp)
    out = f.merge(a[["player_id", "name", "team", "tip", "proj_min", "fp_DK", "fp_FD"]], on="player_id")
    k = out["flag"].map({"wont_play": 0.0, "restriction": 1 - RESTRICT_CUT})
    for new, old in (("news_min", "proj_min"), ("news_DK", "fp_DK"), ("news_FD", "fp_FD")):
        out[new] = (out[old] * k).astype(float).round(3)
    return out
