"""Player news from Joe's "NBA Player News" Google Sheet -> CACHE/newsfeed/newsfeed_YYYY-MM.csv (TEST ONLY).

The sheet shows roughly the last day of items (Posted (ET), Player, Team, Headline & text, Status / tag);
each cloud run saves anything new, so nothing is lost when old rows drop off. Not a model input yet:
after 3-4 weeks we test whether it would have fixed our bench-minute misses (like research/test_bluesky.py).

  python newsfeed.py        # pull now and show what's saved
"""
import os

import pandas as pd

from config import CACHE

SHEET_ID = os.environ.get("NEWS_SHEET_ID", "1cqtSohBdeAVnilOHVdPyX1NbUBmTByIZ0_pluVVHGls")
FOLDER = CACHE / "newsfeed"
COLS = ["posted_et", "player", "team", "headline", "text", "status", "seen_utc"]


def fetch():
    import publish_sheet
    ws = publish_sheet.client().open_by_key(SHEET_ID).get_worksheet(0)
    v = ws.get_all_values()
    if len(v) < 2:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(v[1:], columns=[c.strip() for c in v[0]])
    body = df["Headline & text"].fillna("")
    out = pd.DataFrame({
        "posted_et": pd.to_datetime(df["Posted (ET)"], format="mixed", errors="coerce"),
        "player": df["Player"].str.strip(), "team": df["Team"].str.strip(),
        "headline": body.str.split("\n", n=1).str[0].str.strip(),
        "text": body.str.split("\n", n=1).str[1].fillna("").str.strip(),
        "status": df.get("Status / tag", "").fillna("").str.replace(r"^Status:\s*", "", regex=True),
        "seen_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"),
    })
    return out.dropna(subset=["posted_et"])


def pull():
    """Append new items; returns how many were new."""
    new = fetch()
    if new.empty:
        return 0
    FOLDER.mkdir(parents=True, exist_ok=True)
    n = 0
    for month, part in new.groupby(new["posted_et"].dt.strftime("%Y-%m")):
        f = FOLDER / f"newsfeed_{month}.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=COLS)
        old["posted_et"] = pd.to_datetime(old["posted_et"])
        key = lambda d: d["posted_et"].astype(str) + "|" + d["player"].astype(str) + "|" + d["headline"].astype(str)
        add = part[~key(part).isin(set(key(old)))]
        if len(add):
            pd.concat([old, add]).sort_values("posted_et").to_csv(f, index=False)
            n += len(add)
    return n


def load():
    files = sorted(FOLDER.glob("newsfeed_*.csv"))
    if not files:
        return pd.DataFrame(columns=COLS)
    df = pd.concat([pd.read_csv(f) for f in files])
    df["posted_et"] = pd.to_datetime(df["posted_et"])
    return df


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    n = pull()
    df = load()
    print(f"{n} new items; {len(df)} saved, {df['posted_et'].min()} -> {df['posted_et'].max()}" if len(df) else "nothing saved")
