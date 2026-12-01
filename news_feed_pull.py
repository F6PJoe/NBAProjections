#!/usr/bin/env python3
"""Sleeper NBA player news (last 24h) -> Google Sheet, for Joe's own research. Not a model input.

  python news_feed_pull.py            # rewrite the news sheet
  python news_feed_pull.py --dry-run  # save output/news_feed_pull_preview.csv instead

One row per news item: Posted (ET) | Player | Team | Headline & text | Status / tag.
Each run clears and rewrites the sheet, so it only ever holds the last 24 hours.
Players with recent news come from Sleeper's player list (news_updated); each one's items come
from api.sleeper.com/players/nba/<id>/news (undocumented, fetched with curl).
Items are written by RotoWire and FantasyPros (see the note on terms in news.py).
Google login: env GCP_SHEETS_KEY_B64 or GCP_SHEETS_KEY_PATH, same as publish_sheet.py.
"""
import base64, csv, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

SHEET_ID = "1cqtSohBdeAVnilOHVdPyX1NbUBmTByIZ0_pluVVHGls"
WORKSHEET_GID = 0
HOURS = 24
TZ = ZoneInfo("America/New_York")
HEADER = ["Posted (ET)", "Player", "Team", "Headline & text", "Status / tag"]

# Keyword tags pulled from the headline/text, checked in this order.
TAGS = [
    ("Out", r"\b(ruled out|will not play|won't play|out for|out \w+ weeks?|sidelined|will miss|is out)\b"),
    ("Doubtful", r"\bdoubtful\b"),
    ("Questionable", r"\b(questionable|iffy|game-time decision|gtd)\b"),
    ("Probable", r"\bprobable\b"),
    ("Cleared / Available", r"\b(will play|cleared|available|good to go|off (of )?(the )?injury report|return(s|ing)? (to action|from))\b"),
    ("Rest", r"\b(rest|load management)\b"),
    ("Starting", r"\b(start(s|ing)?|starting lineup|first unit|starting five|draw (another|the) start)\b"),
    ("Bench", r"\b(off the bench|bench role|move(d|s)? to the bench)\b"),
    ("Suspended", r"\bsuspen(ded|sion)\b"),
    ("Trade / Signing", r"\b(traded|trade|signs?|signed|waived|released|g league)\b"),
]

def curl_json(url):
    out = subprocess.run(["curl", "-sfL", "--max-time", "30", url],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"curl failed ({out.returncode}) for {url}")
    return json.loads(out.stdout)

def tags_for(text, injury_status):
    found = [name for name, pat in TAGS if re.search(pat, text, re.I)]
    if injury_status:
        found.insert(0, f"Status: {injury_status}")
    return ", ".join(found)

def collect():
    cutoff = (time.time() - HOURS * 3600) * 1000
    players = curl_json("https://api.sleeper.app/v1/players/nba")
    recent = [p for p in players.values()
              if p.get("team") and (p.get("news_updated") or 0) >= cutoff]

    def news(p):
        try:
            items = curl_json(f"https://api.sleeper.com/players/nba/{p['player_id']}/news?limit=15")
        except Exception as e:
            print(f"warn: {p.get('full_name')}: {e}", file=sys.stderr)
            return []
        return [(p, n) for n in items if (n.get("published") or 0) >= cutoff]

    with ThreadPoolExecutor(6) as ex:
        pairs = [x for lst in ex.map(news, recent) for x in lst]

    rows, seen = [], set()
    for p, n in sorted(pairs, key=lambda x: -x[1]["published"]):
        key = (n.get("source"), n.get("source_key"))
        if key in seen:
            continue
        seen.add(key)
        m = n.get("metadata") or {}
        title = (m.get("title") or "").strip()
        desc = (m.get("description") or "").strip()
        analysis = (m.get("analysis") or "").strip()
        source = (n.get("source") or "").replace("_", " ").title()
        body = title
        if desc: body += "\n" + desc
        if analysis: body += "\n» " + analysis
        if source: body += f"\n({source})"
        posted = datetime.fromtimestamp(n["published"] / 1000, TZ).strftime("%Y-%m-%d %I:%M %p")
        rows.append([posted, p.get("full_name", ""), p.get("team", ""), body,
                     tags_for(f"{title} {desc}", p.get("injury_status"))])
    print(f"{len(rows)} news items from {len(recent)} players in the last {HOURS}h", file=sys.stderr)
    return rows

def write_sheet(rows):
    import gspread
    b64 = os.environ.get("GCP_SHEETS_KEY_B64")
    path = os.environ.get("GCP_SHEETS_KEY_PATH")
    if b64:
        gc = gspread.service_account_from_dict(json.loads(base64.b64decode(b64)))
    elif path:
        gc = gspread.service_account(filename=path)
    else:
        raise SystemExit("No Google key: set GCP_SHEETS_KEY_B64 or GCP_SHEETS_KEY_PATH")
    ws = gc.open_by_key(SHEET_ID).get_worksheet_by_id(WORKSHEET_GID)
    ws.clear()
    ws.update(values=[HEADER] + rows, range_name="A1", value_input_option="USER_ENTERED")
    ws.freeze(rows=1)
    print(f"Wrote {len(rows)} rows to the sheet", file=sys.stderr)

if __name__ == "__main__":
    rows = collect()
    if "--dry-run" in sys.argv:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "news_feed_pull_preview.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows([HEADER] + rows)
        print(f"Saved preview to {out}", file=sys.stderr)
    else:
        write_sheet(rows)
