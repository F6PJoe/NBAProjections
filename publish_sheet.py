"""Push output/latest/ site tables into the Google Sheet that feeds wpDataTables.

Same layout the BlueCollar R script writes (Player, Proj, Salary, Value, Pos, Team, Opp)
plus the "NBA Update Time" stamp, so the site tables keep working unchanged.

  python publish_sheet.py            # writes to the TEST tabs ("... (new)")
  python publish_sheet.py --live     # writes to the tabs the site reads
  python publish_sheet.py --proj     # Joe's projections sheet (PROJ_SHEET_ID): DK / FD / Yahoo tabs, every run

Google login: a service-account key, from either
  env GCP_SHEETS_KEY_B64  (base64 of the key JSON - what the R script / GitHub use), or
  env GCP_SHEETS_KEY_PATH (path to the key JSON file).
The sheet must be shared with the service account's e-mail.
"""
import argparse
import base64
import datetime as dt
import json
import os
from zoneinfo import ZoneInfo

import gspread
import pandas as pd

from config import OUTPUT

SHEET_ID = "1dWsEg3HLa9KY1YES31P1Mam0vLFK9zrR91rOsDSKsA8"
TABS = {"DK": "DK NBA DFS", "FD": "FD NBA DFS", "Yahoo": "Yahoo NBA DFS"}
TIME_TAB = "NBA Update Time"
PROJ_SHEET_ID = os.environ.get("PROJ_SHEET_ID", "1n-TX4rcUubQ8TKWR5y5v1cs1KHKCc25l5y5idjaBH7M")   # 2026-11-28 (Joe)
PROJ_COLS = ["Player", "Pos", "Team", "Opp", "Salary", "Proj", "Value", "Min", "Status", "Slate"]
COLS = ["Player", "Proj", "Salary", "Value", "Pos", "Team", "Opp"]
ET = ZoneInfo("America/New_York")


def client():
    b64 = os.environ.get("GCP_SHEETS_KEY_B64")
    if b64:
        return gspread.service_account_from_dict(json.loads(base64.b64decode(b64)))
    path = os.environ.get("GCP_SHEETS_KEY_PATH")
    if path:
        return gspread.service_account(filename=path)
    raise SystemExit("No Google key: set GCP_SHEETS_KEY_B64 or GCP_SHEETS_KEY_PATH")


def write_tab(sh, title, df):
    try:
        ws = sh.worksheet(title)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=title, rows=max(len(df) + 10, 100), cols=len(df.columns) + 2)
    ws.clear()
    values = [list(df.columns)] + df.astype(object).where(df.notna(), "").values.tolist()
    ws.update(values, "A1")


def main(live=False, min_proj=5.0):
    sh = client().open_by_key(SHEET_ID)
    latest = OUTPUT / "latest"
    for site, tab in TABS.items():
        f = latest / f"{site}.csv"
        if not f.exists():
            print(f"  {site}: no file, skipped")
            continue
        df = pd.read_csv(f)
        df = df[df["Proj"] >= min_proj][COLS]
        name = tab if live else f"{tab} (new)"
        write_tab(sh, name, df)
        print(f"  {site}: {len(df)} rows -> '{name}'")
    now = dt.datetime.now(ET)
    if live:
        ws = sh.worksheet(TIME_TAB)
        ws.update([[now.strftime("%B %d, %Y"), now.strftime("%I:%M %p ET")]], "A2:B2")
        print(f"  stamped {TIME_TAB}")


def has_key():
    return bool(os.environ.get("GCP_SHEETS_KEY_B64") or os.environ.get("GCP_SHEETS_KEY_PATH"))


def publish_proj():
    """Our own projections only (no outside sites' numbers, no prop lines) -> PROJ_SHEET_ID."""
    sh = client().open_by_key(PROJ_SHEET_ID)
    latest = OUTPUT / "latest"
    now = dt.datetime.now(ET)
    for site in ("DK", "FD", "Yahoo"):
        f = latest / f"{site}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df = df[[c for c in PROJ_COLS if c in df.columns]].sort_values("Proj", ascending=False)
        write_tab(sh, site, df)
        print(f"  sheet {site}: {len(df)} rows")
    f = latest / "projections_all.csv"
    if f.exists():                         # full stat lines - whitelisted columns only (no outside sites, no prop lines)
        a = pd.read_csv(f)
        a = a[a["proj_min"] > 0].sort_values("fp_DK", ascending=False)
        st = pd.DataFrame({
            "Player": a["name"], "Team": a["team"], "Opp": a["opp"], "Status": a["Status"].fillna(""),
            "Starter": a["starter_tonight"].map({True: "Y", False: "", "True": "Y", "False": ""}).fillna(""),
            "Tip (ET)": pd.to_datetime(a["tip"], utc=True).dt.tz_convert(ET).dt.strftime("%I:%M %p"),
            "Min": a["proj_min"].round(1), "PTS": a["pts"].round(1), "REB": a["reb"].round(1),
            "AST": a["ast"].round(1), "STL": a["stl"].round(1), "BLK": a["blk"].round(1),
            "TOV": a["tov"].round(1), "3PM": a["fg3m"].round(1),
            "DD%": (a["p_dd"] * 100).round(0), "TD%": (a["p_td"] * 100).round(0),
            "DK": a["fp_DK"].round(2), "FD": a["fp_FD"].round(2), "Yahoo": a["fp_Yahoo"].round(2)})
        write_tab(sh, "Stats", st)
        print(f"  sheet Stats: {len(st)} rows")
        mo = st.copy()                     # same players, before the props blend (model's own numbers)
        for col, src in (("PTS", "pts"), ("REB", "reb"), ("AST", "ast"), ("3PM", "fg3m"),
                         ("DK", "fp_DK"), ("FD", "fp_FD"), ("Yahoo", "fp_Yahoo")):
            m = f"model_{src}"
            if m in a:
                mo[col] = a[m].fillna(a[src]).round(2 if col in ("DK", "FD", "Yahoo") else 1).values
        write_tab(sh, "Stats (model only)", mo.sort_values("DK", ascending=False))
        print(f"  sheet Stats (model only): {len(mo)} rows")
    write_tab(sh, "Updated", pd.DataFrame({"Updated (ET)": [now.strftime("%Y-%m-%d %I:%M %p")]}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--proj", action="store_true")
    a = ap.parse_args()
    publish_proj() if a.proj else main(a.live)
