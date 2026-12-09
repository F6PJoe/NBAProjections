"""One scheduled run (cron-job.org triggers the GitHub workflow every 15 minutes; also fine by hand).

  python cloud_run.py              # run if one is due (and stay for the near-tip timer)
  python cloud_run.py --force      # one run now regardless
  python cloud_run.py --plan DATE  # print the day's run schedule from ESPN tip times (no runs)

Schedule, counted from the NEXT game still to tip:
  - no games today, or every game has tipped  -> skip
  - 3+ hours away                             -> about once an hour
  - 1-3 hours away                            -> about every 30 minutes
  - inside the last hour                      -> NEAR-TIP TIMER: this job stays running and starts its
    own runs at T-45, T-30, T-20, T-15, T-10, T-6 and T-3 for every tip time (each run takes about a
    minute, so the last one is on the sheet 1-2 minutes before tip). It keeps going while another tip
    is under an hour away, then exits; the 15-minute triggers take over again.
Every run: refresh the news sheet and save new items, project, push the Google Sheet, and (in the
cloud) save results to the data repo right away. The workflow's concurrency group means a trigger
that fires while the timer is running just waits, then skips ("last run 2 min ago").
Raw input files are trimmed to the newest of each kind so the data repo stays small.
"""
import argparse
import datetime as dt
import os
import re
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import requests

import live
from config import LIVE, OUTPUT

ET = ZoneInfo("America/New_York")
HOURLY_UNTIL_H = 3          # more than this many hours before the next tip: hourly
HOURLY_EVERY_MIN = 55
HALF_EVERY_MIN = 25         # 1-3 hours before: every ~30 min
TIMER_WINDOW_MIN = 60       # last hour before a tip: the timer takes over
TIMER_OFFSETS = (45, 30, 20, 15, 10, 6, 3)   # run START times, minutes before each tip
MIN_GAP_MIN = 3             # runs closer together than this are merged
DEDUPE_MIN = 2
KEEP_ALL = re.compile(r"^(props_\d{4}\.csv|lines\.csv)$")


def todays_tips(date):
    r = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
                     params={"dates": f"{date:%Y%m%d}"}, timeout=45)
    r.raise_for_status()
    return live.parse_scoreboard(r.json())


def tip_times(g):
    if g is None or g.empty or "tip" not in g:     # no games (e.g. NBA Cup off days): nothing to schedule
        return []
    return sorted({t.astimezone(ET) for t in g["tip"].dropna()})


def minutes_since_last_run(date, now):
    files = sorted((OUTPUT / f"{date:%Y-%m-%d}").glob("projections_all_*.csv"))
    if not files:
        return None
    hhmm = files[-1].stem[-4:]
    last = dt.datetime.combine(date, dt.time(int(hhmm[:2]), int(hhmm[2:])), ET)
    return (now - last).total_seconds() / 60


def timer_runs(tips, now):
    """Start times for the near-tip timer: offsets before every tip still ahead, merged when close."""
    times = sorted({t - dt.timedelta(minutes=m) for t in tips if t > now for m in TIMER_OFFSETS})
    out = []
    for t in times:
        if out and (t - out[-1]).total_seconds() < MIN_GAP_MIN * 60:
            # keep the later one (closer to the tip it serves)
            out[-1] = t
        else:
            out.append(t)
    return out


def decide(tips, now, since):
    """'skip' | 'run' | 'timer', plus a reason."""
    ahead = [t for t in tips if t > now]
    if not tips:
        return "skip", "no NBA games today"
    if not ahead:
        return "skip", f"every game has tipped (last tip {tips[-1]:%I:%M %p})"
    nxt = ahead[0]
    mins = (nxt - now).total_seconds() / 60
    if mins <= TIMER_WINDOW_MIN:
        return "timer", f"next tip {nxt:%I:%M %p} in {mins:.0f} min: near-tip timer"
    every = HOURLY_EVERY_MIN if mins > HOURLY_UNTIL_H * 60 else HALF_EVERY_MIN
    if since is not None and since < every:
        return "skip", f"last run {since:.0f} min ago (next tip {nxt:%I:%M %p}, running every ~{every + 5} min)"
    return "run", f"{len(tips)} tip times, next {nxt:%I:%M %p} ET"


def prune(date):
    """Keep only the newest raw file of each kind for today (raw inputs are ~2.5 MB a run)."""
    folder = LIVE / f"{date:%Y-%m-%d}"
    if not folder.exists():
        return
    groups = {}
    for f in folder.rglob("*"):
        if not f.is_file() or KEEP_ALL.match(f.name):
            continue
        kind = (f.parent, re.sub(r"_\d{4}(\.json(\.gz)?|\.csv|\.pdf)$", "", f.name))
        groups.setdefault(kind, []).append(f)
    for files in groups.values():
        for f in sorted(files)[:-1]:
            f.unlink()


def save_news(force=False):
    """Joe's player-news sheet (rolling 24h) -> saved for testing; not a model input yet.
    force=True first refreshes the sheet from Sleeper (news_feed_pull) so a run sees the latest."""
    try:
        import newsfeed, publish_sheet
        if not publish_sheet.has_key():
            return
        stamp = newsfeed.FOLDER / ".last_pull"
        if not force and stamp.exists():   # file times reset on each cloud checkout: read the saved time
            last = dt.datetime.fromisoformat(stamp.read_text().strip())
            if (dt.datetime.now(ET) - last).total_seconds() < 50 * 60:
                return
        if force:
            import news_feed_pull
            news_feed_pull.write_sheet(news_feed_pull.collect())
        n = newsfeed.pull()
        newsfeed.FOLDER.mkdir(parents=True, exist_ok=True)
        stamp.write_text(dt.datetime.now(ET).isoformat())
        print(f"  newsfeed: {n} new items saved")
    except Exception as e:                 # never let it break a run
        print(f"  newsfeed: failed - {e}")


def save_to_data_repo(label):
    """In the cloud, commit + push the data repo after each timer run (the workflow's last step
    catches anything left). Skipped locally."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    store = os.environ.get("NBA_DATA_DIR", "store")
    git = lambda *a: subprocess.run(["git", "-C", store, *a], capture_output=True, text=True)
    git("config", "user.name", "nba-projections-bot")
    git("config", "user.email", "actions@users.noreply.github.com")
    git("add", "-A")
    if git("diff", "--cached", "--quiet").returncode == 0:
        return
    git("commit", "-q", "-m", f"run {label}")
    for _ in range(3):
        if git("push", "-q").returncode == 0:
            return
        git("pull", "-q", "--rebase")
    print("  data repo: push failed (the workflow's final step will retry)")


def one_run(now, news=True):
    if news:
        save_news(force=True)
    import project
    project.main(now.date())
    prune(now.date())
    try:                                   # Joe's projections Google Sheet (needs the service-account key)
        import publish_sheet
        if publish_sheet.has_key():
            publish_sheet.publish_proj()
        else:
            print("  sheet: skipped (no Google key)")
    except Exception as e:                 # never let the sheet break a run
        print(f"  sheet: failed - {e}")
    save_to_data_repo(f"{dt.datetime.now(ET):%Y-%m-%d %H:%M} ET")


def run_timer(date, tips):
    """Stay alive through the near-tip window, starting runs on schedule."""
    done = set()                           # slots already run (a run can end inside its own slot's grace)
    while True:
        now = dt.datetime.now(ET)
        ahead = [t for t in tips if t > now]
        if not ahead or (ahead[0] - now).total_seconds() / 60 > TIMER_WINDOW_MIN:
            print(f"{now:%I:%M %p}: timer done ({'no more tips' if not ahead else f'next tip {ahead[0]:%I:%M %p} is over an hour away'})")
            return
        upcoming = [t for t in timer_runs(tips, now) if t > now - dt.timedelta(seconds=30) and t not in done]
        since = minutes_since_last_run(date, now)
        stale = since is None or since >= 15
        if stale and (not upcoming or upcoming[0] > now + dt.timedelta(minutes=8)):
            start = now                    # nothing recent and the next slot isn't close: go now
        elif upcoming and upcoming[0] < ahead[0]:
            start = upcoming[0]
            done.add(start)
        else:
            start = ahead[0]               # no slot left before this tip: wait for it, then re-plan
        wait = (start - dt.datetime.now(ET)).total_seconds()
        if wait > 0:
            print(f"  timer: next run {start:%I:%M:%S %p} (tip {ahead[0]:%I:%M %p})")
            time.sleep(wait)
        if dt.datetime.now(ET) >= ahead[0]:
            continue                       # that tip passed while waiting: re-plan
        t0 = time.time()
        print(f"{dt.datetime.now(ET):%I:%M:%S %p} ET: TIMER RUN (tip {ahead[0]:%I:%M %p})")
        try:
            one_run(dt.datetime.now(ET))
        except Exception as e:             # one bad run shouldn't end the window
            print(f"  run failed - {e}")
        print(f"  ({time.time() - t0:.0f}s)")


def plan(date):
    """Print the run schedule a day would get (no runs): 15-minute triggers at :10/:25/:40/:55
    from 9 AM, plus the near-tip timer windows."""
    tips = tip_times(todays_tips(date))
    print("tips:", ", ".join(f"{t:%I:%M %p}" for t in tips) or "none")
    if not tips:
        return
    t, last, runs = dt.datetime.combine(date, dt.time(9, 10), ET), None, []
    while t < tips[-1]:
        since = None if last is None else (t - last).total_seconds() / 60
        what, _ = decide(tips, t, since)
        if what == "run":
            runs.append((t, "run")); last = t
        elif what == "timer":              # the timer job: its own runs until no tip is within the hour
            now = t
            if since is None or since >= 15:
                slots = timer_runs(tips, now)
                if not slots or slots[0] > now + dt.timedelta(minutes=8):
                    runs.append((now, "timer")); last = now
            while True:
                ahead = [x for x in tips if x > now]
                if not ahead or (ahead[0] - now).total_seconds() / 60 > TIMER_WINDOW_MIN:
                    break
                nxt = next((r for r in timer_runs(tips, now) if r > now), None)
                if nxt is None or nxt >= ahead[0] + dt.timedelta(minutes=1):
                    now = ahead[0] + dt.timedelta(seconds=1)
                    continue
                runs.append((nxt, "timer")); last = now = nxt
            t = now.replace(second=0)      # timer ended: back to the 15-minute triggers
            t = t + dt.timedelta(minutes=(10 - t.minute % 15) % 15 or 15)
            continue
        t += dt.timedelta(minutes=15)
    print(f"{len(runs)} runs:")
    for r, k in runs:
        nxt = next(x for x in tips if x > r)
        print(f"  {r:%I:%M %p}  {k:5s}  ({(nxt - r).total_seconds() / 60:.0f} min before {nxt:%I:%M %p})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--plan", metavar="YYYY-MM-DD")
    a = ap.parse_args()
    if a.plan:
        plan(dt.date.fromisoformat(a.plan))
        return 0
    now = dt.datetime.now(ET)
    if a.force:
        print(f"{now:%Y-%m-%d %I:%M %p} ET: RUN (forced)")
        one_run(now)
        return 0
    tips = tip_times(todays_tips(now.date()))
    what, why = decide(tips, now, minutes_since_last_run(now.date(), now))
    print(f"{now:%Y-%m-%d %I:%M %p} ET: {what.upper()} - {why}")
    if what == "skip":
        save_news()                        # still keep the news saved (hourly) on quiet triggers
        return 0
    if what == "run":
        one_run(now)
        return 0
    run_timer(now.date(), tips)
    return 0


if __name__ == "__main__":
    sys.exit(main())
