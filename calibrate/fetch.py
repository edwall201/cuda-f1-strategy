"""Downloads the timing data of every Grand Prix since 2023 into calibrate/cache/, which git ignores.

    python calibrate/fetch.py                      every race
    python calibrate/fetch.py 2024_spain 2025_*    only the races that match

OpenF1 has the laps, stints, pit stops, race control messages and results. It also has the laps and stints of the
practice sessions before the race, the stints of qualifying, and those of a sprint with its laps and pit stops. All of these
use up tyres. Jolpica has the starting grid and the official time of lap 1, which includes the getaway, and it fills the gaps
when OpenF1 misses many laps of a race. Each response is stored as it came, in a file of its own, and a file that exists is
not downloaded again, so an interrupted run can simply be started again.
"""

import argparse
import concurrent.futures
import datetime
import fnmatch
import json
import pathlib
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request

CACHE = pathlib.Path(__file__).resolve().parent / "cache"
YEARS = range(2023, 2027)
OPENF1 = "https://api.openf1.org/v1"
JOLPICA = "https://api.jolpi.ca/ergast/f1"
OPENF1_TABLES = ["drivers", "laps", "stints", "pit", "race_control", "session_result"]
PRACTICE = ("Practice 1", "Practice 2", "Practice 3")


class Host:
    """Spaces the requests to one server, and waits when it says that they come too fast."""

    def __init__(self, interval):
        self.interval = interval
        self.next_slot = 0.0
        self.lock = threading.Lock()

    def wait_for_slot(self):
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        time.sleep(max(0.0, slot - now))

    def back_off(self, seconds):
        with self.lock:
            self.next_slot = max(self.next_slot, time.monotonic() + seconds)

    def get(self, url):
        for attempt in range(8):
            self.wait_for_slot()
            request = urllib.request.Request(url, headers={"User-Agent": "race-data-client/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return []  # OpenF1's answer when a table has no rows for the session
                if error.code != 429 and error.code < 500:
                    raise
                self.back_off(float(error.headers.get("Retry-After") or 5 * (attempt + 1)))
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
                self.back_off(2 * (attempt + 1))
        raise RuntimeError(f"gave up on {url}")


HOSTS = {OPENF1: Host(0.35), JOLPICA: Host(0.5)}


def is_empty(data):
    return not data or (isinstance(data, dict) and not data["MRData"]["RaceTable"]["Races"])


def fetch(base, path, target, may_be_empty=False):
    """Returns the JSON at base/path, from target if it has been downloaded before."""
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    data = HOSTS[base].get(f"{base}/{path}")
    if is_empty(data) and not may_be_empty:  # kept, it would never be asked for again
        raise RuntimeError(f"nothing there yet: {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    partial.write_text(json.dumps(data), encoding="utf-8")
    partial.replace(target)
    return data


def slug(text):
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_text.lower()).strip("_")


def calendar():
    """The races held so far: {name: {session_key, before, practice, year, round, title}}, in order of date."""
    today = datetime.datetime.now(datetime.timezone.utc)
    races = {}
    for year in YEARS:
        # The current year's calendar still changes, so it is downloaded each time.
        folder = CACHE / "calendar"
        if year == today.year:
            for old in folder.glob(f"{year}_*.json"):
                old.unlink()
        sessions = fetch(OPENF1, f"sessions?year={year}", folder / f"{year}_sessions.json")
        rounds = fetch(JOLPICA, f"{year}.json?limit=100", folder / f"{year}_jolpica.json")
        rounds = rounds["MRData"]["RaceTable"]["Races"]
        planned = [s for s in sessions if s["session_name"] == "Race" and not s.get("is_cancelled")]
        held = [s for s in planned if datetime.datetime.fromisoformat(s["date_end"]) < today]
        countries = [s["country_name"] for s in planned]  # all of the year's, so that a race keeps its name
        for s in sorted(held, key=lambda s: s["date_start"]):
            day = datetime.date.fromisoformat(s["date_start"][:10])
            # Las Vegas is raced on Saturday night, which is Sunday in UTC: allow a day of difference.
            match = [r for r in rounds if abs((datetime.date.fromisoformat(r["date"]) - day).days) <= 1]
            if len(match) != 1:
                print(f"no Jolpica round for {year} {s['circuit_short_name']} ({day})", file=sys.stderr)
                continue
            # A country with several races in the year needs the circuit's name to tell them apart.
            place = s["country_name"] if countries.count(s["country_name"]) == 1 else s["circuit_short_name"]
            before = sorted((p for p in sessions if p["meeting_key"] == s["meeting_key"] and not p.get("is_cancelled")
                             and p["date_start"] < s["date_start"]), key=lambda p: p["date_start"])
            practice = [p["session_key"] for p in before if p["session_name"] in PRACTICE]
            races[f"{year}_{slug(place)}"] = {
                "session_key": s["session_key"], "before": [p["session_key"] for p in before], "practice": practice,
                "sprint": next((p["session_key"] for p in before if p["session_name"] == "Sprint"), None),
                "year": year, "round": int(match[0]["round"]),
                "title": match[0]["raceName"], "circuit": s["circuit_short_name"], "date": s["date_start"][:10]}
    return races


def of_sessions(keys):
    return "&".join(f"session_key={key}" for key in keys)


def download(name, race):
    folder = CACHE / name
    # The pit table is empty for the first races of 2023.
    openf1 = {table: fetch(OPENF1, f"{table}?session_key={race['session_key']}", folder / f"{table}.json", table == "pit")
              for table in OPENF1_TABLES}
    # OpenF1 has the race's own stints by now, so an empty answer for the sessions before it is final.
    if race["practice"]:
        laps, stints = (fetch(OPENF1, f"{table}?{of_sessions(race['practice'])}", folder / f"practice_{table}.json", True)
                        for table in ("laps", "stints"))
        if {lap["session_key"] for lap in laps} - {stint["session_key"] for stint in stints}:
            print(f"{name}: OpenF1 does not have the tyres of all of its practice sessions, so more sets count as new")
    others = [key for key in race["before"] if key not in race["practice"]]
    if others:
        fetch(OPENF1, f"stints?{of_sessions(others)}", folder / "qualifying_stints.json", True)  # and of the sprint
    for table in ("laps", "pit") if race["sprint"] else ():
        fetch(OPENF1, f"{table}?session_key={race['sprint']}", folder / f"sprint_{table}.json", True)
    base = f"{race['year']}/{race['round']}"
    fetch(JOLPICA, f"{base}/results.json?limit=100", folder / "jolpica_results.json")
    fetch(JOLPICA, f"{base}/laps/1.json?limit=100", folder / "jolpica_lap1.json")
    driven = sum(r["number_of_laps"] or 0 for r in openf1["session_result"])
    timed = sum(lap["lap_duration"] is not None for lap in openf1["laps"])
    if timed < 0.98 * driven:
        for page in range(driven // 100 + 1):
            fetch(JOLPICA, f"{base}/laps.json?limit=100&offset={100 * page}", folder / f"jolpica_laps_{page:02}.json")
    (folder / "race.json").write_text(json.dumps(race), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("races", nargs="*", help="names or patterns, such as 2024_spain or 2025_*")
    parser.add_argument("--list", action="store_true", help="print the races and exit")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")  # a console on a code page without the letters of "São Paulo"

    races = calendar()
    if args.races:
        races = {n: r for n, r in races.items() if any(fnmatch.fnmatch(n, p) for p in args.races)}
        if not races:
            sys.exit("no race matches")
    if args.list:
        for name, race in races.items():
            print(f"{name:24} {race['date']}  {race['title']}")
        return

    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(download, n, r): n for n, r in races.items()}
        for done, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            error = job.exception()
            failed += error is not None
            print(f"[{done}/{len(jobs)}] {jobs[job]}" + (f": {error}" if error else ""), flush=True)
    if failed:
        sys.exit(f"{failed} races are incomplete: run again")


if __name__ == "__main__":
    main()
