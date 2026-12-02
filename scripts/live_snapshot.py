"""Phase 3b snapshot job: at the 10:00 America/Chicago origin, save the model's day-ahead forecast for day D.

  uv run python scripts/live_snapshot.py --records live-record/records          # real run (needs EIA_API_KEY)
  uv run python scripts/live_snapshot.py --dry-run                              # cached data, writes nothing
A record is saved only if the Chicago time is in [09:15, 10:00) on D-1; any other run logs "outside window" and
writes nothing (a missed day has no record). Idempotent: if a record for this origin already exists, it does nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from energy_forecast import baselines, config, live  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="live-record/records", help="records directory (on the live-record branch)")
    ap.add_argument("--dry-run", action="store_true",
                    help="use data/processed instead of the EIA API, print the record, write nothing")
    ap.add_argument("--now", help="override the fetch time (ISO, UTC); for tests and dry runs")
    a = ap.parse_args()
    t0 = time.perf_counter()
    now = pd.Timestamp(a.now, tz="UTC") if a.now else pd.Timestamp.now(tz="UTC")
    records = Path(a.records)
    try:
        if a.dry_run:
            loader = live.load_history_processed
        else:
            target, _ = live.origin_for(now)
            if not live.in_window(now):
                print(f"outside window: {now.tz_convert(live.TZ):%Y-%m-%d %H:%M} Chicago is not in [09:15, 10:00) "
                      f"before the origin for target day {target}; nothing written")
                return 0
            if live.record_path(records, target).exists():
                print(f"record for target day {target} already exists: nothing to do")
                return 0
            live.require_eia_key()
            loader = lambda: live.refresh_history(now)  # noqa: E731
        res = live.run_snapshot(now, records, loader, live.fetch_live_weather, dry_run=a.dry_run)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001  messages may embed the request URL: scrub the key
        print(f"live_snapshot FAILED: {type(e).__name__}: {live.scrub(str(e))}", file=sys.stderr)
        return 1
    if res["status"] == "outside window":
        print(f"outside window: {now.tz_convert(live.TZ):%Y-%m-%d %H:%M} Chicago is not in [09:15, 10:00) before the "
              f"origin for target day {res['target_day']}; nothing written")
    elif res["status"] == "exists":
        print(f"record for target day {res['target_day']} already exists: nothing to do")
    elif res["status"] == "dry-run":
        out = config.ROOT / "private" / "live_dryrun_record.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(res["record"], indent=1), encoding="utf-8")
        print(json.dumps(res["record"], indent=1))
        print(f"\n(dry run: nothing written to {records}; copy at {out})")
    else:
        print(f"saved {res['path']}")
    print(f"runtime_seconds={time.perf_counter() - t0:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
