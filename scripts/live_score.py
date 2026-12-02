"""Phase 3b scoring job: score every completed on-time record against EIA actuals and regenerate the scorecard.

  uv run python scripts/live_score.py --records live-record/records --scorecard live-record/scorecard.md
  uv run python scripts/live_score.py --dry-run     # data/processed demand, prints the scorecard, writes nothing
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from energy_forecast import live  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="live-record/records")
    ap.add_argument("--scorecard", default="live-record/scorecard.md")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    try:
        recs = live.load_records(Path(a.records))
        if a.dry_run:
            demand = live.load_history_processed().demand
        else:
            live.require_eia_key()
            now = pd.Timestamp.now(tz="UTC")
            live.refresh_demand(live.LIVE_CACHE, now)
            demand = live.load_demand_cache()
        text = live.build_scorecard(recs, demand)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"live_score FAILED: {type(e).__name__}: {live.scrub(str(e))}", file=sys.stderr)
        return 1
    if a.dry_run:
        print(text)
        return 0
    p = Path(a.scorecard)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.read_text(encoding="utf-8") != text:
        p.write_text(text, encoding="utf-8")
        print(f"scorecard updated: {p}")
    else:
        print("scorecard unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
