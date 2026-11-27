"""Refit the market team ratings and save them to data/market_ratings.json.

Run by the scheduled GitHub Actions job (.github/workflows/refit-ratings.yml), which commits the
file so the app can read it instead of fitting while a visitor waits. Also fine to run by hand:
    python refit_ratings.py
"""
import sys
import time
from pathlib import Path

import market_ratings as mr
import odds_and_schedule as odds

OUT = Path(__file__).with_name("data") / "market_ratings.json"


def main() -> int:
    t0 = time.time()
    sched = odds.load_schedule(None)
    season = int(sched["season"].iloc[0])
    try:
        prev = odds.load_schedule(season - 1)
    except Exception:
        prev = None
    spread_ratings = odds.fit_ratings(sched, prev)
    records = odds.team_records(sched)
    vi_auto, vi_msg = odds.fetch_vegasinsider()
    print(vi_msg)
    try:
        # nightly: 20,000 seasons, so playoff prices under 1% can be fit too
        fit = mr.build_market_fit(sched, spread_ratings, odds.match_to_schedule(vi_auto, sched), records,
                                  sims=mr.NIGHTLY_SIMS, playoff_floor=0.0,
                                  iters=mr.NIGHTLY_ITERS, verbose=True)
    except Exception as exc:                      # keep the last good file; the app falls back
        print(f"Fit failed, file left as is: {type(exc).__name__}: {exc}")
        return 1
    mr.save_fit(fit, OUT)
    print(f"{fit.msg}\nSaved {OUT.name} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
