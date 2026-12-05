"""E3: the timing fix, judged by answers it never touched. day3 was timed correctly while recording, so: train on the
older sessions (main, day2) with and without the timing correction, score BOTH on day3's UNCORRECTED answers."""
from common import HERE  # noqa: F401
from lib import report, run_session

if __name__ == "__main__":
    for label, train, referee in (("0..1 scale, as recorded", "T0", "T0"), ("0..1 scale, older takes re-timed", "T1", "T0"),
                                  ("linear, as recorded", "T2", "T2"), ("linear, older takes re-timed", "T3", "T2")):
        report(f"E3 day3 referee: {label}", {"day3": run_session("day3", target=train, score_on=referee)})
