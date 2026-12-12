"""When will you forget a concept? (the forgetting model)

Every concept you've learned has an *interval* I: the number of days until
your chance of remembering it falls to 90%. Your predicted recall t days
after you last studied it is

    R(t) = 0.9 ** (t / I)

so R(0) = 1, R(I) = 0.9, and it keeps fading after that. The app brings a
concept back on the day R would drop below 90%, which is just before you're
likely to forget it.

After each review the interval changes:
  got it   I grows. The growth factor is 1 + 1.3 * 0.85**lapses, so 2.3x for a
           concept you've never missed, but less for concepts you've missed
           before: the schedule adapts to what *you* find hard.
  unsure   I grows a little (x1.2).
  missed   I shrinks to 40% (never below 1 day), and the miss is counted.

With an exam date, nothing is scheduled for after the exam, and in the last
days every concept whose predicted recall *on exam day* is under 95% comes
back once more.
"""

import math
from datetime import date, timedelta

TARGET_RECALL = 0.9
FIRST_INTERVAL = 1.0        # a brand-new concept comes back the next day
EXAM_DAY_TARGET = 0.95
FINAL_REVIEW_DAYS = 2

RESULTS = ("got", "unsure", "missed")


def recall(interval: float | None, days_since: float) -> float:
    """Predicted chance (0 to 1) that you remember the concept."""
    if interval is None:
        return 0.0
    return TARGET_RECALL ** (max(days_since, 0) / interval)


def growth(lapses: int) -> float:
    return 1 + 1.3 * 0.85 ** lapses


def update(interval: float | None, lapses: int, result: str) -> tuple[float, int]:
    """Return the new (interval, lapses) after a review."""
    if result not in RESULTS:
        raise ValueError(f"result must be one of {RESULTS}")
    interval = interval or FIRST_INTERVAL
    if result == "got":
        return interval * growth(lapses), lapses
    if result == "unsure":
        return interval * 1.2, lapses
    return max(FIRST_INTERVAL, interval * 0.4), lapses + 1


def next_due(last: date, interval: float, exam: date | None = None) -> date:
    """The day predicted recall drops to 90%.

    If that falls on or after the exam, the concept gets one last look the day
    before, unless you already reviewed it in the final stretch.
    """
    due = last + timedelta(days=max(1, math.floor(interval)))
    final_stretch = exam - timedelta(days=FINAL_REVIEW_DAYS) if exam else None
    if exam is not None and due >= exam and last < final_stretch:
        due = max(last + timedelta(days=1), exam - timedelta(days=1))
    return due


def is_due(interval: float | None, last: date | None, today: date, exam: date | None = None) -> bool:
    if interval is None or last is None or last >= today:
        return False
    if today >= next_due(last, interval, exam):
        return True
    # Final stretch: top up anything that would be shaky on exam day.
    if exam is not None and 0 < (exam - today).days <= FINAL_REVIEW_DAYS:
        return recall(interval, (exam - last).days) < EXAM_DAY_TARGET
    return False
