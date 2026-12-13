"""Turning "my exam is in 9 days" into a day-by-day study plan.

1. Count the study days: today up to the day before the exam.
2. Keep the last ~20% of them (1 to 3 days) for review only.
3. Spread the concepts you haven't learned yet evenly over the other days,
   in the order they appear in your lectures.
4. Estimate each day's reviews by running the forgetting model forward,
   assuming you get each review right.

The plan is rebuilt every time it's opened, so if you skip a day, the
remaining concepts are simply spread over the days that are left.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta

from . import memory

DEFAULT_NEW_PER_DAY = 3     # pace when there's no exam date


@dataclass
class PlannedConcept:
    id: int
    name: str
    interval: float | None
    last_reviewed: date | None
    lapses: int
    learned_on: date | None


@dataclass
class PlanDay:
    day: date
    kind: str                                    # "learn" or "review"
    new: list[int] = field(default_factory=list)  # concept ids to learn that day
    reviews: int = 0                              # estimated number of reviews


def review_day_count(days_left: int) -> int:
    if days_left <= 2:
        return 0
    return min(3, max(1, round(days_left * 0.2)))


def split_evenly(items: list, buckets: int) -> list[list]:
    """[1..7] into 3 buckets -> [[1,2,3],[4,5],[6,7]]"""
    size, extra = divmod(len(items), buckets)
    out, start = [], 0
    for b in range(buckets):
        end = start + size + (1 if b < extra else 0)
        out.append(items[start:end])
        start = end
    return out


def todays_new(concepts: list[PlannedConcept], today: date, exam: date | None) -> list[int]:
    """Concepts scheduled to be learned today (including ones already learned today)."""
    if exam is not None and exam > today:
        days = build_plan(concepts, today, exam)
        return days[0].new if days else []
    learned_today = [c.id for c in concepts if c.learned_on == today]
    waiting = [c.id for c in concepts if c.interval is None]
    return learned_today + waiting[: max(0, DEFAULT_NEW_PER_DAY - len(learned_today))]


def build_plan(concepts: list[PlannedConcept], today: date, exam: date) -> list[PlanDay]:
    days_left = (exam - today).days
    if days_left <= 0:
        return []

    learn_days = days_left - review_day_count(days_left)
    days = [
        PlanDay(day=today + timedelta(days=i), kind="learn" if i < learn_days else "review")
        for i in range(days_left)
    ]

    # Concepts learned today still count toward today, so today's list doesn't
    # refill with tomorrow's concepts as you work through it.
    to_place = [c for c in concepts if c.interval is None or c.learned_on == today]
    for day, batch in zip(days, split_evenly(to_place, learn_days)):
        day.new = [c.id for c in batch]

    # Simulate the forgetting model forward to estimate reviews per day.
    intro = {cid: day.day for day in days for cid in day.new}
    state = {}
    for c in concepts:
        if c.id in intro:
            state[c.id] = [memory.FIRST_INTERVAL, intro[c.id], c.lapses]
        elif c.interval is not None:
            state[c.id] = [c.interval, c.last_reviewed, c.lapses]
    for day in days:
        for s in state.values():
            interval, last, lapses = s
            if memory.is_due(interval, last, day.day, exam):
                day.reviews += 1
                s[0], s[2] = memory.update(interval, lapses, "got")
                s[1] = day.day
    return days
