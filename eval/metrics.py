"""Precision, recall and F1 for selected slide timestamps against labelled slides.

Matching rule (issue #3): a pick is correct if its timestamp falls inside a
labelled slide's interval that no earlier pick has already matched. Each slide
counts at most once. Slides never overlap, so the slide containing a pick is
unique and matching picks in time order gives the best possible matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

from eval.labels import LectureLabels

CORRECT = "correct"
DUPLICATE = "duplicate"     # inside a slide that an earlier pick already matched
NO_SLIDE = "no_slide"       # outside every labelled slide and every ignore span
IGNORED = "ignored"         # inside an ignore span: excluded from all counts


@dataclass
class Score:
    """Evaluation result for one lecture (or a sum over several)."""

    n_picks: int = 0
    n_correct: int = 0
    n_true: int = 0
    n_found: int = 0
    n_ignored: int = 0
    pick_kinds: List[str] = field(default_factory=list)
    missed_slides: List[int] = field(default_factory=list)

    @property
    def precision(self) -> float:
        """Share of counted picks that are correct. 0 when there are no counted picks."""
        return self.n_correct / self.n_picks if self.n_picks else 0.0

    @property
    def recall(self) -> float:
        """Share of true slides that were found. 0 when there are no true slides."""
        return self.n_found / self.n_true if self.n_true else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def n_duplicates(self) -> int:
        return self.pick_kinds.count(DUPLICATE)

    @property
    def n_no_slide(self) -> int:
        return self.pick_kinds.count(NO_SLIDE)


def score_picks(picks: Iterable[float], labels: LectureLabels) -> Score:
    """Score one lecture's picked timestamps (seconds) against its labels."""
    matched = [False] * len(labels.slides)
    kinds: List[str] = []
    for t in sorted(picks):
        if labels.is_ignored(t):
            kinds.append(IGNORED)
            continue
        idx = labels.slide_at(t)
        if idx is None:
            kinds.append(NO_SLIDE)
        elif matched[idx]:
            kinds.append(DUPLICATE)
        else:
            matched[idx] = True
            kinds.append(CORRECT)

    counted = [k for k in kinds if k != IGNORED]
    return Score(
        n_picks=len(counted),
        n_correct=counted.count(CORRECT),
        n_true=len(labels.slides),
        n_found=sum(matched),
        n_ignored=kinds.count(IGNORED),
        pick_kinds=kinds,
        missed_slides=[i for i, m in enumerate(matched) if not m],
    )


def micro_total(scores: Sequence[Score]) -> Score:
    """Pool counts across lectures (each pick and each slide weighs the same)."""
    return Score(
        n_picks=sum(s.n_picks for s in scores),
        n_correct=sum(s.n_correct for s in scores),
        n_true=sum(s.n_true for s in scores),
        n_found=sum(s.n_found for s in scores),
        n_ignored=sum(s.n_ignored for s in scores),
        pick_kinds=[k for s in scores for k in s.pick_kinds],
    )


def macro_f1(scores: Sequence[Score]) -> float:
    """Mean of per-lecture F1 (each lecture weighs the same)."""
    return sum(s.f1 for s in scores) / len(scores) if scores else 0.0
