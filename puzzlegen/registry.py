"""Families, answer types and the seeded entry point `generate`."""
from __future__ import annotations

import hashlib
import random

from .core import ASK, Retry
from .families import assignment, hard, logic, numeric, ordering, relations, symbols

# Names match the starter kit's `family` field.
SEEN_FAMILIES = {
    "seating": [ordering.seating_row, ordering.seating_circle],
    "scheduling": [ordering.schedule, hard.schedule_multi],
    "blood": [relations.blood],
    "direction": [relations.direction, hard.two_walkers],
    "coding": [symbols.coding, hard.phrase_code, hard.number_code],
    "series": [symbols.series, hard.mixed_series],
    "calendar": [numeric.calendar],
    "arith": [numeric.arith],
}
# Types the released data does not contain.
EXTRA_FAMILIES = {
    "ranking": [ordering.ranking], "floors": [ordering.floors], "assignment": [assignment.assignment],
    "truth_tellers": [logic.truth_tellers], "culprit": [logic.culprit], "syllogism": [logic.syllogism], "sets": [logic.sets],
    "counting": [logic.counting], "probability": [logic.probability], "tracking": [logic.tracking],
    "selection": [logic.selection], "digit_number": [logic.digit_number], "coins": [logic.coins],
    "grid_robot": [logic.grid_robot], "painted_cube": [logic.painted_cube], "tournament": [logic.tournament],
    "jugs": [logic.jugs], "odd_one_out": [logic.odd_one_out], "operators": [symbols.operators],
    "symbol_equations": [symbols.symbol_equations], "matrix": [symbols.matrix],
}
FAMILIES = {**SEEN_FAMILIES, **EXTRA_FAMILIES}

TYPE_OF = {"name": "name", "number": "integer", "decimal": "decimal", "day": "day", "time": "time", "direction": "direction",
           "word": "word", "relation": "word", "yesno": "word", "date": "word", "code": "sequence", "letter": "sequence"}
_HINTS = sorted(((h, TYPE_OF[k]) for k, hs in ASK.items() for h in hs), key=lambda x: -len(x[0]))


def answer_type(question: str) -> str:
    return next(t for h, t in _HINTS if question.endswith(h))


def generate(family: str, difficulty: int, seed: int, max_chars: int = 2200) -> dict:
    """One puzzle in the starter-kit schema. The same arguments always give the same puzzle."""
    rng = random.Random(f"{family}|{difficulty}|{seed}")
    for _ in range(3000):
        try:
            p = rng.choice(FAMILIES[family])(rng, difficulty)
        except Retry:
            continue
        sol = f"{p.solution}\nANSWER: {p.answer}"
        if len(sol) > max_chars:
            continue
        uid = hashlib.sha1(p.question.encode()).hexdigest()[:12]
        return {"id": f"gen-{family}-{uid}", "family": family, "difficulty": difficulty, "answer_type": answer_type(p.question),
                "question": p.question, "answer": p.answer, "solution": sol}
    raise RuntimeError(f"no puzzle for {family} at difficulty {difficulty}")
