"""Bounded-frontier engine for "place items in slots" puzzles.

Every puzzle here is a set of variables, each taking a slot 0..n-1, all different within
a group. The solver reads clues one at a time and keeps the *frontier*: every partial
arrangement that still fits. The clue order is chosen greedily to keep the frontier narrow.
The same run that proves the answer is unique also writes the worked solution, so a trace
never contains a step a reader could not check. Puzzles that need a wide frontier are
rejected, which keeps every trace something a small model can carry in its output.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .core import Retry


@dataclass(frozen=True)
class Clue:
    vars: tuple
    test: Callable[..., bool]
    text: str


def expand(partials, clue, groups, n):
    """All extensions of each partial that place the clue's variables and satisfy it."""
    out = []
    for p in partials:
        stack = [p]
        for v in clue.vars:
            nxt = []
            for q in stack:
                if v in q:
                    nxt.append(q)
                    continue
                used = {q[u] for u in groups[v[0]] if u in q}
                nxt += [{**q, v: s} for s in range(n) if s not in used]
            stack = nxt
        out += [q for q in stack if clue.test(*(q[v] for v in clue.vars))]
    return out


def order_clues(clues, groups, n, fixed=None, cap=4000):
    """Greedy order. Yields (clue index, frontier) and finally the completed solutions."""
    partials, left, steps = [dict(fixed or {})], list(range(len(clues))), []
    while left:
        best = None
        for i in left:
            new_vars = sum(v not in partials[0] for v in clues[i].vars) if partials else 0
            res = expand(partials, clues[i], groups, n)
            key = (len(res), new_vars, i)
            if best is None or key < best[0]:
                best = (key, i, res)
        _, i, partials = best
        if len(partials) > cap:
            raise Retry
        left.remove(i)
        steps.append((i, partials))
    # place variables no clue mentions
    for g in groups.values():
        for v in g:
            if partials and v not in partials[0]:
                partials = expand(partials, Clue((v,), lambda s: True, ""), groups, n)
                if len(partials) > cap:
                    raise Retry
    return steps, partials


def solutions(clues, groups, n, fixed=None):
    return order_clues(clues, groups, n, fixed)[1]


def choose_clues(rng, pool, groups, n, fixed=None):
    """Random minimal subset of true clues with exactly one solution."""
    pool = rng.sample(pool, len(pool))
    chosen, count = [], None
    for c in pool:
        try:
            k = len(solutions(chosen + [c], groups, n, fixed))
        except Retry:
            chosen.append(c)
            continue
        if count is None or k < count:
            chosen.append(c)
            count = k
        if count == 1:
            break
    if count != 1:
        raise Retry
    for c in list(chosen):
        rest = [d for d in chosen if d is not c]
        try:
            if rest and len(solutions(rest, groups, n, fixed)) == 1:
                chosen = rest
        except Retry:
            pass
    return chosen


def trace(clues, groups, n, render, fixed=None, width=6):
    """Worked solution. Raises Retry when more than `width` cases would have to be carried."""
    steps, final = order_clues(clues, groups, n, fixed)
    if len(final) != 1:
        raise Retry
    lines, prev = [], None
    if fixed:
        lines.append(f"Start: {render(fixed)}")
    for i, partials in steps:
        if len(partials) > width:
            raise Retry
        if prev is not None and partials == prev:
            lines.append(f"Clue {i + 1}: already satisfied.")
        elif len(partials) == 1:
            lines.append(f"Clue {i + 1}: {render(partials[0])}")
        else:
            cases = "; ".join(f"({chr(97 + k)}) {render(p)}" for k, p in enumerate(partials))
            lines.append(f"Clue {i + 1}, {len(partials)} cases: {cases}")
        prev = partials
    if prev is None or prev != final:
        lines.append(f"Fill the rest: {render(final[0])}")
    return "\n".join(lines), final[0]
