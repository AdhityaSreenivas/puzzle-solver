"""Checks that do not trust the generators: answers are recomputed from the question text."""
import re
from datetime import datetime, timedelta
from itertools import combinations, permutations, product

import pytest

from evaluate import ANSWER_TYPES, extract_answer, normalize_answer
from puzzlegen import FAMILIES, generate
from puzzlegen.slots import Clue, solutions

N = 40


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_schema_and_official_scorer(family):
    for d in range(1, 6):
        for s in range(N):
            r = generate(family, d, s)
            assert r["answer_type"] in ANSWER_TYPES
            gold = normalize_answer(r["answer"], r["answer_type"])
            assert gold and normalize_answer(extract_answer(r["solution"]), r["answer_type"]) == gold
            assert len(r["answer"]) <= 64 and "\n" not in r["answer"]
            assert "None" not in r["question"] and "{" not in r["question"] and "(s)" not in r["question"]


def test_deterministic():
    assert generate("seating", 4, 7) == generate("seating", 4, 7)


def test_frontier_engine_matches_brute_force():
    import random
    rng = random.Random(1)
    for _ in range(60):
        n = rng.choice([4, 5])
        g = {"p": [("p", i) for i in range(n)]}
        clues = []
        for _ in range(3):
            a, b = rng.sample(g["p"], 2)
            k = rng.randint(1, n - 1)
            clues.append(rng.choice([Clue((a, b), lambda s, t, k=k: abs(s - t) == k, ""), Clue((a, b), lambda s, t: s < t, ""),
                                     Clue((a,), lambda s, k=k: s != k, "")]))
        brute = {p for p in permutations(range(n)) if all(c.test(*(p[v[1]] for v in c.vars)) for c in clues)}
        try:
            got = {tuple(q[v] for v in g["p"]) for q in solutions(clues, g, n)}
        except Exception:
            got = set()
        assert got == brute


ROW = [(r"(\w+) is seated immediately to (\w+)'s right", lambda p, a, b, *_: p[a] == p[b] + 1),
       (r"(\w+) sits immediately to the left of (\w+)", lambda p, a, b, *_: p[a] == p[b] - 1),
       (r"(\w+) is just to the right of (\w+)", lambda p, a, b, *_: p[a] == p[b] + 1),
       (r"(\w+) sits second to the right of (\w+)", lambda p, a, b, *_: p[a] == p[b] + 2),
       (r"(\w+) is second to the left of (\w+)", lambda p, a, b, *_: p[a] == p[b] - 2),
       (r"(\w+) sits somewhere to the left of (\w+)", lambda p, a, b, *_: p[a] < p[b]),
       (r"(\w+) is somewhere to the right of (\w+)", lambda p, a, b, *_: p[a] > p[b]),
       (r"(\w+) is an immediate neighbour of (\w+)", lambda p, a, b, *_: abs(p[a] - p[b]) == 1),
       (r"(\w+) and (\w+) sit next to each other", lambda p, a, b, *_: abs(p[a] - p[b]) == 1),
       (r"(\w+) and (\w+) are not neighbours", lambda p, a, b, *_: abs(p[a] - p[b]) != 1),
       (r"(\w+) does not sit next to (\w+)", lambda p, a, b, *_: abs(p[a] - p[b]) != 1)]
WORDS = "zero one two three four five six seven".split()


def test_seating_rows_resolved_from_text():
    """Parse the English clues with separate code and enumerate all orders."""
    checked = 0
    for s in range(400):
        r = generate("seating", 3, s)
        q = r["question"]
        m = re.search(r"Who sits (\w+) from the (left|right) end|Who sits at the (left|right) end", q)
        if "row" not in q or not m:
            continue
        body = re.sub(r"\b\d+\. ", "", q[:m.start()])
        body = body.split("point of view of the people seated.")[-1].split("as seen by those seated.")[-1]
        people = set(re.findall(r"[A-Z][a-z]+", q.split("Left and right")[0])) - {"Four", "Five", "Six", "Seven", "Left"}
        n, tests = len(people), []
        for c in filter(None, (x.strip() for x in body.split("."))):
            for pat, f in ROW:
                g = re.fullmatch(pat, c)
                if g:
                    tests.append(lambda p, f=f, g=g: f(p, *g.groups()))
                    break
            else:
                g = re.fullmatch(r"There (?:is|are) exactly (\w+) (?:person|people) between (\w+) and (\w+)|The number of people sitting between (\w+) and (\w+) is (\w+)", c)
                h = re.fullmatch(r"(?:The seat (\d)\w+ from the left end is taken by (\w+)|(\w+) (is|sits|is not|does not sit) (\d)\w+ from the left end)", c)
                e = re.fullmatch(r"(\w+) (sits at one of the ends|occupies an extreme end of the row|is not at either end|does not sit at an end of the row)", c)
                if g:
                    k, a, b = (g[1], g[2], g[3]) if g[1] else (g[6], g[4], g[5])
                    tests.append(lambda p, k=WORDS.index(k), a=a, b=b: abs(p[a] - p[b]) == k + 1)
                elif h and h[1]:
                    tests.append(lambda p, h=h: p[h[2]] == int(h[1]))
                elif h:
                    tests.append(lambda p, h=h: (p[h[3]] == int(h[5])) != ("not" in h[4]))
                elif e:
                    tests.append(lambda p, e=e: (p[e[1]] in (1, n)) != ("not" in e[2]))
                else:
                    raise AssertionError(f"unparsed clue: {c}")
        sols = [dict(zip(o, range(1, n + 1))) for o in permutations(people) if all(t(dict(zip(o, range(1, n + 1)))) for t in tests)]
        assert len(sols) == 1, q
        k = int(m[1][0]) if m[1] else 1
        k = k if (m[2] or m[3]) == "left" else n + 1 - k
        assert {v: a for a, v in sols[0].items()}[k] == r["answer"]
        checked += 1
    assert checked > 30


def test_dates_against_datetime():
    checked = 0
    for d in range(1, 6):
        for s in range(200):
            r = generate("calendar", d, s)
            m = re.match(r"(\d+ \w+ \d{4}) is a (\w+)\. What day of the week is (\d+ \w+ \d{4})", r["question"])
            if m:
                a, b = (datetime.strptime(x, "%d %B %Y") for x in (m[1], m[3]))
                assert a.strftime("%A") == m[2] and b.strftime("%A") == r["answer"]
                checked += 1
            m = re.match(r"If a certain day is a (\w+), which day of the week is it (\d+) days (before|after)", r["question"])
            if m:
                base = next(datetime(2024, 1, i) for i in range(1, 8) if datetime(2024, 1, i).strftime("%A") == m[1])
                assert (base + timedelta(int(m[2])) * (1 if m[3] == "after" else -1)).strftime("%A") == r["answer"]
                checked += 1
    assert checked > 100


def test_truth_tellers_from_text():
    checked = 0
    for s in range(300):
        q = (r := generate("truth_tellers", 3, s))["question"]
        who = re.search(r"You meet (\w+), (\w+) and (\w+)\.", q).groups()
        say = re.findall(r'(\w+) says, "([^"]+)\."', q)

        def holds(t, me, c):
            if m := re.fullmatch(r"(\w+) is a liar", c):
                return not t[m[1]]
            if m := re.fullmatch(r"(\w+) always tells the truth", c):
                return t[m[1]]
            if m := re.fullmatch(r"(\w+) and I are of (the same type|different types)", c):
                return (t[m[1]] == t[me]) == (m[2] == "the same type")
            if m := re.fullmatch(r"(\w+) and (\w+) are of the same type", c):
                return t[m[1]] == t[m[2]]
            m = re.fullmatch(r"At least one of (\w+) and (\w+) is a liar", c)
            return not (t[m[1]] and t[m[2]])
        ok = [t for v in product([0, 1], repeat=3) for t in [dict(zip(who, v))] if all(bool(holds(t, a, c)) == bool(t[a]) for a, c in say)]
        assert len(ok) == 1
        t = ok[0]
        want = (next(w for w in who if t[w]) if "only truth-teller" in q else next(w for w in who if not t[w]) if "only liar" in q else str(sum(t.values())))
        assert want == r["answer"]
        checked += 1
    assert checked == 300


def test_counting_by_enumeration():
    for s in range(400):
        r = generate("counting", 1 + s % 5, s)
        q, a = r["question"], int(r["answer"])
        if m := re.search(r"(even )?3-digit numbers can be formed from the digits ([\d, and]+) without", q):
            ds = re.findall(r"\d", m[2])
            assert a == sum(not m[1] or int(p[2]) % 2 == 0 for p in permutations(ds, 3))
        elif m := re.search(r"team of (\d) men and (\d) women is chosen from (\d) men and (\d) women", q):
            x, y, mm, w = map(int, m.groups())
            assert a == len(list(combinations(range(mm), x))) * len(list(combinations(range(w), y)))
        elif m := re.search(r"committee of (\d) is chosen from (\d) men and (\d) women", q):
            k, mm, w = map(int, m.groups())
            assert a == sum(any(i >= mm for i in c) for c in combinations(range(mm + w), k))
        elif m := re.match(r"(\d) people, including \w+ and \w+, stand", q):
            n = int(m[1])
            near = sum(abs(p.index(0) - p.index(1)) == 1 for p in permutations(range(n)))
            assert a == (sum(1 for _ in permutations(range(n))) - near if "not next" in q else near)


def test_held_out_families_never_trained():
    from puzzlegen.splits import HELD_OUT, SEEN, TRAIN_EXTRA
    assert not set(HELD_OUT) & set(SEEN + TRAIN_EXTRA) and set(HELD_OUT + SEEN + TRAIN_EXTRA) == set(FAMILIES)
