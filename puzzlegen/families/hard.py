"""Longer variants of the eight released families, aimed at the "harder" split."""
import math

from ..core import DAYS, NUMBER_WORDS, Puzzle, Retry, ask, join, names
from ..slots import Clue, choose_clues, trace
from .relations import DIRS, VEC, compass
from .symbols import WORDS, L, P

ROLES = "Accountant Analyst Architect Designer Engineer Manager Tester Writer Consultant".split()
CITIES = "Bhopal Delhi Indore Jaipur Kochi Kolkata Lucknow Mumbai Pune".split()


def schedule_multi(rng, d):
    """Person, role and (from difficulty 4) city on different days, solved on the frontier engine."""
    n = 4 if d <= 2 else 5 if d <= 4 else 6
    kinds = ["who", "role"] + (["city"] if d >= 4 else [])
    val = {"who": names(rng, n), "role": rng.sample(ROLES, n), "city": rng.sample(CITIES, n)}
    val = {k: val[k] for k in kinds}
    say = {"who": "{}'s interview", "role": "the {} interview", "city": "the interview in {}"}
    S = lambda v: say[v[0]].format(v[1])
    C = lambda s: s[0].upper() + s[1:]
    pos = {(k, x): i for k in kinds for i, x in enumerate(val[k])}
    pool = []
    for a, i in pos.items():
        if rng.random() < 0.3:
            pool.append(Clue((a,), lambda s, i=i: s == i, f"{C(S(a))} is on {DAYS[i]}."))
        j = rng.choice([x for x in range(n) if x != i])
        pool.append(Clue((a,), lambda s, j=j: s != j, f"{C(S(a))} is not on {DAYS[j]}."))
        for b, j in pos.items():
            if a == b:
                continue
            if i == j and a[0] == "who" and b[0] != "who":
                t = f"{a[1]} interviews for the {b[1]} role." if b[0] == "role" else f"{a[1]}'s interview is in {b[1]}."
                pool += [Clue((a, b), lambda s, t: s == t, t)] * 2
            if i == j and a[0] == "role" and b[0] == "city":
                pool += [Clue((a, b), lambda s, t: s == t, f"{C(S(a))} is in {b[1]}.")] * 2
            if j - i == 1:
                pool += [Clue((a, b), lambda s, t: t - s == 1, rng.choice([f"{C(S(b))} is on the day immediately after {S(a)}.",
                                                                       f"{C(S(a))} is on the day immediately before {S(b)}."]))]
            if j > i and rng.random() < 0.4:
                pool.append(Clue((a, b), lambda s, t: s < t, f"{C(S(a))} is on an earlier day than {S(b)}."))
            if a < b and abs(i - j) >= 2 and rng.random() < 0.5:
                k = abs(i - j)
                pool.append(Clue((a, b), lambda s, t, k=k: abs(s - t) == k,
                                 f"There {'is' if k == 2 else 'are'} exactly {NUMBER_WORDS[k - 1]} day{'s' * (k > 2)} between {S(a)} and {S(b)}."))
    groups = {k: [(k, x) for x in val[k]] for k in kinds}
    clues = choose_clues(rng, pool, groups, n)
    rng.shuffle(clues)
    short = [x[:3] for x in DAYS[:n]]

    def render(p):
        inv = {(k, s): x for (k, x), s in p.items()}
        return ", ".join(f"{short[s]} {'/'.join(inv.get((k, s), '?') for k in kinds)}" for s in range(n) if any((k, s) in inv for k in kinds))

    sol, _ = trace(clues, groups, n, render, width=3)
    i = rng.randrange(n)
    a, b = rng.sample(kinds, 2)
    if rng.random() < 0.3:
        q, ans, kind = f"On which day is {S((a, val[a][i]))}?", DAYS[i], "day"
    elif b == "who":
        q, ans, kind = f"Who has {S((a, val[a][i]))}?", val[b][i], "name"
    else:
        q, ans, kind = f"Which {b} goes with {S((a, val[a][i]))}?", val[b][i], "word"
    listing = f"Each interviews for a different role: {join(sorted(val['role']))}." + (f" Each interview is in a different city: {join(sorted(val['city']))}." if "city" in kinds else "")
    body = " ".join(f"{j + 1}. {c.text}" for j, c in enumerate(clues))
    return Puzzle(f"{join(rng.sample(val['who'], n))} each have one job interview this week, on {NUMBER_WORDS[n]} different days from Monday to {DAYS[n - 1]}. {listing} {body} {q} {ask(rng, kind)}",
                  ans, f"Write each day as {'/'.join(kinds)}.\n{sol}\n{DAYS[i]}: {'/'.join(val[k][i] for k in kinds)}.")


def two_walkers(rng, d):
    """Two (or, at difficulty 5, longer) walks from one point; compare the end points."""
    who = names(rng, 2)
    ends, text, lines = [], [f"{who[0]} and {who[1]} start from the same point."], ["Start (0, 0). East is +x, North is +y."]
    for w in who:
        h, x, y = rng.randrange(4), 0, 0
        lines.append(f"{w}:")
        for i in range(max(2, d) + rng.randrange(2)):
            s = rng.randint(1, 15)
            if i == 0:
                t = f"{w} walks {s} m towards the {DIRS[h]}."
            else:
                turn = rng.choice(["left", "right"])
                h = (h + (1 if turn == "right" else 3)) % 4
                t = f"Then {w} turns {turn} and walks {s} m."
            x, y = x + VEC[DIRS[h]][0] * s, y + VEC[DIRS[h]][1] * s
            text.append(t)
            lines.append(f"{DIRS[h]} {s}: ({x}, {y})")
        ends.append((x, y))
    (x1, y1), (x2, y2) = ends
    dx, dy = x2 - x1, y2 - y1
    if (dx, dy) == (0, 0):
        raise Retry
    lines.append(f"{who[1]} minus {who[0]}: ({x2} - {x1}, {y2} - {y1}) = ({dx}, {dy})".replace("- -", "+ "))
    if rng.random() < 0.5:
        a = compass(dx, dy)
        return Puzzle(f"{' '.join(text)} In which direction is {who[1]} from {who[0]} at the end? {ask(rng, 'direction')}", a, "\n".join(lines) + f"\nThat points {a}.")
    r = math.isqrt(dx * dx + dy * dy)
    if r * r != dx * dx + dy * dy:
        raise Retry
    return Puzzle(f"{' '.join(text)} How many metres apart are they at the end, in a straight line? {ask(rng, 'number')}", str(r),
                  "\n".join(lines) + f"\nDistance = sqrt({dx * dx} + {dy * dy}) = sqrt({dx * dx + dy * dy}) = {r}.")


ENGLISH = "we you they read write sing play cook run deep fast good new old tea milk books songs home today river bright".split()
SYL = "ba bil dor fe gat hin jo ka lum mip nex pi ro sut ti vam wo zog zor kel".split()


def phrase_code(rng, d):
    """Match words to codes by intersecting the phrases they appear in."""
    n, m = (3, 3) if d <= 2 else (4, 3) if d == 3 else (4, 4)
    pool = rng.sample(ENGLISH, n + 3)
    code = dict(zip(pool, rng.sample(SYL, len(pool))))
    phr = [rng.sample(pool, rng.choice([m - 1, m]) if d > 1 else m) for _ in range(n)]
    x = rng.choice(phr[0])
    inside = [p for p in phr if x in p]
    out = [p for p in phr if x not in p]
    lines = []
    cur = None
    for p in inside:
        c = {code[w] for w in p}
        cur = c if cur is None else cur & c
        lines.append(f"'{x}' is in ({phr.index(p) + 1}), codes {' '.join(sorted(c))}; still possible: {' '.join(sorted(cur))}")
    for p in out:
        if len(cur) == 1:
            break
        c = {code[w] for w in p}
        if cur & c:
            cur = cur - c
            lines.append(f"'{x}' is not in ({phr.index(p) + 1}), so drop {' '.join(sorted(c))}; left: {' '.join(sorted(cur))}")
    if len(cur) != 1 or len(lines) < 2:
        raise Retry
    text = "; ".join(f"({i + 1}) '{' '.join(p)}' is written as '{' '.join(rng.sample([code[w] for w in p], len(p)))}'" for i, p in enumerate(phr))
    return Puzzle(f"In a code, {text}. Each word always has the same code, and the codes may be in any order. What is the code for '{x}'? {ask(rng, 'word')}", code[x], "\n".join(lines))


def number_code(rng, d):
    """Letters to numbers by value (forward or reverse), scaled and shifted."""
    rev = d >= 3 and rng.random() < 0.5
    a, b = rng.choice([1, 1, 2, 3] if d >= 2 else [1]), rng.randint(-3, 9)
    v = lambda c: 27 - P(c) if rev else P(c)
    f = lambda c: a * v(c) + b
    if any(f(chr(65 + i)) < 0 for i in range(26)):
        raise Retry
    ex, tgt = rng.sample([w for w in WORDS if 4 <= len(w) <= (5 if d < 4 else 6)], 2)
    if len(set(ex)) < 3:
        raise Retry
    enc = lambda w: "-".join(str(f(c)) for c in w)
    sh = lambda c: f"{a if a > 1 else ''}{'x' if a > 1 else ''}{v(c)}{b:+d}={f(c)}" if b else f"{a if a > 1 else ''}{'x' if a > 1 else ''}{v(c)}={f(c)}"
    c0, c1 = next((p, q) for p in ex for q in ex if v(p) != v(q))
    lines = [f"Letter values {'Z=1 to A=26' if rev else 'A=1 to Z=26'}. In {ex}: {', '.join(f'{c}={v(c)}' for c in ex)}, codes {enc(ex)}.",
             f"From {c0} to {c1} the value changes by {v(c1) - v(c0)} and the code by {f(c1) - f(c0)}, so multiply by {a}; then {c0}: {f(c0)} - {a * v(c0)} = {b}.",
             f"Rule: {a} x value {b:+d}."]
    if d >= 3 and rng.random() < 0.4:
        lines.append("Decode: " + ", ".join(f"({f(c)}{-b:+d})/{a}={v(c)} {c}" for c in tgt) + ".")
        return Puzzle(f"In a code every letter becomes a number. {ex} is coded as {enc(ex)}. Which word is coded as {enc(tgt)}? {ask(rng, 'word')}", tgt, "\n".join(lines))
    lines.append(f"{tgt}: " + ", ".join(f"{c}: {sh(c)}" for c in tgt) + ".")
    return Puzzle(f"In a code every letter becomes a number. {ex} is coded as {enc(ex)}. How is {tgt} coded? Join the numbers with hyphens. {ask(rng, 'code')}", enc(tgt), "\n".join(lines))


def mixed_series(rng, d):
    """Terms made of a letter and a number, each with its own rule."""
    n, k = 5, rng.choice([1, 2, 3, 4, -1, -2, -3])
    p0 = rng.randint(1, 26)
    let = [p0 + k * i for i in range(n + 1)]
    kind = rng.choice(["add", "mul", "grow"] if d >= 2 else ["add"])
    x, s = rng.randint(2, 9), rng.randint(2, 7)
    c = rng.randint(1, 4)
    ns = [x]
    for i in range(n):
        ns.append(ns[-1] + s if kind == "add" else ns[-1] * 2 + (c if d >= 3 else 0) if kind == "mul" else ns[-1] + s + c * i)
    why = {"add": f"+{s} each time", "mul": "x2" + (f" then +{c}" if d >= 3 else "") + " each time",
           "grow": "differences " + ", ".join(str(b - a) for a, b in zip(ns, ns[1:]))}[kind]
    t = [f"{L(a)}{b}" for a, b in zip(let, ns)]
    return Puzzle(f"Find the next term: {', '.join(t[:-1])}, ? The alphabet wraps round after Z. {ask(rng, 'code')}".replace("Give only the coded form.", "Answer with just the term, no spaces.").replace("Answer with just the code.", "Answer with just the term, no spaces."),
                  t[-1], f"Letters: {' '.join(f'{L(a)}={(a - 1) % 26 + 1}' for a in let[:-1])}, moving {k:+d} each time: next {L(let[-1])}.\nNumbers: {why}: next {ns[-1]}.")
