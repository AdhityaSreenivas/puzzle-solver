"""Coding-decoding, number and letter series, defined operators, symbol equations, matrices."""
from ..core import Puzzle, Retry, ask

WORDS = """APPLE BRICK CHAIR DANCE EAGLE FLAME GRAPE HOUSE JUICE KNIFE LEMON MANGO NURSE OCEAN PLANT QUEEN RIVER
STONE TIGER UNCLE VOICE WATER ZEBRA BREAD CLOUD DREAM FROST GIANT HONEY IVORY LIGHT MUSIC NORTH PAPER ROBOT SUGAR
TRAIN WHEAT YOUTH BOAT CAKE DESK FISH GOLD HILL KITE LAMP MOON NEST PARK RING SHIP TREE WIND MARKET GARDEN PLANET
SILVER BRIDGE CASTLE FOREST ORANGE PENCIL WINTER BASKET CANDLE""".split()
P = lambda c: ord(c) - 64
L = lambda i: chr((i - 1) % 26 + 65)


def _shift(rng, d):
    k = rng.choice([1, 2, 3, 4, 5, -1, -2, -3, -4])
    f = lambda w: ("".join(L(P(c) + k) for c in w), " ".join(f"{c}{k:+d}={L(P(c) + k)}" for c in w))
    return f, f"every letter moves {k:+d} places"


def _growing(rng, d):
    s = rng.choice([1, -1])
    f = lambda w: ("".join(L(P(c) + s * (i + 1)) for i, c in enumerate(w)),
                   " ".join(f"{c}{s * (i + 1):+d}={L(P(c) + s * (i + 1))}" for i, c in enumerate(w)))
    return f, f"the letter in place i moves {'+' if s > 0 else '-'}i places"


def _alternate(rng, d):
    a, b = rng.sample([1, 2, 3, -1, -2, -3], 2)
    f = lambda w: ("".join(L(P(c) + (b if i % 2 else a)) for i, c in enumerate(w)),
                   " ".join(f"{c}{(b if i % 2 else a):+d}={L(P(c) + (b if i % 2 else a))}" for i, c in enumerate(w)))
    return f, f"letters in odd places move {a:+d} and in even places {b:+d}"


def _mirror(rng, d):
    f = lambda w: ("".join(L(27 - P(c)) for c in w), " ".join(f"{c}={P(c)}->{27 - P(c)}={L(27 - P(c))}" for c in w))
    return f, "each letter is replaced by its mirror in the alphabet (A-Z, B-Y; positions add to 27)"


def _reverse_shift(rng, d):
    k = rng.choice([1, 2, 3, -1, -2])

    def f(w):
        r = w[::-1]
        return "".join(L(P(c) + k) for c in r), f"{r}, then " + " ".join(f"{c}{k:+d}={L(P(c) + k)}" for c in r)
    return f, f"the word is reversed, then every letter moves {k:+d} places"


def coding(rng, d):
    if rng.random() < 0.2:
        w1, w2 = rng.sample(WORDS, 2)
        mul = 1 if d < 3 else rng.choice([1, 2, 3])
        v = lambda w: sum(map(P, w)) * mul
        sums = lambda w: "+".join(str(P(c)) for c in w) + f"={v(w) // mul}"
        q = f"In a certain code, {w1} is written as {v(w1)}. Letters are valued A=1 to Z=26. By the same rule, what number is {w2}?"
        rule = "the sum of the letter values" + (f", times {mul}" if mul > 1 else "")
        tail = f", times {mul} = {v(w2)}" if mul > 1 else ""
        return Puzzle(f"{q} {ask(rng, 'number')}", str(v(w2)), f"{w1}: {sums(w1)}, code {v(w1)}, so the code is {rule}.\n{w2}: {sums(w2)}{tail}.")
    f, rule = rng.choice([_shift, _mirror] if d == 1 else [_shift, _growing, _alternate, _mirror, _reverse_shift])(rng, d)
    size = 4 if d == 1 else 5 if d <= 3 else 6
    exs = rng.sample([w for w in WORDS if len(w) >= min(size, 5)], 1 if d == 1 else 2)
    target = rng.choice([w for w in WORDS if len(w) == size and w not in exs])
    given = " and ".join(f"{w} is written as {f(w)[0]}" for w in exs)
    check = f"Compare {exs[0]} with {f(exs[0])[0]}: {f(exs[0])[1]}.\nRule: {rule}."
    if rng.random() < 0.65:
        return Puzzle(f"In a certain code language, {given}. How is {target} written in that code? {ask(rng, 'code')}",
                      f(target)[0], f"{check}\n{target}: {f(target)[1]}.")
    c = f(target)[0]
    return Puzzle(f"In a code, {given}. Which word is coded as {c}? {ask(rng, 'word')}", target,
                  f"{check}\nUndo it for {c}. Forward check: {f(target)[1]}.")


def _num_series(rng, d):
    n = 6
    kinds = ["ap", "gp", "quad"] + (["affine", "alt", "square"] if d >= 2 else []) + (["cubic", "fib", "inter", "primegap"] if d >= 3 else [])
    k = rng.choice(kinds)
    a, b = rng.randint(1, 30), rng.choice([x for x in range(-9, 16) if x])
    if k == "ap":
        s, why = [a + i * b for i in range(n + 1)], lambda s: f"each term changes by {b:+d}"
    elif k == "gp":
        r = rng.choice([2, 3])
        s, why = [rng.randint(1, 7)], lambda s: f"each term is {r} times the one before"
        for _ in range(n):
            s.append(s[-1] * r)
    elif k in ("quad", "square"):
        c, e = (rng.randint(1, 5), rng.randint(1, 9)) if k == "quad" else (2, 1)
        s = [a]
        for i in range(n):
            s.append(s[-1] + e + c * i)
        why = lambda s: f"the differences are {', '.join(str(y - x) for x, y in zip(s, s[1:]))}, growing by {c}"
    elif k == "affine":
        r, c = rng.choice([2, 3]), rng.choice([-3, -2, -1, 1, 2, 3, 4])
        s = [rng.randint(3, 8)]
        for _ in range(n):
            s.append(s[-1] * r + c)
        why = lambda s: f"each term is the previous one times {r}, then {c:+d}"
    elif k == "alt":
        p, m = rng.randint(2, 12), rng.choice([2, 3])
        s = [rng.randint(1, 6)]
        for i in range(n):
            s.append(s[-1] + p if i % 2 == 0 else s[-1] * m)
        why = lambda s: f"the steps alternate: +{p}, then x{m}"
    elif k == "cubic":
        c, sh = rng.randint(-5, 9), rng.randint(1, 3)
        s = [(i + sh) ** 3 + c for i in range(n + 1)]
        why = lambda s: f"the terms are cubes {c:+d}: " + ", ".join(f"{i + sh}^3{c:+d}" for i in range(n + 1))
    elif k == "fib":
        s = [rng.randint(1, 9), rng.randint(1, 9)]
        while len(s) < n + 1:
            s.append(s[-1] + s[-2])
        why = lambda s: "each term is the sum of the two before it"
    elif k == "inter":
        c, e, f = rng.randint(2, 9), rng.choice([-4, -3, -2, 3, 5]), rng.randint(20, 60)
        n = 7
        s = [a + c * (i // 2) if i % 2 == 0 else f + e * (i // 2) for i in range(n + 1)]
        why = lambda s: f"two series are interleaved: odd places change by {c:+d}, even places by {e:+d}"
    else:
        s, pr = [a], [2, 3, 5, 7, 11, 13, 17]
        for i in range(n):
            s.append(s[-1] + pr[i])
        why = lambda s: "the differences are the primes " + ", ".join(map(str, pr[:n]))
    return s, why(s)


def series(rng, d):
    if rng.random() < 0.2:
        a, k, g = rng.randint(1, 26), rng.randint(1, 5), 0 if d < 3 else rng.randint(0, 2)
        p = [a]
        for i in range(5):
            p.append(p[-1] + k + g * i)
        steps = [y - x for x, y in zip(p, p[1:])]
        return Puzzle(f"What letter comes next in the series: {', '.join(L(x) for x in p[:-1])}, ? The alphabet wraps round from Z to A. {ask(rng, 'letter')}",
                      L(p[-1]), f"Positions: {', '.join(f'{L(x)}={(x - 1) % 26 + 1}' for x in p[:-1])}.\nSteps: {', '.join(f'+{x}' for x in steps[:-1])}, "
                      f"so the next step is +{steps[-1]}.\n{L(p[-2])}+{steps[-1]} = {L(p[-1])}.")
    s, why = _num_series(rng, d)
    if max(map(abs, s)) > 50000 or len(set(s)) < 4:
        raise Retry
    hide = len(s) - 1 if d <= 2 or rng.random() < 0.6 else rng.randrange(2, len(s) - 2)
    shown = ", ".join("?" if i == hide else str(x) for i, x in enumerate(s))
    lead = rng.choice(["Find the missing number in the series:", "What number should replace the question mark?", "Complete the series:"])
    return Puzzle(f"{lead} {shown}. {ask(rng, 'number')}", str(s[hide]), f"Pattern: {why}.\nFull series: {', '.join(map(str, s))}.\nThe missing term is {s[hide]}.")


def operators(rng, d):
    a, b, c = rng.randint(1, 5), rng.randint(1, 5), rng.randint(-6, 9)
    sym = rng.choice(["@", "#", "&", "$", "~"])
    form = rng.choice(["linear", "product", "square"])
    sg = f"{'+' if c >= 0 else '-'} {abs(c)}" if c else ""
    defs = {"linear": (f"{a}x + {b}y {sg}", lambda x, y: a * x + b * y + c, lambda x, y: f"{a}*{x} + {b}*{y} {sg}"),
            "product": (f"xy + {a}x {sg}", lambda x, y: x * y + a * x + c, lambda x, y: f"{x}*{y} + {a}*{x} {sg}"),
            "square": (f"x^2 - {b}y {sg}", lambda x, y: x * x - b * y + c, lambda x, y: f"{x}^2 - {b}*{y} {sg}")}
    text, f, show = defs[form]
    v = [rng.randint(2, 9) for _ in range(min(2 + d // 2, 4))]
    expr, acc, lines = str(v[0]), v[0], []
    for y in v[1:]:
        lines.append(f"{acc} {sym} {y} = {show(acc, y).strip()} = {f(acc, y)}")
        expr = f"({expr} {sym} {y})"
        acc = f(acc, y)
        if not 0 < acc < 3000:
            raise Retry
    return Puzzle(f"The operation {sym} is defined by x {sym} y = {text.strip()}. What is the value of {expr[1:-1]}? {ask(rng, 'number')}", str(acc), "\n".join(lines))


def symbol_equations(rng, d):
    items = rng.sample(["apple", "banana", "cherry", "mango", "star", "circle", "square", "triangle"], 2 if d == 1 else 3 if d <= 3 else 4)
    v = {x: rng.randint(2, 9 + 4 * d) for x in items}
    a = items[0]
    m = rng.randint(2, 4)
    eqs, lines = [f"{' + '.join([a] * m)} = {m * v[a]}"], [f"{a} = {m * v[a]} / {m} = {v[a]}"]
    for p, q in zip(items, items[1:]):
        t = rng.choice([1, 2])
        lhs = f"{p} + {' + '.join([q] * t)}"
        tot = v[p] + t * v[q]
        eqs.append(f"{lhs} = {tot}")
        lines.append(f"{q}: {tot} - {v[p]} = {tot - v[p]}" + (f", / {t} = {v[q]}" if t > 1 else ""))
    if d >= 2:
        eqs = rng.sample(eqs, len(eqs))
    x, y, z = items[-1], rng.choice(items), rng.choice(items)
    res = v[x] + v[y] * v[z]
    lines.append(f"{x} + {y} x {z} = {v[x]} + {v[y]} x {v[z]} = {v[x]} + {v[y] * v[z]} = {res}")
    return Puzzle(f"Each symbol stands for one number. {'; '.join(eqs)}. What is {x} + {y} x {z}? Multiply before adding. {ask(rng, 'number')}", str(res), "\n".join(lines))


def matrix(rng, d):
    k = rng.randint(1, 4)
    rules = [("the third number is the sum of the first two", lambda a, b: a + b, lambda a, b: f"{a} + {b}"),
             ("the third number is the product of the first two", lambda a, b: a * b, lambda a, b: f"{a} x {b}")]
    if d >= 2:
        rules += [(f"the third number is the sum of the first two, plus {k}", lambda a, b: a + b + k, lambda a, b: f"{a} + {b} + {k}"),
                  (f"the third number is the product of the first two, minus {k}", lambda a, b: a * b - k, lambda a, b: f"{a} x {b} - {k}")]
    if d >= 3:
        rules += [("the third number is the sum of the squares of the first two", lambda a, b: a * a + b * b, lambda a, b: f"{a}^2 + {b}^2"),
                  ("the third number is twice the first plus the second", lambda a, b: 2 * a + b, lambda a, b: f"2 x {a} + {b}")]
    rule, f, show = rng.choice(rules)
    rows = [(rng.randint(2, 9 + d), rng.randint(2, 9 + d)) for _ in range(3)]
    if len({r[0] for r in rows}) < 3 or any(a == b for a, b in rows):
        raise Retry
    txt = "; ".join(f"row {i + 1}: {a}, {b}, {f(a, b) if i < 2 else '?'}" for i, (a, b) in enumerate(rows))
    lines = [f"Row {i + 1}: {show(a, b)} = {f(a, b)}" for i, (a, b) in enumerate(rows)]
    return Puzzle(f"In this grid every row follows the same rule. {txt}. What number replaces the question mark? {ask(rng, 'number')}",
                  str(f(*rows[2])), "\n".join(lines[:2]) + f"\nRule: {rule}.\n{lines[2]}")
