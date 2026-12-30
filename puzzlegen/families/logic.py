"""Puzzle types that are not in the released data. They teach transferable moves (case analysis,
state tracking, elimination, counting) rather than guess at the hidden families."""
from itertools import combinations, product
from math import comb, factorial, gcd

from ..core import Puzzle, Retry, ask, join, names, num, NUMBER_WORDS


def truth_tellers(rng, d):
    """Knights and knaves; solved by assuming the first speaker's type and following through."""
    n = 2 if d == 1 else 3 if d <= 3 else 4
    who = names(rng, n)
    truth = [rng.random() < 0.5 for _ in who]
    say, tests = [], []
    for i, w in enumerate(who):
        j, k = (rng.sample([x for x in range(n) if x != i], 2) + [None])[:2] if n > 2 else (1 - i, None)
        opts = [(f"{who[j]} is a liar", lambda t, j=j: not t[j]), (f"{who[j]} always tells the truth", lambda t, j=j: t[j]),
                (f"{who[j]} and I are of the same type", lambda t, i=i, j=j: t[i] == t[j]),
                (f"{who[j]} and I are of different types", lambda t, i=i, j=j: t[i] != t[j])]
        if k is not None:
            opts += [(f"{who[j]} and {who[k]} are of the same type", lambda t, j=j, k=k: t[j] == t[k]),
                     (f"at least one of {who[j]} and {who[k]} is a liar", lambda t, j=j, k=k: not (t[j] and t[k]))]
        opts = [o for o in opts if o[1](truth) == truth[i]]
        s, f = rng.choice(opts)
        say.append(s)
        tests.append(f)
    ok = [t for t in product([True, False], repeat=n) if all(f(t) == t[i] for i, f in enumerate(tests))]
    if len(ok) != 1:
        raise Retry
    T = lambda b: "T" if b else "L"
    lines = [f"T = truth-teller, L = liar. A statement must be true for T and false for L. Order: {', '.join(who)}."]
    for t in product([True, False], repeat=n):
        bad = next((i for i, f in enumerate(tests) if f(t) != t[i]), None)
        lab = " ".join(map(T, t))
        lines.append(f"{lab}: fits all" if bad is None else
                     f"{lab}: {who[bad]} is {T(t[bad])} but the statement is {'true' if tests[bad](t) else 'false'}, no")
    text = f"On an island everyone is either a truth-teller, who always tells the truth, or a liar, who always lies. You meet {join(who)}. " + " ".join(
        f'{w} says, "{s[0].upper() + s[1:]}."' for w, s in zip(who, say))
    ones = [w for w, t in zip(who, truth) if t]
    if len(ones) == 1 and rng.random() < 0.6:
        return Puzzle(f"{text} Who is the only truth-teller? {ask(rng, 'name')}", ones[0], "\n".join(lines))
    if len(ones) == n - 1 and rng.random() < 0.6:
        liar = who[truth.index(False)]
        return Puzzle(f"{text} Who is the only liar? {ask(rng, 'name')}", liar, "\n".join(lines))
    return Puzzle(f"{text} How many of them are truth-tellers? {ask(rng, 'number')}", str(len(ones)), "\n".join(lines) + f"\nTruth-tellers: {len(ones)}.")


def culprit(rng, d):
    """One person did it and a known number of statements are true."""
    n = min(3 + (d + 1) // 2, 6)
    who = names(rng, n)
    st = []
    for i in range(n):
        j = rng.randrange(n)
        st.append((f"{'I' if i == j else who[j]} did it", lambda g, j=j: g == j) if rng.random() < 0.4 else
                  (f"{'I' if i == j else who[j]} did not do it", lambda g, j=j: g != j))
    counts = [sum(f(g) for _, f in st) for g in range(n)]
    g = rng.randrange(n)
    if counts.count(counts[g]) != 1:
        raise Retry
    c = counts[g]
    how = "Exactly one statement is true" if c == 1 else f"Exactly {NUMBER_WORDS[c]} statements are true" if c else "All the statements are false"
    lines = ["Test each suspect and count the true statements:"]
    for k in range(n):
        lines.append(f"{who[k]}: {', '.join('true' if f(k) else 'false' for _, f in st)} -> {counts[k]}{' fits' if counts[k] == c else ''}")
    return Puzzle(f"One of {join(who, 'or')} broke a window. " + " ".join(f'{w} said, "{s}."' for w, (s, _) in zip(who, st)) + f" {how}. Who broke the window? {ask(rng, 'name')}", who[g], "\n".join(lines))


THINGS = """artists bakers cyclists dancers engineers farmers gardeners historians inventors jugglers kayakers linguists
musicians nurses painters poets runners sailors teachers writers""".split()


def syllogism(rng, d):
    """Does the conclusion follow? Decided by following inclusion chains."""
    n = 3 + d // 2
    s = rng.sample(THINGS, n)
    last_neg = rng.random() < 0.4
    prem = [f"All {a} are {b}." for a, b in zip(s, s[1:])]
    if last_neg:
        prem[-1] = f"No {s[-2]} are {s[-1]}."
    i, j = sorted(rng.sample(range(n), 2))
    link = [f"{a} -> {b}" for a, b in zip(s[i:j], s[i + 1:j + 1])]
    neg = last_neg and j == n - 1
    form = rng.choice(["fwd", "rev", "no"])
    if form == "fwd":
        concl, yes = f"All {s[i]} are {s[j]}", not neg
    elif form == "rev":
        concl, yes = f"All {s[j]} are {s[i]}", False
    else:
        a, b = rng.sample([s[i], s[j]], 2)
        concl, yes = f"No {a} are {b}", neg
    if neg:
        why = f"Every one of the {s[i]} is in {s[j - 1]}, and no {s[j - 1]} are {s[j]}, so {s[i]} and {s[j]} never overlap."
    else:
        why = f"Following the chain {', '.join(link)}: all {s[i]} are {s[j]}."
    if form == "rev":
        why += " The reverse is not guaranteed: there may be other " + s[j] + "."
    if form == "no" and not neg:
        why += " So the two groups do overlap."
    prem = rng.sample(prem, len(prem)) if d >= 2 else prem
    return Puzzle(f"Assume each group has at least one member. {' '.join(prem)} Does it necessarily follow that: {concl}? {ask(rng, 'yesno')}", "Yes" if yes else "No",
                  f"{why}\nThe conclusion {'follows' if yes else 'does not follow'}.")


def sets(rng, d):
    a, b = rng.sample(["tea", "coffee", "chess", "football", "music", "hiking", "painting"], 2)
    x, y, z, w = (rng.randint(2, 15 + 5 * d) for _ in range(4))
    n = x + y + z + w
    A, B = x + z, y + z
    if d <= 2:
        return Puzzle(f"In a group of {n} people, {A} like {a}, {B} like {b} and {z} like both. How many like neither? {ask(rng, 'number')}", str(w),
                      f"At least one = {A} + {B} - {z} = {A + B - z}.\nNeither = {n} - {A + B - z} = {w}.")
    c = rng.choice(["yoga", "cricket", "cooking"])
    r = [rng.randint(1, 8 + 2 * d) for _ in range(8)]  # only a, b, c, ab, ac, bc, abc, none
    oa, ob, oc, ab, ac, bc, abc, none = r
    n, A, B, C = sum(r), oa + ab + ac + abc, ob + ab + bc + abc, oc + ac + bc + abc
    base = f"In a survey of {n} people, {A} like {a}, {B} like {b} and {C} like {c}. {ab + abc} like both {a} and {b}, {ac + abc} like both {a} and {c}, {bc + abc} like both {b} and {c}, "
    pairs = ab + ac + bc + 3 * abc
    if rng.random() < 0.5:
        u = A + B + C - pairs + abc
        return Puzzle(f"{base}and {abc} like all three. How many like none of the three? {ask(rng, 'number')}", str(none),
                      f"Union = {A} + {B} + {C} - {ab + abc} - {ac + abc} - {bc + abc} + {abc} = {u}.\nNone = {n} - {u} = {none}.")
    return Puzzle(f"{base}and {none} like none. How many like all three? {ask(rng, 'number')}", str(abc),
                  f"Union = {n} - {none} = {n - none}.\n{A} + {B} + {C} - {ab + abc} - {ac + abc} - {bc + abc} + all = {n - none}, so {A + B + C - pairs} + all = {n - none}.\nAll three = {abc}.")


def counting(rng, d):
    k = rng.choice(["shake", "row", "committee", "digits"] if d <= 2 else ["committee", "together", "digits", "grid", "row"])
    if k == "shake":
        n = rng.randint(4, 15)
        return Puzzle(f"At a party of {n} people, everyone shakes hands once with everyone else. How many handshakes are there? {ask(rng, 'number')}", str(comb(n, 2)),
                      f"Pairs = {n} x {n - 1} / 2 = {comb(n, 2)}.")
    if k == "row":
        n = rng.randint(3, 6)
        a, b = names(rng, 2)
        if d <= 2:
            return Puzzle(f"In how many ways can {n} people stand in a row? {ask(rng, 'number')}", str(factorial(n)), f"{' x '.join(map(str, range(n, 0, -1)))} = {factorial(n)}.")
        return Puzzle(f"{n} people, including {a}, stand in a row. In how many orders is {a} not at either end? {ask(rng, 'number')}", str((n - 2) * factorial(n - 1)),
                      f"{a} has {n} - 2 = {n - 2} places. The other {n - 1} people can be ordered in {factorial(n - 1)} ways.\n{n - 2} x {factorial(n - 1)} = {(n - 2) * factorial(n - 1)}.")
    if k == "together":
        n = rng.randint(4, 7)
        a, b = names(rng, 2)
        t = 2 * factorial(n - 1)
        apart = d >= 4
        r = factorial(n) - t if apart else t
        return Puzzle(f"{n} people, including {a} and {b}, stand in a row. In how many orders are {a} and {b} {'not ' if apart else ''}next to each other? {ask(rng, 'number')}", str(r),
                      f"Treat {a} and {b} as one block: {n - 1} objects, {factorial(n - 1)} orders, times 2 inside the block = {t}." + (f"\nAll orders = {factorial(n)}. Apart = {factorial(n)} - {t} = {r}." if apart else ""))
    if k == "committee":
        m, w = rng.randint(3, 7), rng.randint(3, 7)
        x, y = rng.randint(1, 3), rng.randint(1, 3)
        if d <= 2:
            return Puzzle(f"In how many ways can {x + 1} books be chosen from {m + 1} different books? {ask(rng, 'number')}", str(comb(m + 1, x + 1)), f"C({m + 1}, {x + 1}) = {comb(m + 1, x + 1)}.")
        if d <= 4:
            return Puzzle(f"A team of {x} men and {y} women is chosen from {m} men and {w} women. How many teams are possible? {ask(rng, 'number')}", str(comb(m, x) * comb(w, y)),
                          f"C({m}, {x}) = {comb(m, x)} and C({w}, {y}) = {comb(w, y)}.\nProduct = {comb(m, x) * comb(w, y)}.")
        s = x + y
        r = comb(m + w, s) - comb(m, s)
        return Puzzle(f"A committee of {s} is chosen from {m} men and {w} women. How many committees have at least one woman? {ask(rng, 'number')}", str(r),
                      f"All: C({m + w}, {s}) = {comb(m + w, s)}. All men: C({m}, {s}) = {comb(m, s)}.\n{comb(m + w, s)} - {comb(m, s)} = {r}.")
    if k == "digits":
        ds = sorted(rng.sample(range(1, 10), min(3 + d // 2, 5)))
        n = len(ds)
        even = d >= 2 and any(x % 2 == 0 for x in ds)
        if even:
            e = sum(x % 2 == 0 for x in ds)
            r = e * (n - 1) * (n - 2)
            return Puzzle(f"How many even 3-digit numbers can be formed from the digits {join(map(str, ds))} without repeating a digit? {ask(rng, 'number')}", str(r),
                          f"Last digit: {e} even choice{'s' * (e != 1)}. Then {n - 1} choices and {n - 2} choices.\n{e} x {n - 1} x {n - 2} = {r}.")
        r = n * (n - 1) * (n - 2)
        return Puzzle(f"How many 3-digit numbers can be formed from the digits {join(map(str, ds))} without repeating a digit? {ask(rng, 'number')}", str(r), f"{n} x {n - 1} x {n - 2} = {r}.")
    r, c = rng.randint(2, 5), rng.randint(2, 5)
    return Puzzle(f"An ant walks along grid lines from the bottom-left to the top-right corner of a {r} by {c} grid of squares, moving only right or up. How many different paths are there? {ask(rng, 'number')}", str(comb(r + c, r)),
                  f"Each path has {r + c} moves, {r} of one kind: C({r + c}, {r}) = {comb(r + c, r)}.")


def probability(rng, d):
    r, b, g = rng.randint(2, 7), rng.randint(2, 7), rng.randint(1, 5)
    n = r + b + g
    bag = f"A bag has {r} red, {b} blue and {g} green balls."
    if d <= 2:
        return Puzzle(f"{bag} One ball is drawn at random. What is the probability that it is not red? {ask(rng, 'decimal')}", num((b + g) / n),
                      f"Not red: {b} + {g} = {b + g} of {n}.\n{b + g} / {n} = {num((b + g) / n)}.")
    same = rng.random() < 0.5
    pairs = comb(n, 2)
    s = comb(r, 2) + comb(b, 2) + comb(g, 2)
    f = s if same else pairs - s
    return Puzzle(f"{bag} Two balls are drawn together at random. What is the probability that they have {'the same colour' if same else 'different colours'}? {ask(rng, 'decimal')}", num(f / pairs),
                  f"All pairs: C({n}, 2) = {pairs}.\nSame colour: {comb(r, 2)} + {comb(b, 2)} + {comb(g, 2)} = {s}." + ("" if same else f"\nDifferent: {pairs} - {s} = {f}.") + f"\n{f} / {pairs} = {num(f / pairs)}.")


def tracking(rng, d):
    """Objects change hands or places; keep the state after every move."""
    n = min(3 + d // 2, 5)
    who = names(rng, n)
    obj = rng.sample(["ball", "book", "coin", "key", "pen", "ring", "cup"], n)
    have = list(obj)
    text, lines = [], [", ".join(f"{w}: {o}" for w, o in zip(who, have))]
    for _ in range(2 + 2 * d if d < 5 else 9):
        i, j = rng.sample(range(n), 2)
        if rng.random() < 0.75 or d < 3:
            have[i], have[j] = have[j], have[i]
            text.append(f"{who[i]} and {who[j]} swap what they hold.")
        else:
            have = [have[-1]] + have[:-1]
            text.append(f"Everyone passes what they hold to the next person in the order {', '.join(who)}, and {who[-1]} passes to {who[0]}.")
        lines.append("-> " + ", ".join(f"{w}: {o}" for w, o in zip(who, have)))
    start = join([f"{w} has the {o}" for w, o in zip(who, obj)])
    i = rng.randrange(n)
    if rng.random() < 0.5:
        return Puzzle(f"At first {start}. {' '.join(text)} Who has the {have[i]} now? {ask(rng, 'name')}", who[i], "\n".join(lines))
    return Puzzle(f"At first {start}. {' '.join(text)} What does {who[i]} have now? {ask(rng, 'word')}", have[i], "\n".join(lines))


def selection(rng, d):
    """Choose a team under if-then rules; the surviving choice is found by elimination."""
    n = 4 if d <= 2 else 5 if d <= 4 else 6
    k = n // 2 if d <= 2 else rng.choice([2, 3])
    who = names(rng, n)
    truth = set(rng.sample(range(n), k))
    rules = []
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            rules.append((f"If {who[a]} is chosen, {who[b]} is also chosen.", lambda s, a=a, b=b: a not in s or b in s))
            if a < b:
                rules += [(f"{who[a]} and {who[b]} cannot both be chosen.", lambda s, a=a, b=b: not (a in s and b in s)),
                          (f"At least one of {who[a]} and {who[b]} is chosen.", lambda s, a=a, b=b: a in s or b in s)]
    rules = [r for r in rng.sample(rules, len(rules)) if r[1](truth)]
    left, used = [set(c) for c in combinations(range(n), k)], []
    ini = lambda s: "".join(who[i][0] for i in sorted(s))
    lines = [f"Teams of {k} by initials: {' '.join(map(ini, left))}"]
    for t, f in rules:
        keep = [s for s in left if f(s)]
        if len(keep) < len(left):
            used.append(t)
            left = keep
            lines.append(f"Rule {len(used)} leaves: {' '.join(map(ini, left))}")
        if len(left) == 1:
            break
    if left != [truth] or len(used) > 5:
        raise Retry
    text = f"Exactly {NUMBER_WORDS[k]} of {join(who)} are chosen for a team. " + " ".join(f"{i + 1}. {t}" for i, t in enumerate(used))
    x = rng.randrange(n)
    others = sorted(truth - {x})
    if x in truth and len(others) == 1:
        return Puzzle(f"{text} Who is chosen along with {who[x]}? {ask(rng, 'name')}", who[others[0]], "\n".join(lines) + f"\nTeam: {join(who[i] for i in sorted(truth))}.")
    return Puzzle(f"{text} Is {who[x]} chosen? {ask(rng, 'yesno')}", "Yes" if x in truth else "No", "\n".join(lines) + f"\nTeam: {join(who[i] for i in sorted(truth))}.")


def digit_number(rng, d):
    """Find a number from facts about its digits, by listing and filtering."""
    n = 2 if d <= 3 else 3
    x = rng.randint(10 ** (n - 1), 10 ** n - 1)
    ds = list(map(int, str(x)))
    facts = [(f"The sum of its digits is {sum(ds)}.", lambda y: sum(map(int, str(y))) == sum(ds))]
    if n == 2:
        if ds[0] != ds[1]:
            diff = x - int(str(x)[::-1])
            facts.append((f"Reversing its digits makes it {abs(diff)} {'smaller' if diff > 0 else 'larger'}.", lambda y: y - int(str(y)[::-1]) == diff))
    else:
        facts.append((f"Its hundreds digit is {ds[0]}.", lambda y: y // 100 == ds[0]))
        facts.append((f"Its units digit is {abs(ds[2] - ds[1])} {'more' if ds[2] >= ds[1] else 'less'} than its tens digit.", lambda y: y % 10 - y // 10 % 10 == ds[2] - ds[1]))
    for m in rng.sample([3, 4, 5, 7, 8, 9, 11], 7):
        if x % m == 0:
            facts.insert(1, (f"It is divisible by {m}.", lambda y, m=m: y % m == 0))
            break
    first, rest = facts[0], rng.sample(facts[1:], len(facts) - 1)
    if n == 3:
        h = next(f for f in rest if f[0].startswith("Its hundreds"))
        rest.remove(h)
        cand = [y for y in range(100, 1000) if first[1](y) and h[1](y)]
        lines = [f"Hundreds digit {ds[0]} and digit sum {sum(ds)}: {' '.join(map(str, cand))}"]
        used = [first[0], h[0]]
    else:
        cand = [y for y in range(10, 100) if first[1](y)]
        lines = [f"Digit sum {sum(ds)}: {' '.join(map(str, cand))}"]
        used = [first[0]]
    for t, f in rest:
        keep = [y for y in cand if f(y)]
        if len(keep) < len(cand):
            used.append(t)
            cand = keep
            lines.append(f"{t[:-1]}: {' '.join(map(str, cand))}")
        if len(cand) == 1:
            break
    if cand != [x] or len(lines) < 2:
        raise Retry
    return Puzzle(f"I am thinking of a {'two' if n == 2 else 'three'}-digit number. {' '.join(used)} What is the number? {ask(rng, 'number')}", str(x), "\n".join(lines))


def coins(rng, d):
    a, b = rng.sample([1, 2, 5, 10, 20], 2)
    x, y = rng.randint(2, 6 + 4 * d), rng.randint(2, 6 + 4 * d)
    n, v = x + y, a * x + b * y
    a, b, x, y = (a, b, x, y) if a < b else (b, a, y, x)
    k = rng.choice([f"₹{a}", f"₹{b}"])
    return Puzzle(f"A box contains {n} coins, each worth ₹{a} or ₹{b}. Their total value is ₹{v}. How many {k} coins are there? {ask(rng, 'number')}", str(x if k == f"₹{a}" else y),
                  f"If all were ₹{a}: {n} x {a} = {n * a}. Extra value: {v} - {n * a} = {v - n * a}.\nEach ₹{b} coin adds {b - a}: {v - n * a} / {b - a} = {y} coins of ₹{b}.\n₹{a} coins: {n} - {y} = {x}.")


def grid_robot(rng, d):
    n = 5 + d
    x, y = rng.randint(1, n), rng.randint(1, n)
    text, lines = [], [f"Start ({x}, {y})."]
    text.append(f"A robot is on a {n} by {n} board at column {x}, row {y}. Columns count from the left and rows from the bottom, both from 1. A move that would leave the board is stopped at the edge.")
    for _ in range(3 + d):
        m, k = rng.choice(["up", "down", "left", "right"]), rng.randint(1, 4)
        dx, dy = dict(up=(0, 1), down=(0, -1), left=(-1, 0), right=(1, 0))[m]
        nx, ny = min(n, max(1, x + dx * k)), min(n, max(1, y + dy * k))
        lines.append(f"{m} {k}: ({nx}, {ny})" + (" stopped at the edge" if (nx, ny) != (x + dx * k, y + dy * k) else ""))
        x, y = nx, ny
        text.append(f"It moves {k} {m}.")
    q = rng.choice(["column", "row"])
    return Puzzle(f"{' '.join(text)} In which {q} does it end? {ask(rng, 'number')}", str(x if q == "column" else y), "\n".join(lines) + f"\nThe {q} is {x if q == 'column' else y}.")


def painted_cube(rng, d):
    n = rng.randint(3, 4 + d)
    k = rng.choice([0, 1, 2, 3])
    f = {3: (8, "corners: always 8"), 2: (12 * (n - 2), f"12 edges x ({n} - 2) = {12 * (n - 2)}"),
         1: (6 * (n - 2) ** 2, f"6 faces x ({n} - 2)^2 = 6 x {(n - 2) ** 2} = {6 * (n - 2) ** 2}"),
         0: ((n - 2) ** 3, f"inside cube of side {n} - 2 = {n - 2}: {n - 2}^3 = {(n - 2) ** 3}")}[k]
    s = rng.randint(1, 3)
    return Puzzle(f"A wooden cube of side {n * s} cm is painted on all faces and cut into cubes of side {s} cm. How many small cubes have {'no' if k == 0 else 'exactly ' + NUMBER_WORDS[k]} painted face{'' if k == 1 else 's'}? {ask(rng, 'number')}",
                  str(f[0]), f"Small cubes per edge: {n * s} / {s} = {n}.\n{f[1]}.")


def tournament(rng, d):
    """Points tables: a missing result found from totals."""
    n = 3 if d <= 2 else 4
    t = names(rng, n)
    pts, w, dr = {x: 0 for x in t}, 3 if rng.random() < 0.5 else 2, 1
    games = []
    for a, b in combinations(t, 2):
        r = rng.choice("WLD")
        games.append((a, b, r))
        pts[a] += {"W": w, "D": dr, "L": 0}[r]
        pts[b] += {"L": w, "D": dr, "W": 0}[r]
    lines, run = [f"Win {w}, draw 1, loss 0."], {x: 0 for x in t}
    text = []
    for a, b, r in games:
        run[a] += {"W": w, "D": 1, "L": 0}[r]
        run[b] += {"L": w, "D": 1, "W": 0}[r]
        s = f"{a} beat {b}" if r == "W" else f"{b} beat {a}" if r == "L" else f"{a} and {b} drew"
        text.append(s + ".")
        lines.append(f"{s}: {a} {run[a]}, {b} {run[b]}")
    lines.append("Totals: " + ", ".join(f"{x} {run[x]}" for x in t))
    best = max(pts.values())
    top = [x for x in t if pts[x] == best]
    intro = f"{join(t)} play a chess league in which each pair meets once. A win earns {w} points, a draw 1 and a loss 0. {' '.join(text)}"
    if len(top) == 1 and rng.random() < 0.6:
        return Puzzle(f"{intro} Who finishes with the most points? {ask(rng, 'name')}", top[0], "\n".join(lines))
    x = rng.choice(t)
    return Puzzle(f"{intro} How many points does {x} have? {ask(rng, 'number')}", str(pts[x]), "\n".join(lines))


def jugs(rng, d):
    """Two-jug measuring; the trace is the shortest pour sequence, found by search."""
    a, b = sorted(rng.sample(range(2, 6 + d), 2))
    if gcd(a, b) != 1:
        raise Retry
    goal = rng.randint(1, b - 1)
    prev, order = {(0, 0): None}, [(0, 0)]
    end = None
    for s in order:
        if goal in s:
            end = s
            break
        x, y = s
        p, q = min(x, b - y), min(y, a - x)
        for nx, how in [((a, y), f"fill the {a}-litre jug"), ((x, b), f"fill the {b}-litre jug"), ((0, y), f"empty the {a}-litre jug"), ((x, 0), f"empty the {b}-litre jug"),
                        ((x - p, y + p), f"pour {a} into {b}"), ((x + q, y - q), f"pour {b} into {a}")]:
            if nx not in prev:
                prev[nx] = (s, how)
                order.append(nx)
    steps = []
    while end and prev[end]:
        steps.append((end, prev[end][1]))
        end = prev[end][0]
    if not 2 <= len(steps) <= 3 + d:
        raise Retry
    steps.reverse()
    return Puzzle(f"You have an unmarked {a}-litre jug and an unmarked {b}-litre jug, both empty, and a tap. Filling a jug, emptying a jug, or pouring from one to the other until one is full or empty each count as one step. What is the least number of steps to have exactly {goal} litre{'s' * (goal != 1)} in one of the jugs? {ask(rng, 'number')}",
                  str(len(steps)), f"State = ({a}-litre jug, {b}-litre jug), start (0, 0).\n" + "\n".join(f"{i + 1}. {h}: ({s[0]}, {s[1]})" for i, (s, h) in enumerate(steps)) + f"\n{goal} litre{'s' * (goal != 1)} after {len(steps)} steps, and no shorter sequence reaches it.")


def odd_one_out(rng, d):
    kind = rng.choice(["mult", "square", "prime"] if d <= 2 else ["mult", "square", "prime", "digit", "cube"])
    primes = [p for p in range(11, 98) if all(p % q for q in range(2, 10))]
    if kind == "mult":
        m = rng.choice([6, 7, 8, 9, 11, 12, 13])
        good, why = [m * i for i in rng.sample(range(2, 15), 4)], f"multiples of {m}"
        bad = m * rng.randint(3, 14) + rng.randint(1, m - 1)
        note = f"{bad} = {m} x {bad // m} + {bad % m}"
    elif kind == "square":
        good, why = [i * i for i in rng.sample(range(4, 16), 4)], "perfect squares"
        r = rng.randint(4, 15)
        bad = r * r + rng.choice([1, 2, 3, -1, -2])
        note = f"{bad} lies next to {r}^2 = {r * r}"
    elif kind == "cube":
        good, why = [i ** 3 for i in rng.sample(range(2, 11), 4)], "perfect cubes"
        r = rng.randint(3, 9)
        bad = r ** 3 + rng.choice([1, 2, -1, -2])
        note = f"{bad} lies next to {r}^3 = {r ** 3}"
    elif kind == "prime":
        good, why = rng.sample(primes, 4), "prime numbers"
        p, q = rng.choice([(3, 17), (7, 13), (3, 19), (7, 7), (3, 29), (7, 11), (3, 13), (3, 31)])
        bad, note = p * q, f"{p * q} = {p} x {q}"
    else:
        s = rng.randint(8, 14)
        pool = [x for x in range(100, 1000) if sum(map(int, str(x))) == s]
        good, why = rng.sample(pool, 4), f"numbers with digit sum {s}"
        bad = rng.randint(100, 999)
        note = f"the digits of {bad} add to {sum(map(int, str(bad)))}"
        if sum(map(int, str(bad))) == s:
            raise Retry
    if bad in good:
        raise Retry
    al = rng.sample(good + [bad], 5)
    return Puzzle(f"Four of these numbers share a property and one does not: {', '.join(map(str, al))}. Which is the odd one out? {ask(rng, 'number')}", str(bad),
                  f"{', '.join(map(str, sorted(good)))} are {why}.\n{note}, so it does not fit.")
