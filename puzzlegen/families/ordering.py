"""Order puzzles on the bounded-frontier engine: rows, circles, day schedules, rankings, floors."""
from ..core import DAYS, MONTHS, NUMBER_WORDS, Puzzle, ask, join, names, ordinal
from ..slots import Clue, choose_clues, trace

TASKS = """Biology Chemistry Physics History Geography Economics Maths English Music Drama Robotics
Yoga Pottery Astronomy Zoology""".split()
BOOKS = """Atlas Biography Cookbook Dictionary Encyclopedia Fable Grammar Handbook Journal Novel
Poetry Thriller""".split()


def _size(d, lo=4):
    return min(lo + (d + 1) // 2, 7) if d < 5 else 7


def _build(rng, d, items, group, words, n, extra=(), circular=False):
    """Make clues for a hidden order. `words` maps clue kinds to lists of templates."""
    pos = {x: i for i, x in enumerate(items)}
    V = lambda x: (group, x)
    pool = []

    def add(kind, vars_, test, **kw):
        if words.get(kind):
            pool.append(Clue(tuple(V(v) for v in vars_), test, rng.choice(words[kind]).format(**kw)))

    gap = (lambda a, b: min((a - b) % n, (b - a) % n)) if circular else (lambda a, b: abs(a - b))
    for a in items:
        i = pos[a]
        if not circular:
            add("at", [a], lambda s, i=i: s == i, a=a, p=words["pos"](i))
            j = rng.choice([k for k in range(n) if k != i])
            add("not_at", [a], lambda s, j=j: s != j, a=a, p=words["pos"](j))
            if i in (0, n - 1):
                add("end", [a], lambda s: s in (0, n - 1), a=a)
            else:
                add("not_end", [a], lambda s: s not in (0, n - 1), a=a)
        for b in items:
            if a == b:
                continue
            k = gap(i, pos[b])
            step = (pos[b] - i) % n if circular else pos[b] - i
            if step == 1:
                add("next", [a, b], (lambda s, t: (t - s) % n == 1) if circular else (lambda s, t: t - s == 1), a=a, b=b)
            if step == 2:
                add("next2", [a, b], (lambda s, t: (t - s) % n == 2) if circular else (lambda s, t: t - s == 2), a=a, b=b)
            if not circular and pos[b] > i:
                add("before", [a, b], lambda s, t: s < t, a=a, b=b)
            if a < b:
                if k == 1:
                    add("adjacent", [a, b], lambda s, t: gap(s, t) == 1, a=a, b=b)
                else:
                    add("not_adjacent", [a, b], lambda s, t: gap(s, t) != 1, a=a, b=b)
                    if circular and n % 2 == 0 and k == n // 2:
                        add("opposite", [a, b], lambda s, t: gap(s, t) == n // 2, a=a, b=b)
                    elif not circular:
                        kk = k - 1
                        add("between", [a, b], lambda s, t, k=k: gap(s, t) == k, a=a, b=b,
                            k=NUMBER_WORDS[kk], are="is" if kk == 1 else "are", person="person" if kk == 1 else "people", s="" if kk == 1 else "s")
    # Harder puzzles get fewer direct placements.
    if d >= 3:
        direct = [c for c in pool if len(c.vars) == 1]
        keep = set(map(id, rng.sample(direct, min(len(direct), 2))))
        pool = [c for c in pool if len(c.vars) > 1 or id(c) in keep]
    groups = {group: [V(x) for x in items]}
    fixed = {V(rng.choice(items)): 0} if circular else None
    clues = choose_clues(rng, pool, groups, n, fixed)
    rng.shuffle(clues)

    def render(p):
        inv = {s: v[1] for v, s in p.items()}
        return " ".join(inv.get(s, "_") for s in range(n))

    sol, final = trace(clues, groups, n, render, fixed, width=4 + d)
    if fixed:  # rotate the hidden order so that it matches the fixed start
        items = [next(v[1] for v, s in final.items() if s == i) for i in range(n)]
    assert [next(v[1] for v, s in final.items() if s == i) for i in range(n)] == items
    return clues, sol, items


def _finish(rng, intro, clues, sol, legend, question, answer, kind, why):
    if rng.random() < 0.6:
        body = " ".join(f"{i + 1}. {c.text}" for i, c in enumerate(clues))
    else:
        body = " ".join(c.text for c in clues)
    return Puzzle(f"{intro} {body} {question} {ask(rng, kind)}", answer, f"{legend}\n{sol}\n{why}")


ROW = {
    "pos": lambda i: f"{ordinal(i + 1)} from the left end",
    "at": ["{a} sits {p}.", "{a} is {p}.", "The seat {p} is taken by {a}."],
    "not_at": ["{a} is not {p}.", "{a} does not sit {p}."],
    "end": ["{a} sits at one of the ends.", "{a} occupies an extreme end of the row."],
    "not_end": ["{a} is not at either end.", "{a} does not sit at an end of the row."],
    "next": ["{b} is seated immediately to {a}'s right.", "{a} sits immediately to the left of {b}.",
             "{b} is just to the right of {a}."],
    "next2": ["{b} sits second to the right of {a}.", "{a} is second to the left of {b}."],
    "before": ["{a} sits somewhere to the left of {b}.", "{b} is somewhere to the right of {a}."],
    "adjacent": ["{a} is an immediate neighbour of {b}.", "{a} and {b} sit next to each other."],
    "not_adjacent": ["{a} and {b} are not neighbours.", "{a} does not sit next to {b}."],
    "between": ["There {are} exactly {k} {person} between {a} and {b}.", "The number of people sitting between {a} and {b} is {k}."],
}


def seating_row(rng, d):
    n = _size(d)
    clues, sol, order = _build(rng, d, names(rng, n), "p", ROW, n)
    face = rng.choice(["north", "south"])
    intro = rng.choice([
        f"{NUMBER_WORDS[n].capitalize()} friends, {join(rng.sample(order, n))}, sit in a row of {n} seats, all facing {face}. "
        "Left and right are from the point of view of the people seated.",
        f"{join(rng.sample(order, n))} are seated in a single row of {n} chairs facing {face}. Left and right are as seen by those seated."])
    legend = "Seats left to right, as the sitters see them:"
    i = rng.randrange(n)
    q = rng.randrange(4)
    if q == 0:
        side = rng.choice(["left", "right"])
        k = i + 1 if side == "left" else n - i
        where = f"at the {side} end" if k == 1 else f"{ordinal(k)} from the {side} end"
        return _finish(rng, intro, clues, sol, legend, f"Who sits {where}?", order[i], "name",
                       f"Seat {k} from the {side} is {order[i]}.")
    if q == 1 and i + 1 < n:
        a, b = order[i], order[i + 1]
        if rng.random() < 0.5:
            return _finish(rng, intro, clues, sol, legend, f"Who sits immediately to the right of {a}?", b, "name",
                           f"Right of {a} is {b}.")
        return _finish(rng, intro, clues, sol, legend, f"Who is immediately to the left of {b}?", a, "name", f"Left of {b} is {a}.")
    j = rng.randrange(n)
    if q == 2 and abs(i - j) > 1:
        k = abs(i - j) - 1
        return _finish(rng, intro, clues, sol, legend, f"How many people sit between {order[i]} and {order[j]}?", str(k),
                       "number", f"{order[i]} is in seat {i + 1} and {order[j]} in seat {j + 1}: {abs(i - j)} - 1 = {k} between.")
    return _finish(rng, intro, clues, sol, legend, f"What is {order[i]}'s position counting from the left end?", str(i + 1),
                   "number", f"{order[i]} is in seat {i + 1}.")


CIRCLE = {
    "next": ["{b} sits immediately to the left of {a}.", "{a} is just to the right of {b}."],
    "next2": ["{b} sits second to the left of {a}.", "{a} is second to the right of {b}."],
    "adjacent": ["{a} and {b} are neighbours.", "{a} sits next to {b}."],
    "not_adjacent": ["{a} is not next to {b}.", "{a} and {b} are not neighbours."],
    "opposite": ["{a} sits directly opposite {b}.", "{a} and {b} face each other across the table."],
}


def seating_circle(rng, d):
    n = _size(d, 4)
    clues, sol, order = _build(rng, d, names(rng, n), "p", CIRCLE, n, circular=True)
    shape = rng.choice(["round table", "circular table"])
    intro = (f"{join(rng.sample(order, n))} sit around a {shape}, evenly spaced and all facing the centre.")
    legend = "Seats clockwise. Facing the centre, each person's left is the next seat clockwise:"
    i = rng.randrange(n)
    a, kind = order[i], rng.randrange(3)
    if kind == 0 and n % 2 == 0:
        b = order[(i + n // 2) % n]
        return _finish(rng, intro, clues, sol, legend, f"Who sits opposite {a}?", b, "name", f"{n // 2} seats from {a} is {b}.")
    k = rng.choice([1, 2])
    side = rng.choice(["left", "right"])
    b = order[(i + (k if side == "left" else -k)) % n]
    how = "immediately" if k == 1 else "second"
    return _finish(rng, intro, clues, sol, legend, f"Who sits {how} to the {side} of {a}?", b, "name",
                   f"{'Clockwise' if side == 'left' else 'Anticlockwise'} {k} from {a} is {b}.")


def schedule(rng, d):
    n = _size(d, 4)
    use_days = n <= 7 and rng.random() < 0.65
    start = rng.randrange(0, 8 - n) if use_days else rng.randrange(0, 13 - n)
    slots = (DAYS if use_days else MONTHS)[start:start + n]
    unit = "day" if use_days else "month"
    people = rng.random() < 0.4
    items = names(rng, n) if people else rng.sample(TASKS, n)
    noun = rng.choice(["talk", "presentation"]) if people else rng.choice(["class", "exam", "workshop"])
    s = (lambda x: f"{x}'s {noun}") if people else (lambda x: f"the {x} {noun}")
    A, B = s("{a}"), s("{b}")
    cap = lambda t: t[0].upper() + t[1:] if not t.startswith("{") else t
    on = "on" if use_days else "in"
    words = {
        "pos": lambda i: slots[i],
        "at": [f"{cap(A)} is {on} {{p}}.", f"{{p}} is the {unit} of {A}."],
        "not_at": [f"{cap(A)} is not {on} {{p}}."],
        "end": [f"{cap(A)} is either first or last."],
        "not_end": [f"{cap(A)} is neither first nor last."],
        "next": [f"{cap(B)} is held the {unit} right after {A}.", f"{cap(A)} is exactly one {unit} before {B}."],
        "next2": [f"{cap(B)} is exactly two {unit}s after {A}."],
        "before": [f"{cap(A)} takes place some time before {B}.", f"{cap(B)} is later than {A}."],
        "adjacent": [f"{cap(A)} and {B} are on consecutive {unit}s."] if use_days else [f"{cap(A)} and {B} are in consecutive months."],
        "not_adjacent": [f"{cap(A)} and {B} are not {on} consecutive {unit}s."],
        "between": [f"There {{are}} exactly {{k}} {unit}{{s}} between {A} and {B}."],
    }
    clues, sol, order = _build(rng, d, items, "t", words, n)
    what = f"{n} {'people each give one ' + noun if people else noun + ('es' if noun == 'class' else 's')}"
    intro = (f"{cap(what)} ({join(rng.sample(order, n))}) {'on' if people else 'are held on'} different {unit}s from "
             f"{slots[0]} to {slots[-1]}, one per {unit}.")
    legend = f"Slots: {' '.join(slots)}"
    i = rng.randrange(n)
    if rng.random() < 0.5:
        if use_days:
            return _finish(rng, intro, clues, sol, legend, f"On which day is {s(order[i])}?", slots[i], "day",
                           f"{order[i]} is in slot {i + 1}, {slots[i]}.")
        return _finish(rng, intro, clues, sol, legend, f"In which month is {s(order[i])}?", slots[i], "date",
                       f"{order[i]} is in slot {i + 1}, {slots[i]}.")
    q = f"Who presents {on} {slots[i]}?" if people else f"Which subject is {on} {slots[i]}?"
    return _finish(rng, intro, clues, sol, legend, q, order[i], "name" if people else "word",
                   f"{slots[i]} is slot {i + 1}: {order[i]}.")


COMPARE = [("taller", "shorter", "tallest", "shortest"), ("older", "younger", "oldest", "youngest"),
           ("heavier", "lighter", "heaviest", "lightest"), ("faster", "slower", "fastest", "slowest"),
           ("richer", "poorer", "richest", "poorest")]


def ranking(rng, d):
    n = _size(d, 4)
    more, less, most, least = rng.choice(COMPARE)
    words = {
        "pos": lambda i: f"{ordinal(i + 1)} {most}" if i else most,
        "at": ["{a} is the {p}."], "not_at": ["{a} is not the {p}."],
        "end": [f"{{a}} is either the {most} or the {least}."],
        "not_end": [f"{{a}} is neither the {most} nor the {least}."],
        "next": [f"{{b}} comes immediately after {{a}} when they are listed from {most} to {least}."],
        "before": [f"{{a}} is {more} than {{b}}.", f"{{b}} is {less} than {{a}}.", f"{{b}} is not as {'tall old heavy fast rich'.split()[[c[0] for c in COMPARE].index(more)]} as {{a}}."],
        "between": ["Exactly {k} {person} {are} ranked between {a} and {b}."],
    }
    clues, sol, order = _build(rng, d, names(rng, n), "p", words, n)
    intro = f"{join(rng.sample(order, n))} are compared, and no two of them are equal."
    legend = f"Order from {most} to {least}:"
    i = rng.randrange(n)
    end, k = rng.choice([(most, i + 1), (least, n - i)])
    return _finish(rng, intro, clues, sol, legend, f"Who is the {end if k == 1 else ordinal(k) + ' ' + end}?", order[i], "name",
                   f"Number {k} from the {end} is {order[i]}.")


def floors(rng, d):
    n = _size(d, 4)
    stack = rng.random() < 0.4
    items = rng.sample(BOOKS, n) if stack else names(rng, n)
    low = "from the bottom"
    if stack:
        words = {"pos": lambda i: f"{ordinal(i + 1)} {low}", "at": ["The {a} is {p}."], "not_at": ["The {a} is not {p}."],
                 "end": ["The {a} is at the very top or the very bottom."], "not_end": ["The {a} is neither at the top nor at the bottom."],
                 "next": ["The {b} lies directly on top of the {a}.", "The {a} is directly under the {b}."],
                 "before": ["The {a} is somewhere below the {b}.", "The {b} is higher in the pile than the {a}."],
                 "adjacent": ["The {a} and the {b} touch each other."],
                 "between": ["The number of books between the {a} and the {b} is {k}."]}
        intro = f"{n} books ({join(sorted(items))}) are stacked in a single pile."
        legend = "Pile from bottom to top:"
    else:
        words = {"pos": lambda i: f"floor {i + 1}", "at": ["{a} lives on {p}."], "not_at": ["{a} does not live on {p}."],
                 "end": ["{a} lives on the top or the bottom floor."], "not_end": ["{a} lives on neither the top nor the bottom floor."],
                 "next": ["{b} lives directly above {a}.", "{a} lives on the floor just below {b}."],
                 "before": ["{a} lives on a lower floor than {b}.", "{b} lives somewhere above {a}."],
                 "adjacent": ["{a} and {b} live on adjacent floors."],
                 "not_adjacent": ["{a} and {b} do not live on adjacent floors."],
                 "between": ["There {are} exactly {k} floor{s} between {a}'s and {b}'s."]}
        intro = f"{join(rng.sample(items, n))} live in a {n}-storey building, one person per floor. Floor 1 is the lowest."
        legend = f"Floors 1 to {n}:"
    clues, sol, order = _build(rng, d, items, "p", words, n)
    i = rng.randrange(n)
    if stack:
        side = rng.choice(["top", "bottom"])
        k = i + 1 if side == "bottom" else n - i
        return _finish(rng, intro, clues, sol, legend, f"Which book is {'at' if k == 1 else ordinal(k) + ' from'} the {side}?",
                       order[i], "word", f"Number {k} from the {side} is {order[i]}.")
    if rng.random() < 0.5:
        return _finish(rng, intro, clues, sol, legend, f"On which floor does {order[i]} live?", str(i + 1), "number",
                       f"{order[i]} is on floor {i + 1}.")
    return _finish(rng, intro, clues, sol, legend, f"Who lives on floor {i + 1}?", order[i], "name", f"Floor {i + 1}: {order[i]}.")
