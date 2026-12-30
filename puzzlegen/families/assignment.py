"""Attribute-matching ("zebra") puzzles on the frontier engine: who has which job, drink, city."""
from ..core import Puzzle, ask, join, names
from ..slots import Clue, choose_clues, trace

ATTRS = {
    "job": ("works as the {v}", "the {v}", "doctor pilot chef lawyer teacher painter engineer".split(), "What is {p}'s job?"),
    "drink": ("drinks {v}", "the {v} drinker", "tea coffee milk juice water cocoa lassi".split(), "Which drink does {p} have?"),
    "city": ("lives in {v}", "the person from {v}", "Delhi Mumbai Chennai Pune Jaipur Kochi Surat".split(), "In which city does {p} live?"),
    "pet": ("owns the {v}", "the owner of the {v}", "cat dog parrot rabbit turtle hamster goldfish".split(), "Which pet does {p} own?"),
    "sport": ("plays {v}", "the {v} player", "cricket tennis hockey chess football golf badminton".split(), "Which game does {p} play?"),
}


def assignment(rng, d):
    n = 3 if d <= 2 else 4 if d <= 4 else 5
    g = 1 if d == 1 else 2
    people = names(rng, n)
    kinds = rng.sample(list(ATTRS), g)
    truth = {k: rng.sample(ATTRS[k][2], n) for k in kinds}
    owner = {(k, v): i for k in kinds for i, v in enumerate(truth[k])}
    pool = []
    has = lambda k, v: ATTRS[k][0].format(v=v)
    who = lambda k, v: ATTRS[k][1].format(v=v)
    neg = lambda k, v: {"job": f"is not the {v}", "drink": f"does not drink {v}", "city": f"does not live in {v}",
                        "pet": f"does not own the {v}", "sport": f"does not play {v}"}[k]
    cap = lambda s: s[0].upper() + s[1:]
    for (k, v), i in owner.items():
        for j in range(n):
            if j != i:
                pool.append(Clue(((k, v),), lambda s, j=j: s != j, f"{people[j]} {neg(k, v)}."))
        if rng.random() < 0.35:
            pool.append(Clue(((k, v),), lambda s, i=i: s == i, f"{people[i]} {has(k, v)}."))
        j = rng.choice([x for x in range(n) if x != i])
        a, b = sorted((i, j), key=lambda _: rng.random())
        pool.append(Clue(((k, v),), lambda s, i=i, j=j: s in (i, j), f"{cap(who(k, v))} is either {people[a]} or {people[b]}."))
        for (k2, v2), i2 in owner.items():
            if k2 > k:
                if i == i2:
                    pool += [Clue(((k, v), (k2, v2)), lambda s, t: s == t, f"{cap(who(k, v))} {has(k2, v2)}.")] * 2
                elif rng.random() < 0.4:
                    pool.append(Clue(((k, v), (k2, v2)), lambda s, t: s != t, f"{cap(who(k, v))} {neg(k2, v2)}."))
    groups = {k: [(k, v) for v in truth[k]] for k in kinds}
    clues = choose_clues(rng, pool, groups, n)
    rng.shuffle(clues)

    def render(p):
        inv = {(k, s): v for (k, v), s in p.items()}
        return ", ".join(f"{people[i]}={'/'.join(inv.get((k, i), '?') for k in kinds)}" for i in range(n))

    sol, _ = trace(clues, groups, n, render, width=3 + d // 2)
    i, k = rng.randrange(n), rng.choice(kinds)
    v = truth[k][i]
    listing = " ".join(f"The {({'job': 'jobs', 'city': 'cities'}).get(x, x + 's')} are {join(rng.sample(truth[x], n))}." for x in kinds)
    intro = f"{join(people)} each have a different {join(kinds)}. {listing}"
    body = " ".join(f"{i + 1}. {c.text}" for i, c in enumerate(clues))
    if rng.random() < 0.5:
        q, a, kind = f"Who {has(k, v)}?", people[i], "name"
    else:
        q, a, kind = ATTRS[k][3].format(p=people[i]), v, "word"
    return Puzzle(f"{intro} {body} {q} {ask(rng, kind)}", a, f"Write each person as {'/'.join(kinds)}.\n{sol}\nSo {people[i]} has {v}.")
