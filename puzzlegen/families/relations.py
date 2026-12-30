"""Blood relations and direction sense."""
import math

from ..core import MEN, WOMEN, Puzzle, Retry, ask, names, GENDER

# X is <first> of Y and Y is <second> of Z  =>  X is <value> of Z (distinct people, full
# siblings, one marriage each). Combinations with more than one reading are left out on purpose.
COMPOSE = {
    "parent": dict(parent="grandparent", sibling="parent", spouse="parent-in-law", grandparent="great-grandparent"),
    "child": dict(parent="sibling", child="grandchild", sibling="nibling", spouse="child", pibling="cousin",
                  grandchild="great-grandchild", **{"child-in-law": "grandchild"}),
    "sibling": dict(parent="pibling", child="child", sibling="sibling", spouse="sibling-in-law", grandchild="grandchild",
                    cousin="cousin", nibling="nibling"),
    "spouse": dict(parent="parent", child="child-in-law", sibling="sibling-in-law", grandparent="grandparent",
                   pibling="pibling", **{"parent-in-law": "parent-in-law"}),
}
WORD = {
    "parent": ("father", "mother"), "child": ("son", "daughter"), "sibling": ("brother", "sister"), "spouse": ("husband", "wife"),
    "grandparent": ("grandfather", "grandmother"), "grandchild": ("grandson", "granddaughter"), "pibling": ("uncle", "aunt"),
    "nibling": ("nephew", "niece"), "cousin": ("cousin", "cousin"), "parent-in-law": ("father-in-law", "mother-in-law"),
    "child-in-law": ("son-in-law", "daughter-in-law"), "sibling-in-law": ("brother-in-law", "sister-in-law"),
    "great-grandparent": ("great-grandfather", "great-grandmother"), "great-grandchild": ("great-grandson", "great-granddaughter"),
}
INVERSE = dict(parent="child", child="parent", sibling="sibling", spouse="spouse")
word = lambda rel, person: WORD[rel][GENDER[person] == "f"]


def blood(rng, d):
    k = min(d + 1, 5)
    base = [rng.choice(list(INVERSE)) for _ in range(k)]
    rel, rels = base[-1], [base[-1]]
    for r in reversed(base[:-1]):
        rel = COMPOSE[r].get(rel) or _retry()
        rels.append(rel)
    rels.reverse()  # rels[i] is the relation of person i to the last person
    if d >= 2 and rel in INVERSE and rng.random() < 0.7:
        raise Retry
    if rel.startswith("great"):  # outside the relation words the competition uses
        raise Retry
    ppl = names(rng, k + 1)
    for i, r in enumerate(base):  # spouses must differ in gender
        if r == "spouse" and GENDER[ppl[i]] == GENDER[ppl[i + 1]]:
            raise Retry
    facts = []
    for i, r in enumerate(base):
        a, b = ppl[i], ppl[i + 1]
        if rng.random() < 0.65:
            facts.append(rng.choice([f"{a} is the {word(r, a)} of {b}.", f"{a} is {b}'s {word(r, a)}."]))
        else:
            sex = rng.choice(["a man", "male"]) if GENDER[a] == "m" else rng.choice(["a woman", "female"])
            facts.append(f"{b} is the {word(INVERSE[r], b)} of {a}. {a} is {sex}.")
    if d >= 3:  # irrelevant relative, attached so that it cannot change the chain
        extra = rng.choice([n for n in MEN + WOMEN if n not in ppl and n[0] not in {p[0] for p in ppl}])
        facts.append(f"{extra} is a {'male' if GENDER[extra] == 'm' else 'female'} friend of {rng.choice(ppl)}.")
    if d >= 2:
        rng.shuffle(facts)
    x, z = ppl[0], ppl[-1]
    lines = ["Chain: " + ", ".join(f"{ppl[i]} is {word(base[i], ppl[i])} of {ppl[i + 1]}" for i in range(k)) + "."]
    for i in range(k - 2, -1, -1):
        lines.append(f"{ppl[i]} is {word(base[i], ppl[i])} of {ppl[i + 1]}, who is {word(rels[i + 1], ppl[i + 1])} of {z}, "
                     f"so {ppl[i]} is {word(rels[i], ppl[i])} of {z}.")
    q = rng.choice([f"How is {x} related to {z}?", f"What is {x} to {z}?", f"What relation is {x} to {z}?"])
    return Puzzle(f"{' '.join(facts)} Nobody has married more than once, there are no step- or half-relations, and all the people named are different. {q} {ask(rng, 'relation')}", word(rel, x), "\n".join(lines))


def _retry():
    raise Retry


DIRS = ["North", "East", "South", "West"]
VEC = {"North": (0, 1), "East": (1, 0), "South": (0, -1), "West": (-1, 0)}


def compass(x, y):
    ns, ew = ("North" if y > 0 else "South" if y < 0 else ""), ("East" if x > 0 else "West" if x < 0 else "")
    return f"{ns}-{ew}" if ns and ew else ns or ew


def direction(rng, d):
    who = names(rng, 1)[0]
    unit = rng.choice(["m", "km", "steps"])
    h, k = rng.randrange(4), d + 1 + rng.randrange(2)
    kind = rng.choice(["distance", "direction", "facing"])
    x = y = 0
    text, lines = [f"{who} starts at a point facing {DIRS[h]}."], [f"Start (0, 0) facing {DIRS[h]}. East is +x, North is +y."]
    scale = rng.choice([1, 1, 2, 5]) if d > 1 else 1
    for i in range(k):
        if i or rng.random() < 0.5:
            turn = rng.choice(["left", "right"] + (["back"] if d >= 3 else []))
            h = (h + {"left": 3, "right": 1, "back": 2}[turn]) % 4
            t = {"left": "turns left", "right": "turns right", "back": "turns around"}[turn]
        else:
            t = ""
        s = rng.randint(1, 12) * scale
        dx, dy = VEC[DIRS[h]]
        x, y = x + dx * s, y + dy * s
        text.append(f"{rng.choice(['Then', 'Next,']) + ' ' if i else ''}{who} {t + ' and ' if t else ''}walks {s} {unit}.")
        lines.append(f"{(t + ', now facing ') if t else 'facing '}{DIRS[h]}, {s}: ({x}, {y})")
    if kind == "facing":
        q, a = f"Which direction is {who} facing now? {ask(rng, 'direction')}", DIRS[h]
        lines.append(f"Final heading: {a}.")
    elif (x, y) == (0, 0):
        raise Retry
    elif kind == "direction":
        a = compass(x, y)
        q = f"In which direction is {who} from the starting point? {ask(rng, 'direction')}"
        lines.append(f"({x}, {y}) lies {a} of the start.")
    else:
        r = math.isqrt(x * x + y * y)
        if r * r != x * x + y * y:
            raise Retry
        if not (x and y) and rng.random() < 0.6:
            raise Retry
        a = str(r)
        q = f"How far, in {unit}, is {who} from the starting point in a straight line? {ask(rng, 'number')}"
        lines.append(f"Distance = sqrt({x * x} + {y * y}) = sqrt({x * x + y * y}) = {r}.")
    return Puzzle(" ".join(text) + " " + q, a, "\n".join(lines))
