"""Clocks, calendars and everyday arithmetic."""
import calendar as cal
from datetime import date, timedelta
from fractions import Fraction as F
from math import gcd

from ..core import DAYS, MONTHS, Puzzle, Retry, ask, join, names, num, ordinal

hm = lambda t: f"{t // 60 % 24:02d}:{t % 60:02d}"
dur = lambda t: (f"{t // 60} hour{'s' * (t // 60 != 1)} " if t >= 60 else "") + (f"{t % 60} minutes" if t % 60 else "")
nice = lambda d: f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def _angle(rng, d):
    h, m = rng.randint(1, 12), rng.randrange(0, 60, 5) if d < 3 else rng.randrange(60)
    a, b = 30 * (h % 12), 5.5 * m
    x = abs(a - b)
    reflex = d >= 2 and rng.random() < 0.5
    small = min(x, 360 - x)
    if small in (0, 180):
        raise Retry
    r = 360 - small if reflex else small
    return Puzzle(f"Find the {'larger (reflex)' if reflex else 'smaller'} angle, in degrees, between the hands of a clock showing {h}:{m:02d}. {ask(rng, 'decimal')}",
                  num(r), f"Angle = |30H - 5.5M| with H = {h % 12}, M = {m}: |{a} - {num(b)}| = {num(x)}.\n"
                  f"The other angle is 360 - {num(x)} = {num(360 - x)}. The {'larger' if reflex else 'smaller'} one is {num(r)}.")


def _date_shift(rng, d):
    a = date(rng.randint(1990, 2040), rng.randint(1, 12), rng.randint(1, 28))
    n = {1: rng.randint(8, 60), 2: rng.randint(61, 350)}.get(d) or rng.randint(400, 365 * (4 * d - 6))
    back = d >= 3 and rng.random() < 0.4
    b = a - timedelta(n) if back else a + timedelta(n)
    wa, wb = DAYS[a.weekday()], DAYS[b.weekday()]
    if rng.random() < 0.3:
        w = "before" if back else "after"
        return Puzzle(f"If a certain day is a {wa}, which day of the week is it {n} days {w} that day? {ask(rng, 'day')}", wb,
                      f"{n} mod 7 = {n % 7}, since {n} = 7 x {n // 7} + {n % 7}.\nMove {n % 7} days {'back' if back else 'forward'} from {wa}: {wb}.")
    lo, hi = min(a, b), max(a, b)
    steps, cur, tot, yrs = [], lo, 0, 0
    leaps = []
    while True:  # whole years first
        try:
            nx = cur.replace(year=cur.year + 1)
        except ValueError:
            raise Retry
        if nx > hi:
            break
        if (nx - cur).days == 366:
            leaps.append(nx.year if nx.month > 2 else cur.year)
        cur, yrs = nx, yrs + 1
    if yrs:
        o = yrs + len(leaps)
        steps.append(f"{nice(lo)} to {nice(cur)}: {yrs} years with {len(leaps)} leap days{' (' + ', '.join(map(str, leaps)) + ')' if leaps else ''}, odd days {yrs} + {len(leaps)} = {o}.")
        tot = o
    parts = []
    if (cur.year, cur.month) == (hi.year, hi.month):
        parts.append((hi.day - cur.day, "same month"))
    else:
        y, m = cur.year, cur.month
        parts.append((cal.monthrange(y, m)[1] - cur.day, MONTHS[m - 1][:3]))
        while True:
            y, m = (y, m + 1) if m < 12 else (y + 1, 1)
            if (y, m) == (hi.year, hi.month):
                break
            parts.append((cal.monthrange(y, m)[1], MONTHS[m - 1][:3]))
        parts.append((hi.day, MONTHS[m - 1][:3]))
    rest = sum(x for x, _ in parts)
    assert rest == (hi - cur).days
    steps.append(f"{nice(cur)} to {nice(hi)}: {' + '.join(f'{x} ({m})' for x, m in parts)} = {rest} days.")
    tot += rest
    steps.append(f"Total {tot}, and {tot} mod 7 = {tot % 7}.")
    steps.append(f"{nice(b)} is {tot % 7} weekdays {'before' if back else 'after'} {wa}: {wb}.")
    return Puzzle(f"{nice(a)} is a {wa}. What day of the week is {nice(b)}? {ask(rng, 'day')}", wb, "\n".join(steps))


def _clock_time(rng, d):
    t = rng.randrange(0, 1440, 5)
    legs = [rng.randrange(20, 400, 5) for _ in range(min(d, 5))]
    who = names(rng, 1)[0]
    if d <= 2 and rng.random() < 0.5:
        e = t + sum(legs)
        return Puzzle(f"{who} reaches home at {hm(e)} after a trip of {dur(sum(legs)).strip()}. At what time did the trip start? {ask(rng, 'time')}", hm(t),
                      f"{hm(e)} minus {dur(sum(legs)).strip()}: {e % 1440} - {sum(legs)} = {e % 1440 - sum(legs)} minutes"
                      f"{', add 1440 = ' + str(t) if e % 1440 < sum(legs) else ''}, which is {hm(t)}.")
    lines, cur = [f"Start {hm(t)}."], t
    what = [f"{'a stage of' if i % 2 == 0 else 'a break of'} {dur(x).strip()}" for i, x in enumerate(legs)]
    for x in legs:
        cur += x
        lines.append(f"+ {dur(x).strip()}: {hm(cur)}{' (next day)' if cur >= 1440 > cur - x else ''}")
    return Puzzle(f"{who} begins a journey at {hm(t)}. It consists of {join(what)}, in that order. At what time does the journey end? {ask(rng, 'time')}", hm(cur), "\n".join(lines))


def _faulty(rng, d):
    g = rng.choice([1, 2, 3, 4, 5, 6, 10, 12])
    hours = rng.randint(3, 10 if d < 4 else 40)
    t = rng.randrange(0, 1440, 30)
    fast = rng.random() < 0.5
    err, true = g * hours, t + 60 * hours
    w = "gains" if fast else "loses"
    if d >= 4:  # work back from what the clock shows
        shown = 60 * hours + (err if fast else -err)
        per = 60 + g if fast else 60 - g
        return Puzzle(f"A clock is set right at {hm(t)}. It {w} {g} minutes in every hour of correct time. What is the correct time when this clock has moved on by exactly {dur(shown).strip()}? {ask(rng, 'time')}",
                      hm(true), f"In 60 correct minutes the clock moves {per} minutes.\nThe clock moved {shown} minutes, so correct minutes = {shown} x 60 / {per} = {60 * hours}, which is {hours} hours.\n{hm(t)} + {hours} hours = {hm(true)}.")
    show = true + (err if fast else -err)
    return Puzzle(f"A clock is set right at {hm(t)}. It {w} {g} minutes every hour. What time does it show when the correct time is {hours} hours later? {ask(rng, 'time')}",
                  hm(show), f"Correct time: {hm(true)}.\nError: {g} x {hours} = {err} minutes {'fast' if fast else 'slow'}.\nClock shows {hm(true)} {'+' if fast else '-'} {err} minutes = {hm(show)}.")


def _weekday_count(rng, d):
    n = rng.choice([28, 29, 30, 31])
    k, w = rng.randint(1, n), rng.randrange(7)
    t, nth = rng.randrange(7), rng.randint(1, 4)
    first = 1 + (t - (w - (k - 1))) % 7
    a = first + 7 * (nth - 1)
    w1 = (w - (k - 1)) % 7
    return Puzzle(f"In a month of {n} days, the {ordinal(k)} is a {DAYS[w]}. On what date does the {ordinal(nth)} {DAYS[t]} of that month fall? {ask(rng, 'number')}", str(a),
                  f"The {ordinal(k)} is {k - 1} days after the 1st; {k - 1} mod 7 = {(k - 1) % 7}, so the 1st is a {DAYS[w1]}.\nFirst {DAYS[t]}: 1 + {(t - w1) % 7} = {first}.\nNumber {nth}: {first} + 7 x {nth - 1} = {a}.")


def _repeat_event(rng, d):
    k = 2 if d <= 2 else 3 if d <= 4 else 4
    p = rng.sample([4, 6, 8, 9, 10, 12, 15, 18, 20, 24, 25, 30], k)
    l, lines = p[0], []
    for x in p[1:]:
        nl = l * x // gcd(l, x)
        lines.append(f"LCM({l}, {x}) = {l} x {x} / {gcd(l, x)} = {nl}")
        l = nl
    if l > 1000:
        raise Retry
    t = rng.randrange(0, 1440, 15)
    return Puzzle(f"{['', '', 'Two', 'Three', 'Four'][k]} bells ring together at {hm(t)}. They ring every {join(map(str, p))} minutes respectively. At what time do they next ring together? {ask(rng, 'time')}",
                  hm(t + l), "\n".join(lines) + f"\n{hm(t)} + {l} minutes = {hm(t + l)}.")


def calendar(rng, d):
    return rng.choice([_angle, _date_shift, _date_shift, _clock_time, _faulty, _weekday_count, _repeat_event])(rng, d)


def _ages(rng, d):
    a, b = names(rng, 2)
    y, x = rng.randint(4, 30), rng.randint(3, 30)
    x += y
    t = rng.randint(2, 15)
    s = x + y
    if d <= 2:
        return Puzzle(f"{a} is {x - y} years older than {b}. The sum of their ages is {s}. How old will {a} be in {t} years? {ask(rng, 'number')}", str(x + t),
                      f"Let {b} = y. Then y + (y + {x - y}) = {s}, so 2y = {s - x + y} and y = {y}.\n{a} = {y} + {x - y} = {x}. In {t} years: {x + t}.")
    k = rng.randint(2, 5)
    # x + t2 = k (y + t2)
    y, t2 = rng.randint(3, 20), rng.randint(2, 10)
    x = k * (y + t2) - t2
    if x > 95:
        raise Retry
    return Puzzle(f"{a} is {x - y} years older than {b}. In {t2} years {a} will be {k} times as old as {b}. How old is {a} now? {ask(rng, 'number')}", str(x),
                  f"Let {b} = y. y + {x - y} + {t2} = {k}(y + {t2}) = {k}y + {k * t2}.\n{x - y + t2} - {k * t2} = {k - 1}y, so y = {x - y + t2 - k * t2} / {k - 1} = {y}.\n{a} = {y} + {x - y} = {x}.")


def _work(rng, d):
    n = 2 if d <= 2 else 3
    t = rng.sample([4, 5, 6, 8, 9, 10, 12, 15, 18, 20, 24, 30, 36, 40], n)
    who = names(rng, n)
    lcm = 1
    for x in t:
        lcm = lcm * x // gcd(lcm, x)
    r = [lcm // x for x in t]
    head = f"Take the work as {lcm} units. Rates: " + ", ".join(f"{w} {q}" for w, q in zip(who, r)) + "."
    says = join([f"{w} alone can finish a job in {x} days" if i == 0 else f"{w} in {x} days" for i, (w, x) in enumerate(zip(who, t))])
    if d <= 2:
        a = F(lcm, sum(r))
        return Puzzle(f"{says}. How many days do they need working together? {ask(rng, 'decimal')}", num(a),
                      f"{head}\nTogether {' + '.join(map(str, r))} = {sum(r)} per day.\nTime = {lcm} / {sum(r)} = {num(a)} days.")
    k = rng.randint(1, 4)
    left = lcm - k * sum(r)
    if left <= 0:
        raise Retry
    rest = sum(r[1:])
    a = F(left, rest) + k
    return Puzzle(f"{says}. They start together, but {who[0]} leaves after {k} days and the others finish. How many days does the whole job take? {ask(rng, 'decimal')}", num(a),
                  f"{head}\nFirst {k} days: {k} x {sum(r)} = {k * sum(r)} units. Left: {left}.\nWithout {who[0]}: {rest} per day, {left} / {rest} = {num(F(left, rest))} days.\nTotal = {k} + {num(F(left, rest))} = {num(a)}.")


def _profit(rng, d):
    c = rng.randrange(100, 5000, 50)
    up, off = rng.choice([20, 25, 30, 40, 50, 60]), rng.choice([5, 10, 15, 20])
    m = F(c * (100 + up), 100)
    s = m * (100 - off) / 100
    lines = [f"Marked price = {c} x {num(F(100 + up, 100))} = {num(m)}.", f"After {off}% off: {num(m)} x {num(F(100 - off, 100))} = {num(s)}."]
    extra = ""
    if d >= 3:
        o2 = rng.choice([5, 10, 20])
        s = s * (100 - o2) / 100
        extra = f" and then a further {o2}% on the reduced price"
        lines.append(f"After a further {o2}% off: {num(s)}.")
    if s.denominator not in (1, 2, 4, 5, 10, 20, 25, 50, 100):
        raise Retry
    if d >= 4:
        p = (s - c) * 100 / c
        if p <= 0:
            raise Retry
        lines.append(f"Profit % = ({num(s)} - {c}) / {c} x 100 = {num(p)}.")
        return Puzzle(f"A trader buys an item for ₹{c}, marks it up by {up}% and gives a discount of {off}%{extra}. What is the profit percentage? {ask(rng, 'decimal')}", num(p), "\n".join(lines))
    return Puzzle(f"A trader buys an item for ₹{c}, marks it up by {up}% and gives a discount of {off}%{extra}. What is the selling price in rupees? {ask(rng, 'decimal')}", num(s), "\n".join(lines))


def _speed(rng, d):
    if d <= 2:
        v1, v2, t = rng.randrange(30, 90, 5), rng.randrange(30, 90, 5), rng.randint(2, 6)
        return Puzzle(f"Two cars start from the same place and drive in opposite directions at {v1} km/h and {v2} km/h. How far apart are they, in km, after {t} hours? {ask(rng, 'number')}",
                      str((v1 + v2) * t), f"They separate at {v1} + {v2} = {v1 + v2} km/h.\nIn {t} hours: {v1 + v2} x {t} = {(v1 + v2) * t} km.")
    l1, l2 = rng.randrange(100, 400, 10), rng.randrange(100, 400, 10)
    v1, v2 = rng.randrange(36, 109, 9), rng.randrange(36, 109, 9)
    opp = rng.random() < 0.5
    rel = v1 + v2 if opp else abs(v1 - v2)
    if not rel:
        raise Retry
    t = F((l1 + l2) * 18, rel * 5)
    return Puzzle(f"Two trains, {l1} m and {l2} m long, run at {v1} km/h and {v2} km/h on parallel tracks in {'opposite directions' if opp else 'the same direction'}. How many seconds do they take to pass each other completely? {ask(rng, 'decimal')}",
                  num(t), f"Relative speed = {v1} {'+' if opp else '-'} {v2} = {rel if opp else v1 - v2} km/h{'' if opp or v1 > v2 else f', size {rel}'}.\nIn m/s: {rel} x 5 / 18 = {5 * rel}/18.\nDistance = {l1} + {l2} = {l1 + l2} m.\nTime = {l1 + l2} x 18 / {5 * rel} = {num(t)} s.")


def _average(rng, d):
    n, m = rng.randint(4, 12), rng.randint(20, 60)
    if d <= 2:
        k = rng.randint(1, 5)
        x = (m + k) * (n + 1) - m * n
        return Puzzle(f"The average of {n} numbers is {m}. After one more number is included the average becomes {m + k}. What number was included? {ask(rng, 'number')}", str(x),
                      f"Old total = {n} x {m} = {n * m}.\nNew total = {n + 1} x {m + k} = {(n + 1) * (m + k)}.\nIncluded number = {(n + 1) * (m + k)} - {n * m} = {x}.")
    n2, m2 = rng.randint(4, 12), rng.randint(20, 60)
    a = F(n * m + n2 * m2, n + n2)
    w, r = rng.sample(range(20, 90), 2)
    b = a + F(r - w, n + n2)
    return Puzzle(f"Group A has {n} students with an average mark of {m}; group B has {n2} students with an average of {m2}. One mark was wrongly recorded as {w} instead of {r}. What is the correct average of all the students? {ask(rng, 'decimal')}", num(b),
                  f"Totals: {n} x {m} = {n * m}; {n2} x {m2} = {n2 * m2}; sum {n * m + n2 * m2}.\nCorrection: + {r} - {w}, giving {n * m + n2 * m2 + r - w}.\nAverage = {n * m + n2 * m2 + r - w} / {n + n2} = {num(b)}.")


def _shares(rng, d):
    """Split-the-bill settlement; every share is a whole number."""
    who = names(rng, min(2 + d // 2 + 1, 5))
    paid, owed = {w: 0 for w in who}, {w: 0 for w in who}
    text, lines = [], []
    for thing in rng.sample(["lunch", "a taxi", "tickets", "snacks", "a guide", "a boat ride"], min(d, 5) if d > 1 else 2):
        p, grp = rng.choice(who), rng.sample(who, rng.randint(2, len(who)))
        grp = [w for w in who if w in grp]
        share = rng.randrange(20, 400, 10)
        amt = share * len(grp)
        paid[p] += amt
        for w in grp:
            owed[w] += share
        text.append(f"{p} paid ₹{amt} for {thing}, shared equally by {'everyone' if len(grp) == len(who) else join(grp)}.")
        lines.append(f"{thing}: {amt} / {len(grp)} = {share} each for {join(grp)}")
    x = rng.choice(who)
    net = paid[x] - owed[x]
    if not net:
        raise Retry
    lines.append(f"{x} paid {paid[x]} and owes {owed[x]}: {paid[x]} - {owed[x]} = {net}.")
    return Puzzle(f"{join(who)} went on a trip. {' '.join(text)} When accounts are settled, how much in rupees does {x} {'receive' if net > 0 else 'have to pay'} in all? {ask(rng, 'number')}", str(abs(net)), "\n".join(lines))


def _runrate(rng, d):
    o = 20 if d < 4 else 50
    done = rng.randint(o // 4, o - 5)
    balls = rng.randint(1, 5) if d >= 2 else 0
    target = rng.randint(o * 7, o * 9)
    got = int(done * rng.uniform(5, 8))
    left = o * 6 - done * 6 - balls
    need = target - got
    r = F(need * 6, left)
    ov = f"{done}.{balls}" if balls else str(done)
    return Puzzle(f"A cricket team chasing {target} runs in {o} overs has made {got} runs in {ov} overs (x.y overs means x overs and y balls; an over has 6 balls). What run rate per over does it need from here to reach the target? {ask(rng, 'decimal')}", num(r),
                  f"Runs needed = {target} - {got} = {need}.\nBalls left = {o * 6} - {done * 6 + balls} = {left}.\nRate = {need} x 6 / {left} = {num(r)}.")


def _interest(rng, d):
    p, r, n = rng.randrange(1000, 20001, 1000), rng.choice([5, 10, 20]), 2 if d <= 3 else 3
    cur, lines = F(p), []
    for i in range(n):
        lines.append(f"Year {i + 1}: {num(cur)} + {num(cur * r / 100)} = {num(cur * (100 + r) / 100)}")
        cur = cur * (100 + r) / 100
    si = F(p * r * n, 100)
    if d == 1:
        return Puzzle(f"What is the simple interest in rupees on ₹{p} at {r}% per year for {n} years? {ask(rng, 'decimal')}", num(si), f"{p} x {r} x {n} / 100 = {num(si)}.")
    if (cur * 100).denominator != 1:
        raise Retry
    ci = cur - p
    if d >= 3:
        lines += [f"Compound interest = {num(ci)}.", f"Simple interest = {p} x {r} x {n} / 100 = {num(si)}.", f"Difference = {num(ci - si)}."]
        return Puzzle(f"For ₹{p} at {r}% per year over {n} years, by how many rupees does yearly compound interest exceed simple interest? {ask(rng, 'decimal')}", num(ci - si), "\n".join(lines))
    return Puzzle(f"₹{p} is invested at {r}% per year, compounded yearly, for {n} years. What is the compound interest in rupees? {ask(rng, 'decimal')}", num(ci), "\n".join(lines) + f"\nInterest = {num(cur)} - {p} = {num(ci)}.")


def _mixture(rng, d):
    a, b = rng.randint(2, 9), rng.randint(1, 8)
    k = rng.randint(3, 12)
    if gcd(a, b) != 1 or a <= b:
        raise Retry
    m, w = a * k, b * k
    add = m - w if d <= 2 else None
    if add:
        return Puzzle(f"A {m + w}-litre mixture has milk and water in the ratio {a} : {b}. How many litres of water must be added to make the ratio 1 : 1? {ask(rng, 'number')}", str(add),
                      f"One part = {m + w} / {a + b} = {k}. Milk = {m}, water = {w}.\nWater needed = {m} - {w} = {add}.")
    out = (a + b) * rng.randint(1, k - 1)
    m2 = m - out * a // (a + b)
    return Puzzle(f"A vessel holds {m + w} litres of milk and water in the ratio {a} : {b}. {out} litres of the mixture are drawn off and replaced with water. How many litres of milk are left? {ask(rng, 'number')}", str(m2),
                  f"Milk at first = {m + w} x {a}/{a + b} = {m}.\nDrawn milk = {out} x {a}/{a + b} = {out * a // (a + b)}.\nMilk left = {m} - {out * a // (a + b)} = {m2}. Adding water does not change it.")


def arith(rng, d):
    return rng.choice([_ages, _work, _profit, _speed, _average, _shares, _shares, _runrate, _interest, _mixture])(rng, d)
