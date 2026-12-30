"""Shared vocabulary and helpers for the puzzle generators."""
from __future__ import annotations

import random
from dataclasses import dataclass


class Retry(Exception):
    """Raised when a random draw does not give a clean puzzle; the caller draws again."""


@dataclass
class Puzzle:
    question: str
    answer: str
    solution: str  # worked steps, without the final ANSWER: line


MEN = """Arjun Rohan Vikram Karan Aditya Rahul Gaurav Nikhil Sameer Manish Varun Kabir Imran Dev Harsh
Yash Omar Farhan Joel Peter Suresh Ramesh Anil Sunil Tarun Mohit Ravi Ajay Vijay Kunal Daniel Leo Hugo
Ivan Tom Sanjay Deepak Naveen Pranav Siddharth""".split()
WOMEN = """Meera Pooja Divya Leela Ananya Priya Kavya Neha Sneha Riya Isha Tara Nisha Asha Lata Rekha
Sunita Geeta Anjali Swati Fatima Zara Maria Sara Nina Elena Anna Julia Ruth Clara Farah Ayesha Bhavna
Charu Deepa Esha Gauri Hema Jaya Komal""".split()
GENDER = {**{n: "m" for n in MEN}, **{n: "f" for n in WOMEN}}
NAMES = MEN + WOMEN
NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = ("January February March April May June July August September October November December").split()


def names(rng: random.Random, n: int) -> list[str]:
    """n names with distinct initials where possible, so that traces stay easy to follow."""
    pool = rng.sample(NAMES, len(NAMES))
    out, initials = [], set()
    for name in pool:
        if name[0] not in initials:
            out.append(name)
            initials.add(name[0])
        if len(out) == n:
            return out
    raise Retry


def join(items, conj="and") -> str:
    items = list(items)
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" {conj} " + items[-1]


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def num(x) -> str:
    """Format a number the way the rules ask: integers plain, decimals to 2 places."""
    r = round(float(x) + 1e-9, 2)
    return str(int(r)) if r == int(r) else f"{r:.2f}"


ASK = {
    "name": ["Answer with just the name.", "Answer with just the name.", "Give only the name.", "Reply with the name only.",
             "Your answer should be a single name."],
    "number": ["Answer with just the integer.", "Answer with just the integer.", "Answer with just the number.", "Give only the number.", "Reply with a number only.",
               "Your answer should be a single number."],
    "decimal": ["Answer with just the number, rounded to 2 decimal places if needed.",
                "Answer with just the number, rounded to 2 decimal places if needed.",
                "Answer with just the number, rounded to 2 decimal places if it is not whole.",
                "Give only the number (round to 2 decimal places if needed)."],
    "day": ["Answer with just the day of the week.", "Give only the name of the day."],
    "time": ["Answer in 24-hour HH:MM format.", "Give the time as HH:MM on the 24-hour clock."],
    "direction": ["Answer with just the direction (e.g. North, South-West).",
                  "Answer with just the direction, e.g. North or North-East.",
                  "Give only the compass direction (for example, South or South-West)."],
    "word": ["Answer with just the word.", "Give only the word."],
    "code": ["Answer with just the term, no spaces.", "Answer with just the code.", "Give only the coded form."],
    "letter": ["Answer with just the letter.", "Give only the letter."],
    "relation": ["Answer with just the relation, e.g. uncle.", "Give only the relation (for example, mother-in-law)."],
    "yesno": ["Answer Yes or No.", "Reply with only Yes or No."],
    "date": ["Answer with just the month."],
}


def ask(rng: random.Random, kind: str) -> str:
    return rng.choice(ASK[kind])
