"""Synthetic BBC-like demo corpus.

Only used when no real BBC News Summary data is found (so the stack still runs
out-of-the-box). It mimics the structure of the real data - headline, paragraphs,
human summaries that are lightly edited copies of "key" source sentences - but it
is NOT real news. Mount the real dataset in ``./data`` for meaningful results.
"""
from __future__ import annotations

import random

CATS = {
    "business": dict(
        A=["Barclays", "Vodafone", "Shell", "Tesco", "Unilever", "Rolls-Royce", "HSBC", "BP"],
        P=["Mr Hargreaves", "Ms Whitfield", "Sir Alan Pryce", "Mr Delaney", "Ms Okafor"],
        T=["quarterly profits", "share price", "merger talks", "interest rates", "retail sales", "export orders"],
        U=["shares", "jobs", "stores", "contracts", "barrels"],
        E=["the City", "Frankfurt", "Wall Street", "the Treasury"]),
    "sport": dict(
        A=["Arsenal", "Chelsea", "Liverpool", "England", "Wales", "Leeds", "Rangers", "the Lions"],
        P=["Wenger", "Woodward", "Henman", "Johnson", "Holmes", "Gerrard"],
        T=["the Premiership", "the Six Nations", "the FA Cup", "the Olympic trials", "the Davis Cup", "the title race"],
        U=["goals", "points", "medals", "caps", "wins"],
        E=["Twickenham", "Old Trafford", "Cardiff", "Hampden Park"]),
    "politics": dict(
        A=["Labour", "the Conservatives", "the Liberal Democrats", "the government", "the Home Office"],
        P=["Mr Blair", "Mr Brown", "Mr Howard", "Mr Kennedy", "Mr Straw"],
        T=["education reform", "immigration policy", "tax rises", "NHS waiting lists", "the election campaign", "pensions"],
        U=["MPs", "votes", "seats", "councils", "voters"],
        E=["Westminster", "Downing Street", "Holyrood", "Brussels"]),
    "tech": dict(
        A=["Microsoft", "Apple", "Google", "Nokia", "Intel", "Sony", "Yahoo"],
        P=["Mr Chen", "Dr Patel", "Ms Lindqvist", "Mr Novak", "Dr Brandt"],
        T=["broadband take-up", "mobile phone sales", "spam levels", "software piracy", "online security", "digital music"],
        U=["users", "downloads", "handsets", "machines", "subscribers"],
        E=["Silicon Valley", "Tokyo", "Las Vegas", "Seattle"]),
    "entertainment": dict(
        A=["The Aviator", "Sideways", "Ray", "Closer", "Finding Neverland", "the BBC"],
        P=["Foxx", "DiCaprio", "Winslet", "Eastwood", "Blanchett", "Jackson"],
        T=["the Oscars race", "Bafta nominations", "the Grammy awards", "the Golden Globes", "box office takings", "album sales"],
        U=["nominations", "awards", "tickets", "albums", "copies"],
        E=["Los Angeles", "Cannes", "London", "New York"]),
}
KEY = [
    "{A} said {T} rose by {pct} per cent to {num} million {U} in the {period}, according to figures released on {wd}.",
    "{P} announced on {wd} that {A} would add {num} {U} before the end of {month}, a move that surprised many.",
    "According to {P}, {T} has reached a record {num} {U}, the highest level since {year}.",
    "{A} plans to invest {num} million in {T} after events in {E} raised fresh concerns, {P} told reporters.",
    "The {num} {U} reported by {A} are {pct} per cent higher than expected, the {period} report shows.",
    "\"We expect {T} to grow by {pct} per cent next year,\" {P} said at a briefing in {E}.",
    "{A} has come under growing pressure over {T} from groups in {E}, and change now looks unavoidable.",
    "The decision marks a sharp change of direction for {A} on {T}.",
    "Concern about {T} has spread well beyond {E}, with {A} now at the centre of the argument.",
]
DECOY = [
    "The same figure was {num} {U} a year earlier, {P} said.",
    "Talks in {E} began at {num} o'clock and lasted {pct} minutes, according to witnesses.",
    "A spokesman for {A} said the company had no plans to comment on {T} at this stage.",
    "About {num} people attended the event in {E} on {wd}, local reports said.",
    "{P} said it was too early to say what {T} would mean for {A}.",
]
FILL = [
    "It is the latest in a series of developments that has attracted a lot of attention.",
    "Many observers believe the situation could change in the coming months.",
    "There has been considerable debate about what should happen next.",
    "Some people are not convinced and think more work is needed.",
    "The news comes after a long period of uncertainty for {A}.",
    "Other groups have also expressed an interest in {T}.",
    "{P} declined to comment further on the matter.",
    "Critics have argued that the approach is too cautious.",
    "Supporters say it is a sensible and welcome step.",
    "The full details are expected to be made public later.",
    "Things have moved quickly over the last few weeks.",
    "Talks in {E} are expected to continue after the weekend.",
    "Everyone involved agrees that {T} matters to ordinary people.",
]
TITLES = ["{A} reports {T} rise", "{T} hit record level, says {P}", "{A} to invest in {T}", "{P} warns over {T}"]
PERIOD = ["third quarter", "first half", "latest quarter", "past year"]
WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
MONTH = ["March", "June", "September", "December"]


def _fill(rng, tpl, c):
    return tpl.format(
        A=rng.choice(c["A"]), P=rng.choice(c["P"]), T=rng.choice(c["T"]), U=rng.choice(c["U"]),
        E=rng.choice(c["E"]), pct=rng.randint(2, 48), num=rng.randint(3, 950), year=rng.randint(1985, 2003),
        period=rng.choice(PERIOD), wd=rng.choice(WD), month=rng.choice(MONTH))


def generate_records(per_category: int = 70, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    records = []
    for cat, c in CATS.items():
        for k in range(per_category):
            n_sent = rng.randint(10, 22)
            n_key = rng.randint(3, 5)
            sents = []
            for i in range(n_sent):
                pool = KEY if rng.random() < 0.45 else (DECOY if rng.random() < 0.35 else FILL)
                sents.append(_fill(rng, rng.choice(pool), c))
            # latent importance = position prior + informative cues + noise -> top-k become the summary
            def importance(i, s):
                pos = 1.2 if i == 0 else (0.5 if i < 4 else 0.0)
                cue = 0.5 * any(ch.isdigit() for ch in s) + 0.4 * (" said" in s or "According" in s)
                return pos + cue + rng.gauss(0, 0.6)
            ranked = sorted(range(n_sent), key=lambda i: -importance(i, sents[i]))
            key_pos = set(ranked[:n_key])
            summ = []
            for i in sorted(key_pos):
                parts = sents[i].rstrip(".").split(", ")
                summ.append(parts[0] + "." if rng.random() < 0.4 and len(parts[0].split()) >= 6 else sents[i])
            paras, i = [], 0
            while i < n_sent:
                step = rng.randint(2, 5)
                paras.append(" ".join(sents[i:i + step]))
                i += step
            records.append(dict(
                category=cat, name=f"{k + 1:03d}", title=_fill(rng, rng.choice(TITLES), c),
                text="\n\n".join(paras), summary="\n".join(summ)))
    return records
