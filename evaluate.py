"""Test on real complaints whose owner named the bulletin number. The number and every sentence about a bulletin
are removed before the search, so only the description of the fault is left.

    python evaluate.py pairs COMPLAINTS.zip ...   # find such complaints (NHTSA complaint files)
    python evaluate.py search                     # is the named bulletin found?
    python evaluate.py read                       # does the model point at it, and does it stay silent when it is not there?
"""
import hashlib
import io
import json
import random
import re
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from known_fix import llm
from known_fix.answer import read
from known_fix.search import SHOW, TASK, Vectors, bulletins, connect, shared_words

PAIRS = Path("data/pairs.json")
squeeze = lambda s: re.sub("[^A-Z0-9]", "", s.upper())
half = lambda number: "test" if int(hashlib.md5(number.encode()).hexdigest(), 16) % 2 else "tune"


def without_hint(text):
    parts = re.split(r"(?<=[.!?;])\s+|\s{2,}", text)
    return " ".join(p for p in parts if "[number]" not in p and not re.search("TSB|BULLETIN", p, re.I))


def pairs(files):
    db, numbers, cars = connect(), defaultdict(set), defaultdict(set)
    for i, number in db.execute("select id, number from bulletin"):
        n = squeeze(number)
        if len(n) >= 6 and sum(c.isdigit() for c in n) >= 4:
            numbers[n].add(i)
    for make, model, year, i in db.execute("select * from car"):
        cars[make, model, str(year)].add(i)
    out, seen = [], set()
    for f in files:
        z = zipfile.ZipFile(f)
        for line in io.TextIOWrapper(z.open(z.infolist()[0]), encoding="latin1"):
            c = line.split("\t")
            if len(c) < 20 or c[1] in seen or not re.search(r"TSB|BULLETIN|SERVICE CAMPAIGN|\d{2}-?NA-?\d{3}", c[19], re.I):
                continue
            have = cars.get((c[3], c[4], c[5]))
            if not have:
                continue
            up = c[19].upper()
            words = [m[1] for m in re.finditer(r"(?=\b([A-Z0-9][A-Z0-9\-./]{4,20}))", up)] + re.findall(r"\b[A-Z0-9]{2,4}[ -][A-Z0-9]{2,4}[ -][A-Z0-9]{2,5}\b", up)
            hit = {n for n in map(squeeze, words) if numbers.get(n, set()) & have}
            if len(hit) != 1:
                continue
            n = hit.pop()
            seen.add(c[1])
            text = without_hint(re.sub("[^A-Za-z0-9]?".join(n), "[number]", c[19], flags=re.I))
            if len(text.split()) >= 8:
                out.append(dict(id=c[1], car=[c[3], c[4], c[5]], number=n, text=text, right=sorted(numbers[n] & have), half=half(n)))
    PAIRS.write_text(json.dumps(out), encoding="utf8")
    print(len(out), "complaints,", len({p["number"] for p in out}), "bulletins")


def chosen(part, count, seed=1):
    """One complaint per bulletin, so a famous bulletin does not count many times."""
    P = [p for p in json.loads(PAIRS.read_text(encoding="utf8")) if p["half"] == part]
    random.Random(seed).shuffle(P)
    return list({p["number"]: p for p in P}.values())[:count]


def places(p, db, vectors, mixes):
    found = bulletins(db, *p["car"])
    right = [i for i, b in enumerate(found) if {b["id"], *b["same"]} & set(p["right"])]
    texts, unit = [b["text"][:SHOW] for b in found], lambda v: (v - v.mean()) / (v.std() + 1e-9)
    near, words = unit(vectors(texts) @ vectors([TASK + p["text"][:1200]])[0]), unit(shared_words(p["text"], texts))
    score = {"shared words": words, "meaning": near, **{f"both, {m}": near + m * words for m in mixes}}
    return len(found), right, {k: int((s > max(s[i] for i in right)).sum()) for k, s in score.items()}, found, near


def search(part="test", count="250"):
    db, vectors, R, sizes = connect(), Vectors(), defaultdict(list), []
    for p in chosen(part, int(count)):
        n, _, where, *_ = places(p, db, vectors, (0.3,) if part == "test" else (.1, .2, .3, .4, .5, .7))
        sizes.append(n)
        for k, v in where.items():
            R[k].append(v)
    out = dict(complaints=len(sizes), bulletins_per_car=float(np.median(sizes)))
    for k, v in R.items():
        out[k] = {f"first {n}": round(float(np.mean(np.array(v) < n)), 3) for n in (1, 3, 5, 8, 10)}
        print(f"{k:14}", out[k])
    print(out["complaints"], "complaints, median", out["bulletins_per_car"], "bulletins per car")
    Path(f"reports/search_{part}.json").write_text(json.dumps(out, indent=1))


def reading(part="test", count="100"):
    from known_fix.search import rank
    db, vectors, rows = connect(), Vectors(), []

    def one(p):
        ranked = rank(p["text"], bulletins(db, *p["car"]), vectors)
        is_right = lambda b: bool({b["id"], *b["same"]} & set(p["right"]))
        good, thrown = read(p["text"], ranked)
        gone, gone_thrown = read(p["text"], [b for b in ranked if not is_right(b)])
        return dict(id=p["id"], car=p["car"], text=p["text"][:700], shown=any(map(is_right, ranked[:8])), said=[is_right(b) for b in good], sure=[b["sure"] for b in good],
                    thrown=len(thrown) + len(gone_thrown), found=[[b["id"], b["sure"], b["quote"], b["text"][:300]] for b in good], without=[[b["id"], b["sure"], b["quote"], b["text"][:300]] for b in gone])

    P = chosen(part, int(count))
    for i, p in enumerate(P, 1):
        rows.append(one(p))
        if i % 10 == 0:
            print(i, "of", len(P), file=sys.stderr, flush=True)
    n, shown = len(rows), [r for r in rows if r["shown"]]
    out = dict(model=llm.MODEL, complaints=n, right_one_among_the_eight_read=len(shown), pointed_first=sum(r["said"][:1] == [True] for r in rows), pointed_at_all=sum(any(r["said"]) for r in rows),
               first_is_sure=sum(r["sure"][:1] == [True] for r in rows), first_is_sure_and_named=sum(r["sure"][:1] == [True] == r["said"][:1] for r in rows), said_nothing=sum(not r["said"] for r in rows), quotes_not_in_bulletin=sum(r["thrown"] for r in rows),
               right_one_removed=dict(said_nothing=sum(not r["without"] for r in rows), sure=sum(any(x[1] for x in r["without"]) for r in rows)))
    print(json.dumps(out, indent=1))
    Path(f"reports/read_{part}.json").write_text(json.dumps(out, indent=1))
    Path(f"data/read_{part}_rows.json").write_text(json.dumps(rows, indent=1), encoding="utf8")


if __name__ == "__main__":
    dict(pairs=lambda *f: pairs(f), search=search, read=reading)[sys.argv[1]](*sys.argv[2:])
