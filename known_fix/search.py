"""Find the bulletins of one car that sound like the owner's words: meaning first, shared words as a second opinion."""
import hashlib
import math
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import llm

DATA = Path("data")
SHOW = 600  # characters of a bulletin that are read
WORDS = 0.3  # weight of shared words next to meaning; chosen on the tuning half of the complaints
STOP = set("the a an and or of to in is it was i my for on that this with at be have has had not when as but they by from are me so no we were there vehicle car".split())
TASK = "Instruct: Given a car owner's complaint, find the service bulletin that describes the same fault\nQuery:"


def connect(path=None):
    return sqlite3.connect(path or DATA / "bulletins.sqlite", check_same_thread=False)


def tokens(s):
    return [w[:6] for w in re.findall("[a-z0-9]+", s.lower()) if w not in STOP]


def bulletins(db, make, model, year):
    """The car's bulletins. Copies with the same wording become one entry; the newest is kept and the others listed."""
    q = db.execute("""select b.id, number, added, date, kind, part, text from bulletin b join car c on c.id=b.id
        where make=? and model=? and year=? order by date desc, b.id desc""", (make, model, int(year)))
    out = {}
    for row in q:
        b = dict(zip(("id", "number", "added", "date", "kind", "part", "text"), row))
        key = re.sub("[^a-z]", "", b["text"].lower())[:200]
        if key in out:
            out[key]["same"].append(b["id"])
        else:
            out[key] = dict(b, same=[])
    return list(out.values())


def shared_words(query, texts):
    """BM25 score of every text."""
    docs = [Counter(tokens(t)) for t in texts]
    size = [sum(d.values()) for d in docs]
    mean, seen = sum(size) / len(size) or 1, Counter(w for d in docs for w in d)
    out = []
    for d, n in zip(docs, size):
        out.append(sum(math.log(1 + (len(docs) - seen[w] + .5) / (seen[w] + .5)) * d[w] * 2.2 / (d[w] + 1.2 * (.25 + .75 * n / mean))
                       for w in set(tokens(query)) if w in d))
    return np.array(out)


class Vectors:
    """Vectors are made the first time a car is asked about, and kept on disk."""

    def __init__(self, path=None, embed=llm.embed):
        self.db = sqlite3.connect(path or DATA / "vectors.sqlite", check_same_thread=False)
        self.db.execute("create table if not exists v(k text primary key, v blob)")
        self.embed = embed

    def __call__(self, texts):
        keys = [hashlib.sha1((llm.EMBED + t).encode()).hexdigest() for t in texts]
        have = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            have.update(self.db.execute(f"select k, v from v where k in ({','.join('?' * len(part))})", part))
        need = sorted({(k, t) for k, t in zip(keys, texts) if k not in have}, key=lambda x: len(x[1]))
        blocks = [need[i:i + 64] for i in range(0, len(need), 64)]
        with ThreadPoolExecutor(4) as pool:
            for block, got in zip(blocks, pool.map(lambda b: self.embed([t for _, t in b]), blocks)):
                new = [(k, np.array(v, np.float16).tobytes()) for (k, _), v in zip(block, got)]
                have.update(new)
                self.db.executemany("insert or replace into v values(?,?)", new)
                self.db.commit()
        m = np.array([np.frombuffer(have[k], np.float16) for k in keys], np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True)


def rank(complaint, found, vectors):
    """Bulletins, best first."""
    if not found:
        return []
    texts = [b["text"][:SHOW] for b in found]
    unit = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    near = vectors(texts) @ vectors([TASK + complaint[:1200]])[0]
    score = unit(near) + WORDS * unit(shared_words(complaint, texts))
    return [dict(found[i], score=float(score[i])) for i in np.argsort(-score)]
