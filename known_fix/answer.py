"""Let the model read the best matches and point at the ones about the same fault. Code checks what it points at."""
import re

from . import llm
from .search import SHOW

READ = 8
SCHEMA = dict(type="object", additionalProperties=False, required=["fault", "matches"], properties=dict(
    fault=dict(type="string", description="the owner's fault in a few words"),
    matches=dict(type="array", items=dict(type="object", additionalProperties=False, required=["bulletin", "quote", "sure"], properties=dict(
        bulletin=dict(type="integer"), quote=dict(type="string"), sure=dict(type="boolean"))))))
SYSTEM = """A car owner describes a fault. You get numbered service bulletins that the maker sent to its dealers for this car.
Point at the bulletins that describe the SAME fault: the same part misbehaving in the same way. At most 3, best first.
A bulletin about the same part but a different problem is not a match. If none describes the fault, return an empty list; that is a good answer.
quote: copy 5 to 25 words from the bulletin, letter for letter, that show it is the same fault.
sure: true only if the symptom in the bulletin is clearly the owner's symptom."""

AGAIN = dict(type="object", additionalProperties=False, required=["owner", "bulletin", "same"], properties=dict(
    owner=dict(type="string"), bulletin=dict(type="string"), same=dict(type="string", enum=["yes", "partly", "no"])))
SECOND = """Compare a car owner's complaint with one service bulletin of the maker.
owner: what goes wrong in the owner's car, in at most 12 words. bulletin: what goes wrong according to the bulletin, in at most 12 words ("nothing" if it only announces a part, a feature or a procedure).
same: "yes" if the bulletin is about the owner's symptom or the owner's failed part, "partly" if only the area of the car is the same, "no" otherwise."""


def plain(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def read(complaint, ranked, ask=llm.ask):
    """Returns (matches, thrown): thrown are answers whose quote is not in the bulletin."""
    top = ranked[:READ]
    if not top:
        return [], []
    user = "\n\n".join(f"[{i}] {b['text'][:SHOW]}" for i, b in enumerate(top, 1)) + f"\n\nThe owner says: {complaint[:1500]}"
    good, thrown, used = [], [], set()
    for m in ask(SYSTEM, user, SCHEMA)["matches"][:3]:
        if len(m["quote"]) >= 239:  # stopped at the length limit, maybe inside a word
            m["quote"] = m["quote"].rsplit(" ", 1)[0]
        i, q = m["bulletin"], plain(m["quote"])
        if not 1 <= i <= len(top) or i in used:
            continue
        used.add(i)
        ok = len(q.split()) >= 3 and q in plain(top[i - 1]["text"][:SHOW])
        (good if ok else thrown).append(dict(top[i - 1], quote=m["quote"].strip(" .\"'"), sure=bool(m["sure"])))
    for b in good:  # read alone, a bulletin is judged more strictly than in a list of eight
        if b["sure"]:
            b["sure"] = ask(SECOND, f"The owner says: {complaint[:1500]}\n\nThe bulletin: {b['text'][:SHOW]}", AGAIN)["same"] == "yes"
    good.sort(key=lambda b: not b["sure"])
    return good, thrown
