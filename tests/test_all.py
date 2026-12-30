from known_fix.answer import read
import sqlite3

import numpy as np
import pytest

from build import clean, main as build
from evaluate import without_hint
from known_fix import answer, search


@pytest.fixture
def db():
    d = sqlite3.connect(":memory:")
    d.executescript("create table bulletin(id integer primary key, number, added, date, kind, part, text); create table car(make, model, year integer, id integer)")
    T = ["Engine nearly stalls when coming to a stop, replace the torque converter.", "Squeak from the rear axle when turning into a driveway.", "Radio does not answer when the button is pressed."]
    for i, t in enumerate(T + [T[0]], 1):
        d.execute("insert into bulletin values(?,?,?,?,?,?,?)", (i, f"B-{i}", "20230101", f"2023010{i}", "Service Bulletin", "ENGINE", t))
        d.execute("insert into car values('SUBARU','OUTBACK',2011,?)", (i,))
    return d


def fake(texts):
    keys = ("stall", "squeak", "radio")
    return [[float(k in t.lower()) + .01 for k in keys] for t in texts]


def test_copies_become_one_and_the_newest_stays(db):
    b = search.bulletins(db, "SUBARU", "OUTBACK", 2011)
    assert len(b) == 3 and b[0]["id"] == 4 and b[0]["same"] == [1]
    assert search.bulletins(db, "SUBARU", "OUTBACK", 1999) == []


def test_best_match_comes_first_and_vectors_are_kept(db, tmp_path):
    calls = []
    v = search.Vectors(tmp_path / "v.sqlite", lambda t: calls.append(len(t)) or fake(t))
    b = search.bulletins(db, "SUBARU", "OUTBACK", 2011)
    for _ in range(2):
        assert "Squeak" in search.rank("a squeak when I turn", b, v)[0]["text"]
    assert sum(calls) == 4  # three bulletins and one question, once
    assert search.rank("anything", [], v) == []


def test_shared_words_ignore_filler():
    s = search.shared_words("the car is on the radio", ["the car is on the road", "radio fault"])
    assert s[1] > s[0] == 0


def say(*m):
    return lambda system, *a: dict(same="yes") if system == answer.SECOND else dict(fault="", matches=[dict(bulletin=b, quote=q, sure=s) for b, q, s in m])


def test_only_real_quotes_pass():
    b = [dict(text="Engine nearly stalls when coming to a stop.", id=1), dict(text="Radio fault in the dash.", id=2)]
    good, thrown = answer.read("x", b, say((1, "nearly stalls when coming", True), (2, "engine explodes at once", True)))
    assert [g["id"] for g in good] == [1] and [t["id"] for t in thrown] == [2]
    good, _ = answer.read("x", b, say((9, "nearly stalls when", True), (1, "stalls", True), (1, "nearly stalls when", True)))
    assert good == []  # unknown number, quote too short, second try for the same bulletin
    assert answer.read("x", [], None) == ([], [])


def test_hint_is_removed_from_test_complaints():
    t = without_hint("The engine dies at stops. See bulletin [number]. Dealer refused [number] repair. It is unsafe.")
    assert t == "The engine dies at stops. It is unsafe."


def test_build_reads_the_agency_format(tmp_path):
    import zipfile
    line = lambda i, y, t: "\t".join([i, "", "20230101", "B1", "20230102", "", "Service Bulletin", "KIA", "FORTE", y, "ENGINE", "", "", t])
    for p, body in (("2020-2024", [line("1", "2017", "Engine bearing damage \ufffd fix"), line("1", "2018", "Engine bearing damage \ufffd fix"), line("2", "9999", "Tool list for all dealers")]), ("2025-2026", [line("3", "2017", "x")])):
        with zipfile.ZipFile(tmp_path / f"{p}.zip", "w") as z:
            z.writestr("a.txt", "\n".join(body))
    build(tmp_path)
    d = sqlite3.connect(tmp_path / "bulletins.sqlite")
    assert d.execute("select count(*) from bulletin").fetchone()[0] == 2 and d.execute("select count(*) from car").fetchone()[0] == 2
    assert clean("a\n  b") == "a b"


def test_a_runaway_quote_is_cut_and_still_checked():
    from known_fix import llm
    text = "The brake pedal may pulsate when stopping from highway speed because of uneven rotor wear. " * 4
    b = dict(id=1, text=text, same=[], number="X1")
    good, thrown = read("pedal shakes when I brake", [b], ask=say((1, text[:240], True)))
    assert len(good) == 1 and not thrown and text.startswith(good[0]["quote"])
    assert llm.bounded(dict(type="array", items=dict(type="string")))== dict(type="array", items=dict(type="string", maxLength=240), maxItems=3)


def test_a_second_look_can_turn_sure_into_maybe():
    b = [dict(text="A new battery is now available for this car.", id=1), dict(text="Battery drains overnight because of the radio.", id=2)]
    first = say((1, "new battery is now available", True), (2, "battery drains overnight", True))
    ask = lambda system, user, schema: dict(same="partly" if "new battery" in user else "yes") if system == answer.SECOND else first(system, user, schema)
    good, _ = answer.read("battery is empty every morning", b, ask)
    assert [(g["id"], g["sure"]) for g in good] == [(2, True), (1, False)]
