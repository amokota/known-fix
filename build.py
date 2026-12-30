"""Download the makers' bulletins from NHTSA (46 MB) and store them by car in data/bulletins.sqlite."""
import io
import re
import sqlite3
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://static.nhtsa.gov/odi/ffdd/tsbs/TSBS_RECEIVED_{}.zip"
PERIODS = ("2020-2024", "2025-2026")


def rows(path):
    z = zipfile.ZipFile(path)
    for line in io.TextIOWrapper(z.open(z.infolist()[0]), encoding="utf8", errors="replace"):
        c = line.rstrip("\n").split("\t")
        if len(c) >= 14:
            yield c


def clean(text):
    return re.sub(r"\s+", " ", text.replace("�", "'")).strip()


def main(folder="data"):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    db = sqlite3.connect(folder / "bulletins.new")
    db.executescript("""drop table if exists bulletin; drop table if exists car;
        create table bulletin(id integer primary key, number text, added text, date text, kind text, part text, text text);
        create table car(make text, model text, year integer, id integer);""")
    for p in PERIODS:
        f = folder / f"{p}.zip"
        if not f.exists():
            print("downloading", p, file=sys.stderr)
            urllib.request.urlretrieve(URL.format(p), f.with_suffix(".part"))
            f.with_suffix(".part").rename(f)
        seen, cars = set(), set()
        for c in rows(f):
            text = clean(c[13])
            if len(text) < 15 or not c[0].isdigit():
                continue
            if c[0] not in seen:
                seen.add(c[0])
                db.execute("insert or ignore into bulletin values(?,?,?,?,?,?,?)", (int(c[0]), c[3], c[2], c[4], c[6], c[10], text))
            if c[9].isdigit() and c[9] != "9999":
                cars.add((c[7], c[8], int(c[9]), int(c[0])))
        db.executemany("insert into car values(?,?,?,?)", cars)
    db.execute("create index by_car on car(make, model, year)")
    db.commit()
    print(db.execute("select count(*) from bulletin").fetchone()[0], "bulletins,", db.execute("select count(*) from (select distinct make, model, year from car)").fetchone()[0], "cars")
    db.close()
    (folder / "bulletins.new").replace(folder / "bulletins.sqlite")


if __name__ == "__main__":
    main(*sys.argv[1:])
