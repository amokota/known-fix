"""Local page: python -m known_fix.server, then open http://localhost:8781"""
import json
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from .answer import read
from .search import DATA, Vectors, bulletins, connect, rank

PAGE = Path(__file__).parent.parent / "site" / "index.html"
busy = Lock()


def document(b):
    """Link to the maker's own PDF at NHTSA, when it is under one of the two usual names."""
    for end in ("0001", "9999"):
        url = f"https://static.nhtsa.gov/odi/tsbs/{b['added'][:4]}/MC-{b['id']}-{end}.pdf"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "known-fix"}), timeout=6):
                return url
        except (urllib.error.URLError, TimeoutError):
            pass
    return None


def look(make, model, year, words, db, vectors):
    found = bulletins(db, make, model, year)
    ranked = rank(words, found, vectors)
    good, _ = read(words, ranked)
    keep = ("id", "number", "date", "kind", "part", "text")
    shape = lambda b: {k: b[k] for k in keep}
    picked = {b["id"] for b in good}
    return dict(count=len(found), matches=[dict(shape(b), quote=b["quote"], sure=b["sure"], url=document(b)) for b in good],
                near=[shape(b) for b in ranked[:5] if b["id"] not in picked])


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u, q = urlparse(self.path), {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        db = self.server.db
        if u.path == "/":
            return self.send(PAGE.read_bytes(), "text/html")
        if u.path == "/makes":
            return self.send(self.server.makes)
        if u.path == "/models":
            return self.send([r[0] for r in db.execute("select distinct model from car where make=? order by model", (q.get("make", ""),))])
        if u.path == "/years":
            return self.send([r[0] for r in db.execute("select distinct year from car where make=? and model=? order by year desc", (q.get("make", ""), q.get("model", "")))])
        self.send(dict(error="not found"), code=404)

    def do_POST(self):
        if self.path != "/look":
            return self.send(dict(error="not found"), code=404)
        try:
            q = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 20000)))
            words = str(q["words"]).strip()
            if len(words.split()) < 3:
                return self.send(dict(error="Describe the fault in a few more words."), code=400)
            with busy:
                self.send(look(q["make"], q["model"], int(q["year"]), words, self.server.db, self.server.vectors))
        except json.JSONDecodeError:
            self.send(dict(error="The language model gave no usable answer. Try again."), code=502)
        except (KeyError, ValueError) as e:
            self.send(dict(error=f"The request could not be read ({type(e).__name__})."), code=400)
        except (urllib.error.URLError, OSError):
            self.send(dict(error="The language model does not answer. Start Ollama and try again."), code=503)

    def log_message(self, *a):
        pass


def main(port=8781):
    if not (DATA / "bulletins.sqlite").exists():
        sys.exit("Run python build.py first.")
    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    s.db, s.vectors = connect(), Vectors()
    # makes with many bulletins first in quality: anything with fewer than 30 is mostly trailers and parts
    s.makes = [r[0] for r in s.db.execute("select make from car group by make having count(*) >= 30 order by make")]
    print(f"http://localhost:{port}", flush=True)
    s.serve_forever()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8781)
