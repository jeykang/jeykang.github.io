"""Build the site into dist/.

    pip install -r requirements.txt
    python build.py            build once
    python build.py --serve    build, then preview at http://localhost:8000
"""

import datetime
import functools
import hashlib
import html
import http.server
import io
import re
import shutil
import sys
import tomllib
from pathlib import Path

import jinja2
from fontTools import subset
from fontTools.ttLib import TTFont
from markupsafe import Markup

import town

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"

# Hangul, with any digits, spaces or punctuation between two Hangul letters.
HANGUL = "\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3"
KOREAN = re.compile(f"(?:\\d+(?=[{HANGUL}]))?[{HANGUL}](?:[^<>()\\[\\]A-Za-z]*[{HANGUL}])?")

# The three research drawings share one frame (x, y, width, height) so the
# interchange stays put while the page scrolls between sheets. The splats extend
# past the frame to fill windows wider or taller than it.
FRAME = (-222, -200, 420, 420)
SPLATS = (-322, -310, 620, 640)

TIERS = ["Gold", "Silver", "Bronze", "Files"]


def typeset(text):
    """Curl apostrophes, and mark Korean so that it gets Korean fonts and voices."""
    text = html.escape(str(text), quote=False).replace("'", "\u2019")
    return Markup(KOREAN.sub(lambda m: f'<span lang="ko">{m[0]}</span>', text))


def authors(text, me):
    """Set one name in bold, and keep double initials such as J.-S. on one line."""
    text = str(typeset(text)).replace(me, f"<b>{me}</b>")
    return Markup(re.sub(r"\w\.-\w\.", r'<span class="initials">\g<0></span>', text))


def long_date(day):
    return f"{day:%B} {day.day}, {day.year}"


def write(name, data):
    path = DIST / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


def hangul_font(pages):
    """Subset the Korean font to the characters used on the site.

    Pretendard's licence reserves its name, so the subset is renamed.
    """
    used = set()
    for page in pages:
        for run in re.findall(r'<span lang="ko">(.*?)</span>', page):
            used |= set(html.unescape(run))
    if not used:
        return None
    options = subset.Options(flavor="woff2", layout_features=["kern"], name_IDs=[], notdef_outline=True)
    font = TTFont(ROOT / "fonts/pretendard/PretendardVariable.woff2", recalcTimestamp=False)
    missing = {c for c in used if ord(c) not in font.getBestCmap()}
    if missing:
        sys.exit(f"The Korean font has no glyph for: {' '.join(sorted(missing))}")
    cutter = subset.Subsetter(options)
    cutter.populate(text="".join(used))
    cutter.subset(font)
    font["name"].names = []
    for name_id, value in ((1, "Site Hangul"), (2, "Regular"), (4, "Site Hangul"), (6, "SiteHangul")):
        font["name"].setName(value, name_id, 3, 1, 0x409)
    font.flavor = "woff2"
    out = io.BytesIO()
    font.save(out)
    return out.getvalue()


def build():
    content = tomllib.loads((ROOT / "content.toml").read_text("utf-8"))
    me = content["publications"]["me"]

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(ROOT / "templates"), autoescape=True,
        undefined=jinja2.StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    env.filters.update(typeset=typeset, authors=functools.partial(authors, me=me), long_date=long_date)

    colours = dict(re.findall(r"--([a-z]+):\s*(#[0-9a-f]{6})", (ROOT / "static/style.css").read_text("utf-8")))
    mark = town.mark()
    static = ROOT / "static"
    assets = {path.relative_to(static).as_posix(): path.read_bytes() for path in static.rglob("*") if path.is_file()}
    # On a tile of its own, the tab icon shows up on light and dark browser tabs.
    assets["favicon.svg"] = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-10 -10 120 120">'
        f'<path fill="{colours["field"]}" d="M-10-10h120v120h-120z"/>'
        f'<path fill="none" stroke="{colours["ink"]}" stroke-width="13" d="{mark}"/></svg>').encode()
    assets["splats.svg"] = town.splats(
        shades={colours["paper"]: 52, colours["haze"]: 26, "#8b919e": 13, colours["signal"]: 9},
        floor=["#161b26", "#1c2230", "#252c3a"], box=SPLATS).encode()

    def asset(name):
        """A file's address. It changes with the contents, so that browsers
        never show a new page with an old, cached stylesheet."""
        return f"{name}?v={hashlib.sha256(assets[name]).hexdigest()[:8]}"

    shared = {
        **content,
        "asset": asset,
        "colours": colours,
        "year": max(datetime.date.today().year, content["cv"]["updated"].year),
        "mark": mark,
        "frame": " ".join(map(str, FRAME)),
        "splats": SPLATS,
    }
    pages = {
        "index.html": env.get_template("index.html").render(
            shared, page="home", path="/", symbols=town.symbols(), circuits=town.circuit_json(), cars=town.cars(), car=town.CAR,
            stack=town.stack(TIERS)),
        "cv.html": env.get_template("cv.html").render(shared, page="cv", path="/cv.html"),
    }

    if DIST.exists():
        shutil.rmtree(DIST)
    for name, data in {**assets, **pages}.items():
        write(name, data)
    write("fonts/archivo.woff2", (ROOT / "fonts/archivo/Archivo-latin-variable.woff2").read_bytes())
    write("fonts/archivo-OFL.txt", (ROOT / "fonts/archivo/OFL.txt").read_bytes())
    font = hangul_font(pages.values())
    if font:
        write("fonts/hangul.woff2", font)
        write("fonts/hangul-OFL.txt", (ROOT / "fonts/pretendard/OFL.txt").read_bytes())
    write("CNAME", content["site"]["url"].split("//")[1] + "\n")

    for path in sorted(DIST.rglob("*")):
        if path.is_file():
            print(f"{path.stat().st_size:>8,}  {path.relative_to(ROOT)}")


def serve(port=8000):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DIST))
    print(f"\nhttp://localhost:{port}  (Ctrl+C to stop)")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()


if __name__ == "__main__":
    build()
    if "--serve" in sys.argv[1:]:
        serve()
