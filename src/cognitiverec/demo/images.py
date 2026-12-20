"""Free film images from Wikimedia Commons, shown live by the demo.

Commons only hosts freely licensed files, so it has few modern posters, which are copyrighted. It
does have the title logo of most well-known films and the original poster of many older ones. A
film with neither keeps the poster drawn by the page.

No image is stored in this project. `static/images.json` lists web addresses with their authors
and licences, and the visitor's browser loads each image from Wikimedia when it is shown. The list
is made once, because Wikimedia allows only about 15 lookups a minute, which a live demo would
exceed. Rebuild it with `uv run python -m cognitiverec.demo.images`, which takes about 15 minutes.

TMDB, the usual source of posters, is not used. Its terms exclude machine learning applications
unless there is a written agreement.
"""

from __future__ import annotations

import html
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
WIKIDATA = "https://www.wikidata.org/w/api.php"
COMMONS = "https://commons.wikimedia.org/w/api.php"
AGENT = "film-image-lookup/1.0 (non-commercial student demo)"
TIMEOUT = 30.0
GAP = 4.5  # seconds between lookups, to stay within what Wikimedia allows
TRIES = 6
WIDTH = 500
SKIP = ("Patton (1970)",)  # looked through by eye: this file is a photo of a display board
BATCH = 50  # the most titles these services accept at once
DIRECTOR, RELEASED, POSTER, LOGO, IMAGE = "P57", "P577", "P3383", "P154", "P18"

LIST = Path(__file__).with_name("static") / "images.json"
Image = dict[str, str]


def load_images() -> dict[str, Image]:
    """Return the saved list, keyed by the MovieLens title. Without it, every poster is drawn."""
    if not LIST.exists():
        return {}
    return json.loads(LIST.read_text(encoding="utf-8"))


def fetch_json(address: str, **query: str) -> dict[str, Any]:
    """Ask one question at a polite pace, and wait for as long as a busy server asks."""
    query = {"format": "json", "formatversion": "2", **query}
    request = urllib.request.Request(
        f"{address}?{urllib.parse.urlencode(query)}", headers={"User-Agent": AGENT}
    )
    for attempt in range(1, TRIES + 1):
        time.sleep(GAP)
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.load(response)
        except urllib.error.HTTPError as problem:
            if problem.code != 429 or attempt == TRIES:
                raise
            wait = problem.headers.get("Retry-After", "")
            time.sleep(float(wait) if wait.isdigit() else 60.0)
        except OSError:
            if attempt == TRIES:
                raise
    raise AssertionError("unreachable")


def describe(picture: bytes) -> tuple[bool, bool]:
    """Say whether a picture is wide, and whether it is too pale to show on white.

    Pale means that most of what is drawn would hardly be seen against a white background.
    """
    from PIL import Image as Pictures  # installed with Matplotlib, and needed only here

    with Pictures.open(io.BytesIO(picture)) as opened:
        pixels = np.asarray(opened.convert("RGBA"), dtype=float)
    visible = pixels[..., 3] > 128
    brightness = pixels[..., :3] @ [0.299, 0.587, 0.114]
    see_through = visible.mean() < 0.98
    pale = see_through and visible.any() and float(np.median(brightness[visible])) > 190
    return pixels.shape[1] > pixels.shape[0], bool(pale)


def _batches(values: list[str]) -> list[list[str]]:
    values = list(dict.fromkeys(values))
    return [values[start : start + BATCH] for start in range(0, len(values), BATCH)]


def _plain(text: str) -> str:
    """Credits arrive as HTML. Keep only the words."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


class ImageFinder:
    """Looks films up on Wikipedia, checks them on Wikidata and gets the file from Commons."""

    def __init__(self, fetch: Callable[..., dict[str, Any]] = fetch_json) -> None:
        self.fetch = fetch

    def find(self, films: dict[str, tuple[str, int]]) -> dict[str, Image]:
        """Return images for `films`, which maps any key to a title and a release year."""
        pages = {
            key: [f"{title} ({year} film)", f"{title} ({year} American film)"]
            + [f"{title} (film)", title]
            for key, (title, year) in films.items()
        }
        entries = self._entries([name for names in pages.values() for name in names])
        claims = self._claims(list(entries.values()))
        files: dict[str, tuple[str, str]] = {}
        for key, (_, year) in films.items():
            for name in pages[key]:
                found = claims.get(entries.get(name, ""))
                if found and self._is_this_film(found, year):
                    chosen = self._choose(found)
                    if chosen:
                        files[key] = chosen
                    break
        details = self._files([name for _, name in files.values()])
        return {
            key: {"kind": kind, **details[name]}
            for key, (kind, name) in files.items()
            if name in details
        }

    def _entries(self, titles: list[str]) -> dict[str, str]:
        """Map Wikipedia titles to Wikidata ids, following redirects."""
        found = {}
        for batch in _batches(titles):
            answer = self.fetch(
                WIKIPEDIA,
                action="query",
                redirects="1",
                prop="pageprops",
                ppprop="wikibase_item",
                titles="|".join(batch),
            )["query"]
            moved = {
                step["from"]: step["to"]
                for key in ("normalized", "redirects")
                for step in answer.get(key, [])
            }
            ids = {
                page["title"]: page["pageprops"]["wikibase_item"]
                for page in answer.get("pages", [])
                if "pageprops" in page
            }
            for title in batch:
                target = title
                for _ in range(3):
                    target = moved.get(target, target)
                if target in ids:
                    found[title] = ids[target]
        return found

    def _claims(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        found = {}
        for batch in _batches(ids):
            answer = self.fetch(
                WIKIDATA, action="wbgetentities", props="claims", ids="|".join(batch)
            )
            for key, entry in answer.get("entities", {}).items():
                found[key] = entry.get("claims", {})
        return found

    @staticmethod
    def _values(claims: dict[str, Any], claim: str) -> list[Any]:
        snaks = [statement["mainsnak"] for statement in claims.get(claim, [])]
        return [snak["datavalue"]["value"] for snak in snaks if "datavalue" in snak]

    def _choose(self, claims: dict[str, Any]) -> tuple[str, str] | None:
        """Prefer a poster, then a title logo. Other photos are skipped, as they rarely fit."""
        general = self._values(claims, IMAGE)
        for kind, claim in (("poster", POSTER), ("logo", LOGO)):
            named = [name for name in general if kind in name.lower()]
            for name in self._values(claims, claim) + named:
                return kind, name
        return None

    def _is_this_film(self, claims: dict[str, Any], year: int) -> bool:
        """A director and a release within a year of ours rule out books, songs and remakes."""
        released = [int(value["time"][1:5]) for value in self._values(claims, RELEASED)]
        return bool(self._values(claims, DIRECTOR)) and any(abs(y - year) <= 1 for y in released)

    def _files(self, names: list[str]) -> dict[str, Image]:
        """Get the address, author and licence of each Commons file."""
        found = {}
        for batch in _batches(names):
            answer = self.fetch(
                COMMONS,
                action="query",
                prop="imageinfo",
                iiprop="url|extmetadata",
                iiurlwidth=str(WIDTH),
                iiextmetadatafilter="Artist|LicenseShortName",
                titles="|".join(f"File:{name}" for name in batch),
            )["query"]
            renamed = {step["from"]: step["to"] for step in answer.get("normalized", [])}
            pages = {page["title"]: page for page in answer.get("pages", [])}
            for name in batch:
                title = f"File:{name}"
                info = pages.get(renamed.get(title, title), {}).get("imageinfo")
                if not info:
                    continue
                about = info[0].get("extmetadata", {})
                found[name] = {
                    "url": (info[0].get("thumburl") or info[0]["url"]).split("?")[0],
                    "page": info[0]["descriptionurl"],
                    "author": _plain(about.get("Artist", {}).get("value", ""))[:120],
                    "licence": _plain(about.get("LicenseShortName", {}).get("value", "")),
                }
        return found


def main() -> None:
    from cognitiverec.config import load_config, resolve_path
    from cognitiverec.data import load_movielens_100k
    from cognitiverec.demo.engine import split_title

    dataset = load_movielens_100k(resolve_path(load_config("demo"), "data"))
    films = {}
    for raw in dataset.item_titles:
        title, year = split_title(raw)
        if year:
            films[raw] = (title, int(year))
    print(f"Looking up {len(films)} films at a polite pace. This takes about 15 minutes.")
    images = ImageFinder().find(films)
    for title in SKIP:
        images.pop(title, None)
    print(f"Checking the shape and brightness of {len(images)} images, without keeping them.")
    for image in images.values():
        request = urllib.request.Request(image["url"], headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            wide, pale = describe(response.read())
        if wide:
            image["kind"] = "logo"  # a wide picture would be cropped if shown as a poster
        if pale:
            image["panel"] = "dark"
        time.sleep(0.3)
    text = json.dumps(dict(sorted(images.items())), ensure_ascii=False, indent=1)
    LIST.write_text(text + "\n", encoding="utf-8")
    posters = sum(image["kind"] == "poster" for image in images.values())
    print(f"Saved {len(images)} addresses: {posters} posters, {len(images) - posters} title logos.")


if __name__ == "__main__":
    main()
