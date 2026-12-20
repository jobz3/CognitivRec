"""Finding free film images: the right film, the right file, and a credit for its author."""

import copy

from cognitiverec.config import load_config
from cognitiverec.demo import images
from cognitiverec.demo.engine import DemoService
from cognitiverec.demo.images import COMMONS, WIKIDATA, WIKIPEDIA, ImageFinder, load_images


def claims(year, director=True, **files):
    """Build a Wikidata entry. File claims are given as poster, logo or image."""
    codes = {"poster": images.POSTER, "logo": images.LOGO, "image": images.IMAGE}
    value = {"time": f"+{year}-05-01T00:00:00Z"}
    entry = {images.RELEASED: [{"mainsnak": {"datavalue": {"value": value}}}]}
    if director:
        entry[images.DIRECTOR] = [{"mainsnak": {"datavalue": {"value": {"id": "Q1"}}}}]
    for kind, name in files.items():
        entry[codes[kind]] = [{"mainsnak": {"datavalue": {"value": name}}}]
    return entry


PAGES = {  # Wikipedia title: (Wikidata id, claims)
    "Fargo (1996 film)": ("Q10", claims(1996, image="Fargo logo.svg")),
    "Emma": ("Q11", claims(1996, director=False, image="Emma poster.jpg")),
    "Old Film (film)": ("Q12", claims(1940, poster="Old.jpg", logo="Old logo.svg")),
    "Wrong Year (film)": ("Q13", claims(1960, poster="Remake.jpg")),
    "Only Photo (film)": ("Q14", claims(1990, image="Wax museum.jpg")),
}


def fake_fetch(address, **query):
    if address == WIKIPEDIA:
        titles = query["titles"].split("|")
        moved = [t for t in titles if t == "Twelve (1995 film)"]
        pages = [
            {"title": t, "pageprops": {"wikibase_item": PAGES[t][0]}} for t in titles if t in PAGES
        ]
        if moved:
            pages.append({"title": "12 (film)", "pageprops": {"wikibase_item": "Q15"}})
        redirects = [{"from": t, "to": "12 (film)"} for t in moved]
        return {"query": {"pages": pages, "redirects": redirects}}
    if address == WIKIDATA:
        known = {**dict(PAGES.values()), "Q15": claims(1996, logo="Twelve.png")}
        return {"entities": {key: {"claims": known[key]} for key in query["ids"].split("|")}}
    assert address == COMMONS
    about = {
        "Artist": {"value": '<a href="//x">Ann&nbsp;Artist</a>'},
        "LicenseShortName": {"value": "CC0"},
    }
    return {
        "query": {
            "pages": [
                {
                    "title": title,
                    "imageinfo": [
                        {
                            "url": "https://u/" + title,
                            "thumburl": f"https://t/{title}?utm_source=x",
                            "descriptionurl": "https://c/" + title,
                            "extmetadata": about,
                        }
                    ],
                }
                for title in query["titles"].split("|")
            ]
        }
    }


def test_finder_checks_the_film_and_prefers_posters_then_logos():
    found = ImageFinder(fake_fetch).find(
        {
            "a": ("Fargo", 1996),
            "b": ("Emma", 1996),  # a book or a name, not a film
            "c": ("Old Film", 1940),
            "d": ("Wrong Year", 1932),  # an earlier film with the same name
            "e": ("Only Photo", 1990),  # a photo that is neither a poster nor a logo
            "f": ("Twelve", 1995),  # reached through a redirect, one year apart
            "g": ("Unknown", 1990),
        }
    )
    assert {key: image["kind"] for key, image in found.items()} == {
        "a": "logo",
        "c": "poster",
        "f": "logo",
    }
    assert found["c"] == {
        "kind": "poster",
        "url": "https://t/File:Old.jpg",  # without the tracking parameters
        "page": "https://c/File:Old.jpg",
        "author": "Ann Artist",
        "licence": "CC0",
    }


def test_films_carry_their_image_and_the_rest_are_drawn(dataset):
    settings = copy.deepcopy(load_config("demo"))
    settings["model_c"]["n_factors"] = 4
    picture = {"kind": "logo", "url": "https://t/1.png"}
    service = DemoService(dataset, settings, images={dataset.item_titles[1]: picture})
    assert service.film(1)["image"] == picture
    assert service.film(2)["image"] is None
    assert DemoService(dataset, settings).film(1)["image"] is None


def test_every_saved_address_is_free_and_hosted_by_wikimedia():
    for title, image in load_images().items():
        assert image["kind"] in ("poster", "logo"), title
        assert image["url"].startswith("https://") and ".wikimedia.org/" in image["url"], title
        assert image["page"].startswith("https://commons.wikimedia.org/"), title
        assert image["licence"], title
