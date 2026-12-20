"""The live demo: one visitor's updates, honest reasons, and replays that cannot see ahead."""

import copy
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from cognitiverec.config import load_config
from cognitiverec.demo.engine import DemoService, split_title
from cognitiverec.demo.server import PAGE, DemoApp
from cognitiverec.study.server import json_handler


@pytest.fixture(scope="module")
def service(dataset):
    settings = copy.deepcopy(load_config("demo"))
    settings["model_c"]["n_factors"] = 4
    return DemoService(dataset, settings, seed=0)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Godfather, The (1972)", ("The Godfather", "1972")),
        ("Boot, Das (1981)", ("Das Boot", "1981")),
        ("Cité, La (City, The) (1995)", ("La Cité", "1995")),
        ("unknown", ("unknown", "")),
    ],
)
def test_titles_are_readable(raw, expected):
    assert split_title(raw) == expected


def test_rating_updates_the_list_and_hides_the_film(service):
    visitor = service.visitor_from_likes([0, 2, 4, 6, 8])
    first = visitor.page()
    shown = [film["id"] for film in first["films"]]
    assert len(shown) == 10 and not set(shown) & {0, 2, 4, 6, 8}
    visitor.rate(shown[0], 1)
    second = visitor.page()
    assert shown[0] not in [film["id"] for film in second["films"]]
    assert [film["id"] for film in second["dislikes"]] == [shown[0]]
    # The disliked film itself is not counted as a film the model chose to drop.
    assert shown[0] not in [film["id"] for film in second["changes"]["ours"]["left"]]
    with pytest.raises(ValueError, match="already rated"):
        visitor.rate(shown[0], 5)


def test_more_films_follow_the_top_ten(service):
    visitor = service.visitor_from_likes([0, 2, 4, 6, 8])
    page = visitor.page()
    ids = [film["id"] for film in page["films"] + page["more"]]
    assert len(page["films"]) == 10 and len(page["more"]) == 20
    assert len(set(ids)) == 30 and not set(ids) & set(visitor.stars)
    scores = visitor.model.score(visitor.id)[ids]
    assert (np.diff(scores) <= 1e-12).all()  # one ranking, continued


def test_search_by_title_genre_and_both(service, dataset):
    by_title = service.search("ITEM 1!")  # any case, punctuation ignored
    names = [film["title"] for film in by_title["films"]]
    assert by_title["total"] == 11  # item 1 and item 10 to 19
    assert all(name.startswith("item 1") for name in names)
    assert service.search("no such film") == {"total": 0, "films": []}

    beta = service.search("", "Beta")
    assert beta["total"] == 15 and all("Beta" in film["genres"] for film in beta["films"])
    both = service.search("item 1", "Beta")
    assert 0 < both["total"] < min(by_title["total"], beta["total"])
    assert service.genres == ["Alpha", "Beta", "Gamma", "Delta"]


def test_search_pages_do_not_overlap_and_show_own_ratings(service):
    first = service.search("item", stars={service.by_popularity[0]: 4.0})
    second = service.search("item", start=20)
    ids = [film["id"] for film in first["films"] + second["films"]]
    assert first["total"] == 60 and len(ids) == len(set(ids)) == 40
    assert first["films"][0]["stars"] == 4.0 and first["films"][1]["stars"] is None
    assert ids[0] == service.by_popularity[0]  # best known first


def test_the_dislike_switch_turns_the_penalty_on_and_off(service):
    visitor = service.visitor_from_likes([0, 2, 4, 6, 8])
    visitor.rate(10, 1)
    with_memory = visitor.model.score(visitor.id)
    visitor.configure(learn_from_dislikes=False, lesser_known=False)
    assert not np.allclose(with_memory, visitor.model.score(visitor.id))


def test_the_named_reason_really_supports_the_film(service):
    visitor = service.visitor_from_likes([0, 2, 4, 6, 8])
    titles = {service.film(f)["title"]: f for f in visitor.model.memory[visitor.id]}
    scores = visitor.model.score(visitor.id)
    named = [film for film in visitor.page()["films"] if film["because"]]
    assert named
    for film in named:
        entry = visitor.model.memory[visitor.id].index(titles[film["because"]])
        assert visitor.model.score_without(visitor.id, entry)[film["id"]] < scores[film["id"]]


def test_replay_makes_each_list_before_its_rating(service):
    user = int(next(iter(service.phase.streams)))
    steps = service._replay(copy.deepcopy(service.replay_model), user)
    seen = set(service.phase.seen_items(user).tolist())
    for step in steps:
        assert not seen & set(step["list"])
        place = step["place"]["ours"]
        assert (step["film"] in step["list"]) == (place is not None)
        if place:
            assert step["list"][place - 1] == step["film"]
        seen.add(step["film"])
    again = service._replay(copy.deepcopy(service.replay_model), user)
    assert again == steps  # the shared models are left untouched


def test_replaying_many_people_adds_up(service):
    result = service.replay_many(20)
    counts = [result[f"people_{name}"] for name in ("ahead", "tied", "behind")]
    assert sum(counts) == result["people"] == 20
    gap = result["hit_rate"]["ours"] - result["hit_rate"]["ease"]
    assert result["ahead_of_ease"]["points"] == pytest.approx(gap)


def test_the_server_answers_over_http(service):
    server = ThreadingHTTPServer(("127.0.0.1", 0), json_handler(DemoApp(service).routes(), PAGE))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(path, **body):
        request = urllib.request.Request(base + path, json.dumps(body).encode(), method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)

    try:
        with urllib.request.urlopen(base, timeout=10) as response:
            assert b"CognitiveRec" in response.read()
        assert post("/api/films")["minimum"] == 5
        assert post("/api/search", text="item 1")["total"] == 11  # works before starting
        page = post("/api/start", member=True)
        rated = post("/api/search", visitor=page["visitor"], text="item")["films"]
        assert any(film["stars"] for film in rated)
        film = page["films"][0]["id"]
        updated = post("/api/rate", visitor=page["visitor"], film=film, stars=1)
        assert film not in [f["id"] for f in updated["films"]]
        post("/api/switch", visitor=page["visitor"], learn_from_dislikes=True, lesser_known=True)
        assert post("/api/replay")["steps"]
        with pytest.raises(urllib.error.HTTPError) as problem:
            post("/api/rate", visitor="nobody", film=1, stars=5)
        assert "start again" in json.load(problem.value)["error"]
    finally:
        server.shutdown()
        server.server_close()
