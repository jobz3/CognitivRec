"""What the demo computes: one visitor's live recommendations, and replays of real people.

The models are the ones in the report, fitted and updated through the same `fit`, `score` and
`observe` calls. Nothing is precomputed or scripted.
"""

from __future__ import annotations

import copy
import re
import time
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from cognitiverec.data import Dataset, chronological_split
from cognitiverec.evaluation.protocol import rank_top_k, test_phase
from cognitiverec.evaluation.stats import bootstrap_ci
from cognitiverec.models import EASE, CognitiveRecommender

LIST_LENGTH = 10  # the list that is compared with EASE, and that the report measures
MORE_FILMS = 20  # the next best films, shown below it
SEARCH_PAGE = 20
MIN_START = 5
NOT_FOR_ME = 1
ARTICLES = "The|A|An|La|Le|Les|L'|Il|El|Das|Der|Die"


def split_title(raw: str) -> tuple[str, str]:
    """Turn "Godfather, The (1972)" into ("The Godfather", "1972")."""
    year = re.search(r"\((\d{4})\)\s*$", raw)
    name = raw[: year.start()].strip() if year else raw
    name = re.sub(r"\s*\(.*\)$", "", name)  # alternative titles
    article = re.match(rf"(.*), ({ARTICLES})$", name)
    if article:
        gap = "" if article[2].endswith("'") else " "
        name = article[2] + gap + article[1]
    return name, year[1] if year else ""


def searchable(text: str) -> str:
    """Lower case, without accents or punctuation, so "wall-e" and "amelie" find their films."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", plain).strip()


class Visitor:
    """One person using the service. The model is fitted once, then updated rating by rating."""

    def __init__(self, service: DemoService, ratings: list[tuple[int, float]]) -> None:
        self.service = service
        self.id = service.dataset.n_users  # one more than the last MovieLens user
        self.stars = dict(ratings)
        now = time.time()
        own = pd.DataFrame(
            {"user": self.id, "item": list(self.stars), "rating": list(self.stars.values())}
        ).assign(timestamp=int(now))
        own["rating"] = own["rating"].astype(float)
        settings = service.settings
        self.model = CognitiveRecommender(
            **settings["model_c"],
            exploration_top_n=settings["exploration_top_n"],
            dislike_memory_size=settings["dislike_memory_size"],
        ).fit(
            pd.concat([service.dataset.interactions, own], ignore_index=True),
            self.id + 1,
            service.dataset.n_items,
        )
        self.configure(learn_from_dislikes=True, lesser_known=False)
        self.shown: dict[str, list[int]] = {"ours": [], "ease": []}

    def configure(self, learn_from_dislikes: bool, lesser_known: bool) -> None:
        settings = self.service.settings
        self.model.dislike_weight = settings["dislike_weight"] if learn_from_dislikes else 0.0
        self.model.exploration_beta = settings["exploration_beta"] if lesser_known else 0.0

    def rate(self, film: int, stars: int) -> None:
        if not 0 <= film < self.service.dataset.n_items or stars not in (1, 2, 3, 4, 5):
            raise ValueError("Unknown film or rating.")
        if film in self.stars:
            raise ValueError("You have already rated this film.")
        self.stars[film] = float(stars)
        self.model.observe(self.id, film, float(stars), time.time())

    def page(self) -> dict[str, Any]:
        """Return the current lists, why each film is there, and what changed since last time."""
        started = time.perf_counter()
        self.model.set_request_time(self.id, time.time())
        rated = np.fromiter(self.stars, dtype=np.int64)
        scores = self.model.score(self.id)
        ranked = rank_top_k(scores, rated, LIST_LENGTH + MORE_FILMS)
        films = ranked[:LIST_LENGTH]
        elapsed = 1000 * (time.perf_counter() - started)

        if self.model.exploration_beta > 0:
            usual = self.model._reward(self.id, self.model.memory[self.id])
            plain = set(rank_top_k(usual, rated, LIST_LENGTH).tolist())
        else:
            plain = set(ranked.tolist())
        liked = [film for film, stars in self.stars.items() if stars >= 4]
        lists = {"ours": films.tolist(), "ease": self.service.ease_list(liked, rated)}
        changes = {
            name: {
                "entered": [f for f in new if f not in self.shown[name]]
                if self.shown[name]
                else [],
                "left": [
                    self.service.film(f)
                    for f in self.shown[name]
                    if f not in new and f not in self.stars
                ],
            }
            for name, new in lists.items()
        }
        self.shown = lists
        self.model.record_impression(films)
        reasons = self._reasons(scores, ranked)
        cards = [{**self.service.film(f), "because": reasons[f]} for f in ranked.tolist()]
        for card in cards[:LIST_LENGTH]:
            card["lesser_known"] = card["id"] not in plain
        return {
            "films": cards[:LIST_LENGTH],
            "more": cards[LIST_LENGTH:],
            "ease": [self.service.film(f) for f in lists["ease"]],
            "changes": changes,
            "milliseconds": round(elapsed, 1),
            "ratings": len(self.stars),
            "recent_likes": [self.service.film(f) for f in self.model.memory[self.id][::-1][:8]],
            "dislikes": [self.service.film(f) for f in self.model.dislikes[self.id][::-1]],
        }

    def _reasons(self, scores: np.ndarray, films: np.ndarray) -> dict[int, str | None]:
        """Name the recent like that lifts each film most, found by actually removing it.

        This is the deletion test from RQ3, not the attention weight, so the named film always
        supports the recommendation. None means long-term taste, not one recent film.
        """
        memory = self.model.memory[self.id]
        if not memory:
            return dict.fromkeys(films.tolist())
        drops = np.stack(
            [scores - self.model.score_without(self.id, entry) for entry in range(len(memory))]
        )[:, films]
        best = drops.argmax(axis=0)
        return {
            int(film): self.service.film(memory[best[i]])["title"]
            if drops[best[i], i] > 0
            else None
            for i, film in enumerate(films)
        }


class DemoService:
    """Everything shared between visitors. Fitting it takes a second or two."""

    def __init__(
        self,
        dataset: Dataset,
        settings: dict[str, Any],
        seed: int | None = None,
        images: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.dataset = dataset
        self.images = images or {}
        self.settings = settings
        self.rng = np.random.default_rng(seed)
        self.titles = [split_title(title) for title in dataset.item_titles]
        self.popularity = np.bincount(dataset.interactions["item"], minlength=dataset.n_items)
        self.by_popularity = np.argsort(-self.popularity, kind="stable").tolist()
        # The raw title also holds alternative titles, such as the English one of a foreign film.
        self.search_text = [
            f" {searchable(title)} {searchable(raw)}"
            for (title, _), raw in zip(self.titles, dataset.item_titles, strict=True)
        ]
        used = dataset.item_genres.sum(axis=0)
        self.genres = [
            name
            for name, films in zip(dataset.genre_names, used, strict=True)
            if films and name != "unknown"
        ]
        regularization = settings["ease_regularization"]
        self.ease = EASE(regularization).fit(dataset.interactions, dataset.n_users, dataset.n_items)
        # Replays use the per-user test split, so no model has seen the ratings being replayed.
        self.phase = test_phase(dataset, chronological_split(dataset.interactions))
        self.replay_model = self.phase.fit(CognitiveRecommender(**settings["model_c"]))
        self.replay_ease = self.phase.fit(EASE(regularization))

    def film(self, film: int) -> dict[str, Any]:
        title, year = self.titles[film]
        flags = np.flatnonzero(self.dataset.item_genres[film])
        names = [self.dataset.genre_names[flag] for flag in flags]
        return {
            "id": int(film),
            "title": title,
            "year": year,
            "genres": names,
            "image": self.images.get(self.dataset.item_titles[film]),
        }

    def ease_list(self, liked: list[int], rated: np.ndarray) -> list[int]:
        scores = self.ease.weights[liked].sum(axis=0)
        return rank_top_k(scores, rated, LIST_LENGTH).tolist()

    def well_known(self, count: int = 40) -> list[dict[str, Any]]:
        return [self.film(f) for f in self.by_popularity[:count]]

    def search(
        self, text: str, genre: str = "", start: int = 0, stars: dict[int, float] | None = None
    ) -> dict[str, Any]:
        """Find films by title, genre or both, best known first. No text lists the whole genre.

        Every word has to start a word of the title, so "star tr" finds Star Trek. Titles that
        begin with the text come first. `stars` adds the visitor's own ratings to the results.
        """
        words = searchable(text).split()
        flag = self.dataset.genre_names.index(genre) if genre in self.genres else None
        found = [
            film
            for film in self.by_popularity
            if all(f" {word}" in self.search_text[film] for word in words)
            and (flag is None or self.dataset.item_genres[film, flag])
        ]
        begins = " " + " ".join(words)
        found.sort(key=lambda film: not self.search_text[film].startswith(begins))
        start = max(0, start)
        return {
            "total": len(found),
            "films": [
                {**self.film(film), "stars": (stars or {}).get(film)}
                for film in found[start : start + SEARCH_PAGE]
            ],
        }

    def visitor_from_likes(self, films: list[int]) -> Visitor:
        known = [f for f in dict.fromkeys(films) if 0 <= f < self.dataset.n_items]
        if len(known) < MIN_START:
            raise ValueError(f"Pick at least {MIN_START} films you like.")
        return Visitor(self, [(f, 5.0) for f in known])

    def visitor_from_member(self) -> Visitor:
        """Start from the ratings of a MovieLens member drawn at random."""
        member = int(self.rng.integers(self.dataset.n_users))
        rows = self.dataset.interactions
        rows = rows[rows["user"] == member].sort_values("timestamp", kind="stable")
        return Visitor(self, list(zip(rows["item"].tolist(), rows["rating"].tolist(), strict=True)))

    def _replay(self, model: CognitiveRecommender, user: int) -> list[dict[str, Any]]:
        """Play one person's later ratings in order. Every list is made before its rating."""
        seen = self.phase.seen_items(user).tolist()
        profile = self.replay_ease.profiles[user].copy()
        steps = []
        for row in self.phase.streams[user].itertuples(index=False):
            film, stars, when = int(row.item), float(row.rating), float(row.timestamp)
            hidden = np.array(seen)
            model.set_request_time(user, when)
            lists = {
                "ours": rank_top_k(model.score(user), hidden, LIST_LENGTH),
                "ease": rank_top_k(profile @ self.replay_ease.weights, hidden, LIST_LENGTH),
                "popular": rank_top_k(self.phase.popularity, hidden, LIST_LENGTH),
            }
            places = {name: np.flatnonzero(films == film) for name, films in lists.items()}
            steps.append(
                {
                    "film": film,
                    "stars": int(stars),
                    "list": lists["ours"].tolist(),
                    "place": {n: int(p[0]) + 1 if len(p) else None for n, p in places.items()},
                }
            )
            model.observe(user, film, stars, when)
            profile[film] = float(stars >= self.replay_ease.positive_threshold)
            seen.append(film)
        return steps

    def replay_one(self) -> dict[str, Any]:
        """Replay one person, drawn at random so that nobody can pick a flattering example."""
        user = int(self.rng.choice(list(self.phase.streams)))
        steps = self._replay(copy.deepcopy(self.replay_model), user)
        shown = {f for step in steps for f in [step["film"], *step["list"]]}
        return {
            "known_ratings": len(self.phase.seen_items(user)),
            "steps": steps,
            "films": {f: self.film(f) for f in shown},
        }

    def replay_many(self, people: int = 100) -> dict[str, Any]:
        """Replay many people and average over them, so nobody with a long history dominates."""
        everyone = list(self.phase.streams)
        chosen = self.rng.choice(everyone, size=min(people, len(everyone)), replace=False)
        model = copy.deepcopy(self.replay_model)
        rates, ratings = [], 0
        for user in map(int, chosen):
            steps = self._replay(model, user)
            ratings += len(steps)
            rates.append(
                [
                    np.mean([step["place"][name] is not None for step in steps])
                    for name in ("ours", "ease", "popular")
                ]
            )
        table = 100 * np.array(rates)
        gap = table[:, 0] - table[:, 1]
        mean, low, high = bootstrap_ci(gap, np.random.default_rng(0))
        return {
            "people": len(table),
            "ratings": ratings,
            "hit_rate": dict(zip(("ours", "ease", "popular"), table.mean(axis=0), strict=True)),
            "ahead_of_ease": {"points": mean, "low": low, "high": high},
            "people_ahead": int((gap > 0).sum()),
            "people_tied": int((gap == 0).sum()),
            "people_behind": int((gap < 0).sum()),
        }
