"""Study logic: onboarding, the logged exploration policy and one participant's session.

Nothing here touches the network or the file system directly, so it can be tested on its own.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cognitiverec.data import Dataset
from cognitiverec.models import CognitiveRecommender

# What a participant can say about a recommended film, and how the model reads it as feedback.
# Interest in an unwatched film is treated as a positive signal, like a liked film.
RESPONSES: dict[str, dict[str, Any]] = {
    "watched_liked": {"label": "Watched it, liked it", "rating": 5.0, "interested": True},
    "watched_disliked": {"label": "Watched it, didn't like it", "rating": 2.0, "interested": False},
    "want_to_watch": {"label": "Not watched, want to watch", "rating": 4.0, "interested": True},
    "not_interested": {"label": "Not watched, not interested", "rating": 2.0, "interested": False},
}
ONBOARDING_SCORES = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class StudyConfig:
    """Study design. Changing these changes the experiment, so record them with the data."""

    list_length: int = 10
    exploration_slots: int = 4  # random positions in each list filled by exploration
    near_pool_size: int = 50  # the model's next-best films after the exploit slots
    near_probability: float = 0.5  # chance an exploration slot draws from the near pool
    rounds: int = 3
    onboarding_size: int = 40
    min_onboarding_ratings: int = 10
    min_item_ratings: int = 5  # only show films with some MovieLens history


def _known_items(dataset: Dataset, min_ratings: int) -> np.ndarray:
    counts = np.bincount(dataset.interactions["item"].to_numpy(), minlength=dataset.n_items)
    return counts >= min_ratings


def onboarding_items(dataset: Dataset, size: int, rng: np.random.Generator) -> list[int]:
    """Pick films to rate first: mostly well-known ones, so people have seen enough of them."""
    counts = np.bincount(dataset.interactions["item"].to_numpy(), minlength=dataset.n_items)
    order = np.argsort(-counts, kind="stable")
    popular, middle = order[:150], order[150:600]
    n_middle = min(len(middle), size - int(round(size * 0.6)))
    n_popular = min(len(popular), size - n_middle)
    chosen = np.concatenate(
        [
            rng.choice(popular, size=n_popular, replace=False),
            rng.choice(middle, size=n_middle, replace=False),
        ]
    )
    return [int(item) for item in rng.permutation(chosen)]


def build_list(
    scores: np.ndarray,
    eligible: np.ndarray,
    config: StudyConfig,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Return one logged recommendation list.

    `list_length - exploration_slots` positions hold the model's top films in rank order
    ("exploit"). The other positions, chosen uniformly at random, hold exploration films. Each
    exploration slot picks the near pool (the model's next `near_pool_size` films) with
    probability `near_probability`, otherwise the far pool (every other eligible film), then
    draws a film uniformly from what is left in that pool. The logged propensity is the
    probability of that exact draw, so the policy can be replayed or reweighted offline.
    """
    candidates = np.flatnonzero(eligible)
    ranked = candidates[np.argsort(-scores[candidates], kind="stable")]
    n_explore = min(config.exploration_slots, config.list_length)
    n_exploit = config.list_length - n_explore
    rank_of = {int(item): rank for rank, item in enumerate(ranked)}
    exploit = [int(item) for item in ranked[:n_exploit]]
    near = [int(item) for item in ranked[n_exploit : n_exploit + config.near_pool_size]]
    far = [int(item) for item in ranked[n_exploit + config.near_pool_size :]]
    explore_positions = set(rng.choice(config.list_length, size=n_explore, replace=False).tolist())

    slots: list[dict[str, Any]] = []
    exploit_iter = iter(exploit)
    for position in range(config.list_length):
        if position not in explore_positions:
            item = next(exploit_iter, None)
            if item is None:
                continue
            slots.append(
                {
                    "item": item,
                    "slot": "exploit",
                    "pool": "model",
                    "propensity": 1.0,
                    "model_rank": rank_of[item],
                    "model_score": float(scores[item]),
                    "position": position,
                }
            )
            continue
        wants_near = rng.random() < config.near_probability
        pool, name, p_pool = (
            (near, "near", config.near_probability)
            if wants_near
            else (far, "far", 1.0 - config.near_probability)
        )
        if not pool:  # fall back to the other pool if one is exhausted
            pool, name = (far, "far") if name == "near" else (near, "near")
            p_pool = 1.0
        if not pool:
            continue
        index = int(rng.integers(len(pool)))
        item = pool.pop(index)
        slots.append(
            {
                "item": item,
                "slot": "explore",
                "pool": name,
                "propensity": p_pool / (len(pool) + 1),
                "model_rank": rank_of[item],
                "model_score": float(scores[item]),
                "position": position,
            }
        )
    return slots


class StudySession:
    """One participant: onboarding ratings, then logged recommendation rounds with feedback."""

    def __init__(
        self,
        participant: str,
        dataset: Dataset,
        model_params: dict[str, Any],
        config: StudyConfig,
        seed: int,
        log: Callable[[str, dict[str, Any]], None],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.participant = participant
        self.dataset = dataset
        self.model_params = model_params
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.log = log
        self.clock = clock
        self.user = dataset.n_users  # a new user id after all MovieLens users
        self.known = _known_items(dataset, config.min_item_ratings)
        self.excluded: set[int] = set()
        self.model: CognitiveRecommender | None = None
        self.round = 0
        self.shown: dict[int, dict[str, Any]] = {}
        self.onboarding = onboarding_items(dataset, config.onboarding_size, self.rng)

    @property
    def finished(self) -> bool:
        return self.round >= self.config.rounds and not self.shown

    def describe(self, item: int) -> dict[str, Any]:
        genres = [
            name
            for name, flag in zip(
                self.dataset.genre_names, self.dataset.item_genres[item], strict=True
            )
            if flag and name != "unknown"
        ]
        return {"item": int(item), "title": self.dataset.item_titles[item], "genres": genres}

    def submit_onboarding(self, ratings: dict[int, int]) -> None:
        """Fit Model C on all MovieLens ratings plus this participant's own."""
        valid = {
            int(item): int(score)
            for item, score in ratings.items()
            if int(item) in self.onboarding and int(score) in ONBOARDING_SCORES
        }
        if len(valid) < self.config.min_onboarding_ratings:
            raise ValueError(
                f"Please rate at least {self.config.min_onboarding_ratings} films you have seen."
            )
        now = self.clock()
        rows = pd.DataFrame(
            {
                "user": self.user,
                "item": list(valid),
                "rating": [float(score) for score in valid.values()],
                "timestamp": now,
            }
        )
        history = pd.concat([self.dataset.interactions, rows], ignore_index=True)
        history = history.sort_values(["user", "timestamp"], kind="stable").reset_index(drop=True)
        self.model = CognitiveRecommender(**self.model_params).fit(
            history, self.dataset.n_users + 1, self.dataset.n_items
        )
        self.excluded.update(self.onboarding)
        self.log(
            "onboarding",
            {
                "participant": self.participant,
                "time": now,
                "n_rated": len(valid),
                "ratings": {str(item): score for item, score in valid.items()},
            },
        )

    def next_round(self) -> list[dict[str, Any]]:
        """Show the next logged list. Call `submit_feedback` before asking again."""
        if self.model is None:
            raise RuntimeError("Onboarding must come first.")
        if self.shown:
            raise RuntimeError("Feedback for the current list is still missing.")
        if self.round >= self.config.rounds:
            return []
        now = self.clock()
        self.model.set_request_time(self.user, now)
        eligible = self.known.copy()
        eligible[list(self.excluded)] = False
        slots = build_list(self.model.score(self.user), eligible, self.config, self.rng)
        self.round += 1
        cards = []
        for slot in slots:
            record = {"participant": self.participant, "round": self.round, "time": now, **slot}
            self.shown[slot["item"]] = record
            self.excluded.add(slot["item"])
            self.log("shown", record)
            cards.append({**self.describe(slot["item"]), "position": slot["position"]})
        return sorted(cards, key=lambda card: card["position"])

    def submit_feedback(self, responses: dict[int, str]) -> None:
        """Record a response for every shown film, then let the model learn from them."""
        missing = [item for item in self.shown if item not in responses]
        unknown = [r for r in responses.values() if r not in RESPONSES]
        if missing or unknown:
            raise ValueError("Please answer every film in the list.")
        now = self.clock()
        for item, record in self.shown.items():
            response = responses[item]
            meaning = RESPONSES[response]
            self.log(
                "response",
                {
                    "participant": self.participant,
                    "round": record["round"],
                    "item": item,
                    "response": response,
                    "interested": meaning["interested"],
                    "time": now,
                },
            )
            self.model.observe(self.user, item, meaning["rating"], now)
        self.shown = {}
