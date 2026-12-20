"""The one evaluation protocol every model goes through. Shared.

Candidate masking, top-k selection and user order happen only here, so all models are compared on
the same candidate items.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cognitiverec.data import Dataset, Split
from cognitiverec.evaluation.quality import popularity_weights, ranking_metrics, self_information
from cognitiverec.models.base import Recommender


class Phase:
    """What a model may learn from (`history`) and what it is being asked to predict (`targets`).

    Per-user lookups keep rows in time order. `positives` holds target items rated at or above
    `positive_threshold`, and `users` lists the users who have at least one.
    """

    def __init__(
        self,
        name: str,
        history: pd.DataFrame,
        targets: pd.DataFrame,
        dataset: Dataset,
        positive_threshold: float = 4.0,
        warm_only: bool = False,
        keep_cold_users: bool = False,
    ) -> None:
        self.name = name
        self.history = history
        self.warm_only = warm_only
        self._dataset = dataset
        self._raw_targets = targets
        self.n_users = dataset.n_users
        self.n_items = dataset.n_items
        self.item_genres = dataset.item_genres
        self.item_titles = dataset.item_titles
        self.genre_names = dataset.genre_names
        self.positive_threshold = positive_threshold
        self.popularity = np.bincount(history["item"].to_numpy(), minlength=dataset.n_items)
        self.catalogue = self.popularity > 0 if warm_only else np.ones(dataset.n_items, dtype=bool)
        self.unavailable = np.flatnonzero(~self.catalogue)
        self.self_information = self_information(self.popularity, dataset.n_users)
        self.debias_weights = popularity_weights(self.popularity)
        self.seen = {int(user): group["item"].to_numpy() for user, group in history.groupby("user")}
        known_user = targets["user"].isin(self.seen)
        known_item = self.catalogue[targets["item"].to_numpy()]
        if not warm_only:
            eligible = np.ones(len(targets), dtype=bool)
        elif keep_cold_users:
            eligible = known_item.copy()
        else:
            eligible = known_user & known_item
        self.targets = targets.loc[eligible].copy()
        self.streams = {int(user): group for user, group in self.targets.groupby("user")}
        positive = self.targets[self.targets["rating"] >= positive_threshold]
        self.positives = {
            int(user): set(group["item"].tolist()) for user, group in positive.groupby("user")
        }
        self.users = np.array(sorted(self.positives), dtype=np.int64)
        self.cohort = {
            "target_rows": len(targets),
            "target_users": targets["user"].nunique(),
            "cold_user_rows": int((~known_user).sum()),
            "unavailable_item_rows": int((~known_item).sum()),
            "eligible_rows": len(self.targets),
            "ranking_users": len(self.users),
            "positive_targets": sum(map(len, self.positives.values())),
            "eligible_catalogue_items": int(self.catalogue.sum()),
        }

    def seen_items(self, user: int) -> np.ndarray:
        return self.seen.get(user, np.empty(0, dtype=np.int64))

    def request_time(self, user: int) -> float:
        """Return when `user` is served: the time of their first target interaction.

        This is the clock time of the request, which a live system knows. It reveals nothing
        about which items the user goes on to rate.
        """
        return float(self.streams[user]["timestamp"].min())

    def excluded_items(self, user: int) -> np.ndarray:
        return np.concatenate([self.seen_items(user), self.unavailable])

    def fit(self, model: Recommender) -> Recommender:
        """Fit `model` on this phase's history."""
        return model.fit(self.history, self.n_users, self.n_items)

    def with_cold_users(self) -> Phase | None:
        """Return the same phase including users with no history, or None if none were dropped.

        A live service must answer every request. This phase keeps users who first appear in the
        target window, so a model can be scored over everyone it would have to serve.
        """
        if not self.warm_only or not self.cohort["cold_user_rows"]:
            return None
        return Phase(
            f"{self.name}-all-users",
            self.history,
            self._raw_targets,
            self._dataset,
            self.positive_threshold,
            warm_only=True,
            keep_cold_users=True,
        )


class ColdStartFallback(Recommender):
    """Serve users the model knows with the model, and everyone else with a fallback.

    Both models must already be fitted. Nothing is refitted, so the wrapped model is unchanged.
    """

    def __init__(self, model: Recommender, fallback: Recommender, known_users: set[int]) -> None:
        self.model = model
        self.fallback = fallback
        self.known_users = known_users

    def fit(self, history: pd.DataFrame, n_users: int, n_items: int) -> ColdStartFallback:
        raise TypeError("ColdStartFallback wraps fitted models and is never refitted.")

    def score(self, user: int) -> np.ndarray:
        chosen = self.model if user in self.known_users else self.fallback
        return chosen.score(user)

    def record_impression(self, items: np.ndarray) -> None:
        self.model.record_impression(items)

    def set_request_time(self, user: int, timestamp: float) -> None:
        self.model.set_request_time(user, timestamp)


def validation_phase(dataset: Dataset, split: Split, positive_threshold: float = 4.0) -> Phase:
    """For tuning: learn from train, predict validation."""
    return Phase(
        "val", split.train, split.val, dataset, positive_threshold, warm_only=split.mode == "global"
    )


def test_phase(dataset: Dataset, split: Split, positive_threshold: float = 4.0) -> Phase:
    """For final results: learn from train and validation, predict test."""
    history = pd.concat([split.train, split.val]).sort_values("user", kind="stable")
    return Phase(
        "test",
        history.reset_index(drop=True),
        split.test,
        dataset,
        positive_threshold,
        warm_only=split.mode == "global",
    )


test_phase.__test__ = False  # stop pytest collecting this function as a test


def rank_top_k(scores: np.ndarray, exclude: np.ndarray, k: int) -> np.ndarray:
    """Return the k best candidates, never including `exclude`. Ties go to the lower item id."""
    masked = np.array(scores, dtype=np.float64)
    masked[exclude] = -np.inf
    order = np.argsort(-masked, kind="stable")
    return order[np.isfinite(masked[order])][:k]


def user_order(users: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
    """Return the order users are served in. Shuffled when `rng` is given, otherwise as is.

    Order matters for models whose state depends on earlier recommendations (Model D's exposure
    counts), so it is seeded rather than always running from the lowest user id.
    """
    return users if rng is None else rng.permutation(users)


@dataclass
class RankingRun:
    """One recommendation list per user, and the per-user quality metrics for those lists."""

    per_user: pd.DataFrame
    recommendations: dict[int, np.ndarray]


def evaluate_ranking(
    model: Recommender, phase: Phase, k: int = 10, rng: np.random.Generator | None = None
) -> RankingRun:
    """Recommend once to each user and score against all of their positive targets.

    Works on a copy, so the caller's model is unchanged and every test starts from the same state.
    """
    model = copy.deepcopy(model)
    rows = []
    recommendations = {}
    for user in user_order(phase.users, rng):
        user = int(user)
        model.set_request_time(user, phase.request_time(user))
        items = rank_top_k(model.score(user), phase.excluded_items(user), k)
        model.record_impression(items)
        recommendations[user] = items
        metrics = ranking_metrics(
            items,
            phase.positives[user],
            k,
            phase.self_information,
            phase.item_genres,
            phase.debias_weights,
        )
        rows.append({"user": user, **metrics})
    columns = ["user", "precision", "recall", "ndcg", "ndcg_debiased", "novelty", "diversity"]
    per_user = pd.DataFrame(rows, columns=columns).sort_values("user").reset_index(drop=True)
    return RankingRun(per_user, recommendations)
