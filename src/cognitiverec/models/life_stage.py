"""Two uses of a user's age: a formative-years prior, and a starting list for new users.

People remember their late teens and early twenties unusually well (the reminiscence bump).
`LifeStagePrior` adds a small bonus to films that came out when the user was about that age. It
wraps any recommender, so the same prior can be tested on Model C and on a baseline.

`SimilarAgePopularity` ranks films by how often people of a similar age rated them. It needs no
ratings from the user, so it can replace Popularity as the list for new users.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cognitiverec.models.base import Recommender


def formative_years(age_at_release: np.ndarray, peak: float, width: float) -> np.ndarray:
    """Return a bell curve over age at release, 1 at the peak. Unknown years give 0."""
    return np.nan_to_num(np.exp(-((age_at_release - peak) ** 2) / (2.0 * width**2)))


class LifeStagePrior(Recommender):
    """Add `weight` times the model's own score spread times the formative-years curve."""

    def __init__(self, model: Recommender, curve: np.ndarray, weight: float) -> None:
        self.model = model
        self.curve = curve
        self.weight = weight

    def fit(self, history: pd.DataFrame, n_users: int, n_items: int) -> LifeStagePrior:
        self.model.fit(history, n_users, n_items)
        return self

    def score(self, user: int) -> np.ndarray:
        scores = self.model.score(user)
        return scores + self.weight * scores.std() * self.curve[user]

    def observe(self, user: int, item: int, rating: float, timestamp: float) -> None:
        self.model.observe(user, item, rating, timestamp)

    def record_impression(self, items: np.ndarray) -> None:
        self.model.record_impression(items)

    def set_request_time(self, user: int, timestamp: float) -> None:
        self.model.set_request_time(user, timestamp)


class SimilarAgePopularity(Recommender):
    """Count ratings per film, weighting each rater by how close their age is to the user's."""

    def __init__(self, ages: np.ndarray, width: float) -> None:
        if width <= 0:
            raise ValueError("width must be positive.")
        self.ages = ages
        self.width = width

    def fit(self, history: pd.DataFrame, n_users: int, n_items: int) -> SimilarAgePopularity:
        self.rater_ages = self.ages[history["user"].to_numpy()]
        self.items = history["item"].to_numpy()
        self.n_items = n_items
        return self

    def score(self, user: int) -> np.ndarray:
        closeness = np.exp(-((self.rater_ages - self.ages[user]) ** 2) / (2.0 * self.width**2))
        return np.bincount(self.items, closeness, minlength=self.n_items)
