"""The share of next films that were already in the top 10."""

import numpy as np

from cognitiverec.experiments.next_film_study import next_film_hits
from cognitiverec.models.base import Recommender


class Oracle(Recommender):
    """Knows every user's future, and fails if a list is asked for after its rating."""

    def __init__(self, streams, n_items):
        self.future = {user: frame["item"].tolist() for user, frame in streams.items()}
        self.n_items = n_items

    def fit(self, history, n_users, n_items):
        return self

    def score(self, user):
        scores = np.zeros(self.n_items)
        scores[self.future[user][0]] = 1.0
        return scores

    def observe(self, user, item, rating, timestamp):
        assert self.future[user].pop(0) == item


def test_an_oracle_hits_every_next_film_and_ratings_arrive_in_order(val_phase):
    hits = next_film_hits(Oracle(val_phase.streams, val_phase.n_items), val_phase, k=1)
    assert (hits["listed"] == hits["ratings"]).all()
    assert hits["ratings"].sum() == sum(len(frame) for frame in val_phase.streams.values())
    good = [(frame["rating"] >= 4).sum() for frame in val_phase.streams.values()]
    assert hits["listed_and_liked"].tolist() == good


def test_films_already_rated_are_never_listed(val_phase):
    class Stubborn(Recommender):
        """Always wants the same films, so the harness has to hide the ones already rated."""

        def fit(self, history, n_users, n_items):
            return self

        def score(self, user):
            return -np.arange(val_phase.n_items, dtype=float)

    hits = next_film_hits(Stubborn(), val_phase, k=val_phase.n_items)
    assert (hits["listed"] == hits["ratings"]).all()
