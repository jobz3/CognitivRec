"""Popularity-debiased NDCG and the all-users view with a cold-start fallback."""

import numpy as np
import pandas as pd
import pytest

from cognitiverec.data import chronological_split
from cognitiverec.evaluation.protocol import ColdStartFallback, evaluate_ranking, test_phase
from cognitiverec.evaluation.quality import debiased_ndcg_at_k, ndcg_at_k, popularity_weights
from cognitiverec.experiments.common import all_users_summary
from cognitiverec.models import ItemKNN, Popularity


def test_debiased_ndcg_equals_ndcg_with_equal_weights():
    items = np.array([3, 1, 4, 0])
    positives = {1, 0, 7}
    weights = np.ones(8)
    assert debiased_ndcg_at_k(items, positives, 4, weights) == pytest.approx(
        ndcg_at_k(items, positives, 4)
    )


def test_debiased_ndcg_rewards_the_rarer_hit_more():
    popularity = np.array([100, 1, 0, 0])
    weights = popularity_weights(popularity, gamma=0.5)
    positives = {0, 1}
    popular_first = debiased_ndcg_at_k(np.array([0, 2]), positives, 2, weights)
    rare_first = debiased_ndcg_at_k(np.array([1, 2]), positives, 2, weights)
    assert rare_first > popular_first
    perfect = debiased_ndcg_at_k(np.array([1, 0]), positives, 2, weights)
    assert perfect == pytest.approx(1.0)


def test_popularity_weights_shrink_with_popularity():
    weights = popularity_weights(np.array([0, 3, 99]), gamma=0.5)
    np.testing.assert_allclose(weights, [1.0, 0.5, 0.1])


@pytest.fixture
def global_phase(dataset):
    # Give a few users ratings only after the cut-off, so they are cold at test time.
    frame = dataset.interactions.copy()
    late = frame["user"].isin([0, 1, 2])
    frame.loc[late, "timestamp"] = frame.loc[late, "timestamp"] + 10_000
    shifted = dataset.__class__(**{**dataset.__dict__, "interactions": frame})
    split = chronological_split(frame, 0.70, 0.15, mode="global")
    return shifted, test_phase(shifted, split)


def test_all_users_phase_keeps_cold_users(global_phase):
    _, phase = global_phase
    everyone = phase.with_cold_users()
    assert everyone is not None
    cold = set(everyone.users) - set(phase.seen)
    assert cold  # some ranked users have no history
    assert set(phase.users) <= set(everyone.users)


def test_fallback_serves_cold_users_and_leaves_known_users_to_the_model(global_phase):
    _, phase = global_phase
    model = phase.fit(ItemKNN(top_k=10, shrinkage=1.0))
    fallback = Popularity().fit(phase.history, phase.n_users, phase.n_items)
    served = ColdStartFallback(model, fallback, set(phase.seen))
    known = next(iter(phase.seen))
    np.testing.assert_array_equal(served.score(known), model.score(known))
    cold = next(u for u in range(phase.n_users) if u not in phase.seen)
    np.testing.assert_array_equal(served.score(cold), fallback.score(cold))
    with pytest.raises(TypeError):
        served.fit(pd.DataFrame(), 1, 1)


def test_all_users_summary_reports_everyone(global_phase):
    _, phase = global_phase
    model = phase.fit(ItemKNN(top_k=10, shrinkage=1.0))
    summary = all_users_summary(model, phase, 5, seed=1)
    everyone = phase.with_cold_users()
    assert summary["all_users"] == len(everyone.users)
    assert summary["cold_users"] == len(set(everyone.users) - set(phase.seen))
    warm = evaluate_ranking(model, phase, 5).per_user["ndcg"].mean()
    assert 0.0 <= summary["all_users_ndcg"] <= 1.0
    assert summary["all_users_ndcg"] != pytest.approx(warm) or summary["cold_users"] == 0


def test_per_user_split_has_no_cold_users(dataset, final_phase):
    assert final_phase.with_cold_users() is None
    assert all_users_summary(Popularity(), final_phase, 5, seed=1) == {}
