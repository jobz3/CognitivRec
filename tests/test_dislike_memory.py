"""The optional dislike buffer in Model C, and the test that measures its effect."""

import numpy as np
import pytest

from cognitiverec.evaluation.protocol import validation_phase
from cognitiverec.experiments.dislike_study import SignedEASE, dislike_response
from cognitiverec.models import EASE, CognitiveRecommender

PARAMS = dict(n_factors=4, normalize_embeddings=False, embedding="pure", use_rpe=False)


def fitted(dataset, split, **extra):
    model = CognitiveRecommender(**PARAMS, **extra)
    return model.fit(split.train, dataset.n_users, dataset.n_items)


def test_off_by_default(dataset, split):
    plain, zero = fitted(dataset, split), fitted(dataset, split, dislike_weight=0.0)
    plain.dislikes[0] = [1, 2]
    np.testing.assert_array_equal(plain.score(0), zero.score(0))


def test_one_dislike_lowers_similar_films_most(dataset, split):
    model = fitted(dataset, split, dislike_weight=0.5, lt_rate=0.0)
    model.dislikes[0] = []
    before = model.score(0)
    model.observe(0, 3, 1.0, 1e12)
    drop = (before - model.score(0)) / np.maximum(np.linalg.norm(model._candidates, axis=1), 1e-12)
    cosine = model._unit @ model._unit[3]
    np.testing.assert_allclose(drop, 0.5 * np.maximum(cosine, 0.0), atol=1e-9)


def test_only_low_ratings_enter_and_the_oldest_leaves(dataset, split):
    model = fitted(dataset, split, dislike_weight=0.5, dislike_memory_size=2)
    for item, rating in ((1, 2.0), (2, 3.0), (3, 5.0), (4, 1.0), (5, 1.0)):
        model.observe(0, item, rating, 1e12)
    assert model.dislikes[0] == [4, 5]


def test_components_add_up_and_deletion_keeps_the_penalty(dataset, split):
    model = fitted(dataset, split, dislike_weight=0.5, exploration_beta=0.3, exploration_top_n=5)
    model.observe(0, 3, 1.0, 1e12)
    model.memory[0] = [1, 2, 4]
    parts = model.score_components(0, 6)
    assert parts["avoidance"] <= 0.0
    assert sum(parts.values()) == pytest.approx(model.score(0)[6])
    gap = model.score(0) - model.score_without(0, 1)
    model.dislike_weight = 0.0
    model.exploration_beta = 0.0
    np.testing.assert_allclose(gap, model.score(0) - model.score_without(0, 1), atol=1e-9)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="dislike"):
        CognitiveRecommender(dislike_weight=-1.0)


def test_ease_cannot_react_but_the_signed_control_can(dataset, split):
    phase = validation_phase(dataset, split)
    plain = dislike_response(phase.fit(EASE()), phase, min_popularity=1)
    assert (plain["ignored_1"].dropna() == plain["after_1"].dropna()).all()
    ease, signed = phase.fit(EASE()), phase.fit(SignedEASE(1.0))
    user = int(phase.users[0])
    before = ease.score(user), signed.score(user)
    unseen = int(np.setdiff1d(np.arange(dataset.n_items), phase.seen_items(user))[0])
    for model in (ease, signed):
        model.observe(user, unseen, 1.0, 1e12)
    np.testing.assert_array_equal(ease.score(user), before[0])
    assert not np.array_equal(signed.score(user), before[1])


def test_response_leaves_the_model_unchanged(dataset, split):
    phase = validation_phase(dataset, split)
    model = phase.fit(CognitiveRecommender(**PARAMS, dislike_weight=0.5))
    first = dislike_response(model, phase, min_popularity=1)
    again = dislike_response(model, phase, min_popularity=1)
    np.testing.assert_allclose(first.to_numpy(float), again.to_numpy(float))
