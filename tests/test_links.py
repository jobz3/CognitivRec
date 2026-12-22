"""Film-to-film links and exact reasons in Model C, and the study that tunes them."""

import numpy as np
import pytest

from cognitiverec.evaluation.protocol import rank_top_k
from cognitiverec.experiments.links_study import AVERAGE, GRIDS, MIXED, build, trials
from cognitiverec.models import EASE, CognitiveRecommender

PARAMS = dict(n_factors=4, memory_size=4, normalize_embeddings=False, use_rpe=False)


def fitted(model, split, dataset):
    return model.fit(split.train, dataset.n_users, dataset.n_items)


def learn(model, user, ratings):
    for item, rating in ratings:
        model.observe(user, item, rating, 1e9)


def test_links_alone_rank_exactly_like_ease(dataset, split):
    linked = CognitiveRecommender(
        **PARAMS, link_share=1.0, link_regularization=50.0, use_short_term=False
    )
    ease = EASE(50.0)
    for model in (linked, ease):
        fitted(model, split, dataset)
    for user in range(10):
        unseen = [item for item in range(dataset.n_items) if item not in linked.seen[user]]
        for later in ([], [(unseen[0], 5.0), (unseen[1], 1.0), (unseen[2], 4.0)]):
            learn(linked, user, later)
            learn(ease, user, later)
            np.testing.assert_array_equal(
                rank_top_k(linked.score(user), np.empty(0, dtype=int), 10),
                rank_top_k(ease.score(user), np.empty(0, dtype=int), 10),
            )


@pytest.mark.parametrize("share", [0.0, 0.4, 1.0])
def test_reasons_add_up_to_the_score(dataset, split, share):
    """With likes only in the history, the liked films explain the whole score."""
    likes_only = split.train[split.train["rating"] >= 4.0]
    model = CognitiveRecommender(**PARAMS, link_share=share, exact_reasons=True)
    model.fit(likes_only, dataset.n_users, dataset.n_items)
    learn(model, 0, [(1, 5.0), (2, 4.0)])
    for user in (0, 1, 2):
        np.testing.assert_allclose(model.contributions(user).sum(axis=0), model.score(user))
        np.testing.assert_allclose(model.attributions(user, 7), model.contributions(user)[:, 7])
        assert len(model.evidence_items(user)) == len(model.attributions(user, 7))


def test_exact_reasons_never_change_a_score(dataset, split):
    plain, exact = (
        fitted(CognitiveRecommender(**PARAMS, link_share=0.4, exact_reasons=on), split, dataset)
        for on in (False, True)
    )
    np.testing.assert_array_equal(plain.score(0), exact.score(0))


def test_forgetting_a_film_matches_never_having_liked_it(dataset, split):
    """Dropping a like leaves what the same likes without it would give, and changes no state."""
    likes_only = split.train[(split.train["rating"] >= 4.0) & (split.train["user"] == 0)]
    model = fitted(
        CognitiveRecommender(**PARAMS, link_share=0.4, exact_reasons=True), split, dataset
    )
    items = likes_only["item"].tolist()
    reward = (likes_only["rating"].to_numpy() - 2.5) / 2.5

    def remember(films, rewards):
        profile = (rewards[:, None] * model._unit[films]).sum(axis=0)
        length = np.linalg.norm(profile)
        model.u_lt[0], model.trace[0] = profile / length, rewards / length
        model.likes[0], model.memory[0] = list(films), list(films[-3:])

    remember(items, reward)
    before, state = model.score(0), (list(model.likes[0]), model.u_lt[0].copy())
    without_first = model.score_without(0, 0)
    np.testing.assert_array_equal(model.score(0), before)
    assert model.likes[0] == state[0]
    np.testing.assert_array_equal(model.u_lt[0], state[1])
    remember(items[1:], reward[1:])
    np.testing.assert_allclose(without_first, model.score(0))


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="link_share"):
        CognitiveRecommender(link_share=1.5)
    with pytest.raises(ValueError, match="exact_reasons"):
        CognitiveRecommender(exact_reasons=True, detect_shift=True)


def test_the_1m_study_searches_the_same_models_over_wider_grids():
    small, large = trials(5, seed=0), trials(5, seed=0, data="1m")
    assert [name for name, _ in small] == [name for name, _ in large]
    assert {params["embedding"] for name, params in large if name == MIXED} == {"pure", "centred"}
    assert "embedding" not in GRIDS[MIXED]


def test_every_model_gets_the_same_number_of_trials(dataset, split):
    jobs = trials(5, seed=0)
    assert {name: sum(job[0] == name for job in jobs) for name in GRIDS} == dict.fromkeys(GRIDS, 5)
    params = next(params for name, params in jobs if name == AVERAGE)
    average = fitted(build(AVERAGE, {**params, "n_factors": 4}), split, dataset)
    assert np.isfinite(average.score(0)).all()
