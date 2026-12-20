"""Surprise that fits together: the optional taste-change detector in Model C."""

import numpy as np
import pytest

from cognitiverec.evaluation.protocol import validation_phase
from cognitiverec.experiments.shift_study import AnySurprise, react
from cognitiverec.models import CognitiveRecommender

# Films 0-9 share one direction, 10-19 another, and 20-39 point in directions of their own.
VECTORS = np.zeros((40, 22))
VECTORS[:10, 0] = VECTORS[10:20, 1] = 1.0
VECTORS[np.arange(20, 40), np.arange(2, 22)] = 1.0
VECTORS[:, 0] += np.linspace(0.02, 0.01, 40)
VECTORS /= np.linalg.norm(VECTORS, axis=1, keepdims=True)
NEW_TASTE, NOISE = (10, 11, 12, 13), (20, 25, 30, 35)


def toy(cls=CognitiveRecommender, **extra):
    settings = dict(detect_shift=True, shift_expected=0.75, use_rpe=False, memory_size=8)
    model = cls(**{**settings, **extra})
    model._unit = VECTORS
    model._set_embeddings(VECTORS, n_users=1)
    model.u_lt[0] = VECTORS[0]
    model.memory[0], model.last_time[0] = [0, 1, 2], 0.0
    return model


def like(model, films, start=1.0):
    for step, film in enumerate(films):
        model.observe(0, film, 5.0, start + step)
    return model.shift_confidence(0, model.memory[0])[0]


def test_coherent_surprise_fires_and_random_surprise_does_not():
    assert like(toy(), NEW_TASTE) == 1.0
    assert like(toy(), NOISE) == 0.0
    # Without the coherence check the two cases look the same.
    assert like(toy(AnySurprise), NEW_TASTE) == like(toy(AnySurprise), NOISE) > 0.5


def test_expected_films_are_not_surprising():
    model = toy()
    assert like(model, (3, 4, 5, 6)) == 0.0
    assert model.surprising[0] == set()


def unseen_top(model, count):
    scores = model.score(0).copy()
    scores[list(model.seen[0])] = -np.inf
    return set(np.argsort(-scores)[:count].tolist())


def test_a_confirmed_change_shares_the_list():
    model = toy(shift_share=0.5)
    model.seen[0] = {0, 1, 2}
    old = unseen_top(model, 6)
    assert old <= set(range(3, 10))
    assert like(model, NEW_TASTE) == 1.0
    top = unseen_top(model, 10)
    assert len(top & set(range(14, 20))) == 5
    assert len(top & set(range(3, 10))) == 5


def test_unconfirmed_surprises_leave_the_old_taste_untouched():
    model = toy()
    before = model.score(0).copy()
    assert like(model, NOISE) == 0.0
    np.testing.assert_allclose(model.score(0), before)
    assert model.memory[0][-4:] == list(NOISE)  # remembered, but held back
    np.testing.assert_array_equal(model.attributions(0, 5)[3:], 0.0)


def test_a_break_ends_the_suspected_change():
    model = toy()
    like(model, NEW_TASTE)
    model.set_request_time(0, 1e6)
    assert model.shift_confidence(0, model.memory[0])[0] == 0.0
    model.observe(0, 14, 5.0, 1e6)
    assert model.surprising[0] == {14}


def test_off_by_default_and_unchanged_until_a_change(dataset, split):
    params = dict(n_factors=4, normalize_embeddings=False, embedding="pure", use_rpe=False)
    size = (split.train, dataset.n_users, dataset.n_items)
    plain = CognitiveRecommender(**params).fit(*size)
    detecting = CognitiveRecommender(**params, detect_shift=True).fit(*size)
    for user in range(dataset.n_users):
        np.testing.assert_array_equal(plain.score(user), detecting.score(user))
    plain.surprising[0] = set(plain.memory[0])
    assert plain.shift_confidence(0, plain.memory[0])[0] == 0.0


def test_explanations_stay_consistent_during_a_change():
    model = toy(base_alpha=0.4, shift_threshold=0.0, shift_ramp=6.0)
    confidence = like(model, NEW_TASTE)
    assert 0.0 < confidence < 1.0
    assert sum(model.score_components(0, 15).values()) == pytest.approx(model.score(0)[15])
    weights = model.attributions(0, 15)
    assert len(weights) == len(model.evidence_items(0))
    assert weights.sum() == pytest.approx(1.0)
    assert weights[3:].sum() == pytest.approx(confidence * model.shift_share)
    without = model.score_without(0, 3)
    del model.memory[0][3]
    np.testing.assert_allclose(without, model.score(0))


def test_invalid_settings_are_rejected():
    for bad in ({"shift_window": 1}, {"shift_share": 1.0}):
        with pytest.raises(ValueError, match="shift"):
            CognitiveRecommender(**bad)


def test_reaction_test_leaves_the_model_unchanged(dataset, split):
    phase = validation_phase(dataset, split)
    params = dict(n_factors=4, normalize_embeddings=False, embedding="pure", detect_shift=True)
    model = phase.fit(CognitiveRecommender(**params))
    before = [model.score(int(user)).copy() for user in phase.users]
    react(model, phase, (0,))
    for user, scores in zip(phase.users, before, strict=True):
        np.testing.assert_array_equal(model.score(int(user)), scores)
