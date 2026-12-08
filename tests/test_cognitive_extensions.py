"""PureSVD vectors, popularity damping, time-gated memory and top-N exploration in Model C."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from cognitiverec.evaluation.protocol import evaluate_ranking
from cognitiverec.experiments import stage2_cognitive
from cognitiverec.models import CognitiveRecommender
from cognitiverec.models.exploration import ExposureTracker
from cognitiverec.models.svd import item_vectors
from test_cognitive import EMBEDDINGS, tiny_model


def test_pure_embedding_factorises_the_uncentred_rating_matrix(dataset, split):
    history = split.train
    pure = item_vectors(history, dataset.n_users, dataset.n_items, 4, "pure", seed=3)
    ratings = csr_matrix(
        (history["rating"].to_numpy(float), (history["user"], history["item"])),
        shape=(dataset.n_users, dataset.n_items),
    )
    start = np.random.default_rng(3).standard_normal(min(dataset.n_users, dataset.n_items))
    _, singular, _ = svds(ratings, k=4, v0=start)
    # Item vectors carry sqrt(singular value), so their Gram matrix has the singular values.
    np.testing.assert_allclose(
        np.sort(np.linalg.svd(pure, compute_uv=False) ** 2), np.sort(singular), rtol=1e-8
    )
    centred = item_vectors(history, dataset.n_users, dataset.n_items, 4, "centred", seed=3)
    assert not np.allclose(np.abs(pure), np.abs(centred))


def test_unknown_embedding_is_rejected():
    with pytest.raises(ValueError, match="embedding"):
        CognitiveRecommender(embedding="other")


@pytest.mark.parametrize(("damping", "power"), [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)])
def test_norm_damping_shrinks_vector_length_by_the_given_power(dataset, split, damping, power):
    params = dict(n_factors=4, normalize_embeddings=False, embedding="pure")
    model = CognitiveRecommender(norm_damping=damping, **params)
    model.fit(split.train, dataset.n_users, dataset.n_items)
    raw = item_vectors(split.train, dataset.n_users, dataset.n_items, 4, "pure", seed=42)
    lengths = np.linalg.norm(raw, axis=1)
    known = lengths > 1e-10
    np.testing.assert_allclose(
        np.linalg.norm(model._candidates, axis=1)[known], lengths[known] ** power
    )


def gated_model(**params) -> CognitiveRecommender:
    model = tiny_model(alpha_after_break=0.0, break_seconds=100.0, **params)
    model.last_time[0] = 1_000.0
    return model


def test_time_gate_switches_to_long_term_memory_after_a_break():
    model = gated_model()
    long_term = EMBEDDINGS @ model.u_lt[0]
    model.set_request_time(0, 1_050.0)  # within the break window: normal blend
    assert not np.allclose(model.score(0), long_term)
    np.testing.assert_allclose(model.score(0), tiny_model().score(0))
    model.set_request_time(0, 1_200.0)  # after a break: short-term weight drops to zero
    np.testing.assert_allclose(model.score(0), long_term)


def test_time_gate_is_off_without_a_request_time_or_setting():
    np.testing.assert_allclose(gated_model().score(0), tiny_model().score(0))
    ungated = tiny_model()
    ungated.last_time[0] = 1_000.0
    ungated.set_request_time(0, 10_000.0)
    np.testing.assert_allclose(ungated.score(0), tiny_model().score(0))


def test_new_feedback_resets_the_break():
    model = gated_model()
    model.set_request_time(0, 1_200.0)
    model.observe(0, 2, 5.0, 1_190.0)
    assert model.last_time[0] == 1_190.0
    assert model._effective_alpha(0) == pytest.approx(model.alpha[0])


def test_harness_passes_request_times_so_gating_reaches_the_ranking(val_phase):
    params = dict(n_factors=4, memory_size=4, base_alpha=0.9, normalize_embeddings=False)
    gated = val_phase.fit(CognitiveRecommender(alpha_after_break=0.0, break_seconds=-1, **params))
    long_term = val_phase.fit(CognitiveRecommender(use_short_term=False, **params))
    a = evaluate_ranking(gated, val_phase, 5).recommendations
    b = evaluate_ranking(long_term, val_phase, 5).recommendations
    assert all(np.array_equal(a[user], b[user]) for user in a)


def test_top_n_exploration_only_boosts_the_users_best_unseen_candidates():
    model = CognitiveRecommender(exploration_beta=0.5, exploration_top_n=2)
    model._unit = np.eye(5)
    model._set_embeddings(np.eye(5), n_users=1)
    model.u_lt[0] = unit = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    model.u_lt[0] = unit / np.linalg.norm(unit)
    model.use_short_term = False
    model.seen[0] = {0}
    model.exposure = ExposureTracker(np.zeros(5))
    model.exposure.total = 10.0
    reward = np.eye(5) @ model.u_lt[0]
    bonus = model.score(0) - reward
    assert np.flatnonzero(bonus > 0).tolist() == [1, 2]  # item 0 is seen, so 1 and 2 are top-2


def test_selection_pools_only_windows_that_end_before_main_validation(dataset):
    from cognitiverec.data import chronological_split
    from cognitiverec.evaluation.protocol import validation_phase

    split = chronological_split(dataset.interactions, 0.70, 0.15, mode="global")
    main = validation_phase(dataset, split)
    config = {
        "evaluation": {"positive_threshold": 4.0},
        "search": {"pool_windows": [{"train": 0.40, "val": 0.15}, {"train": 0.70, "val": 0.15}]},
    }
    phases = stage2_cognitive.selection_phases(config, dataset, split, main)
    start = split.val["timestamp"].min()
    assert phases[0] is main
    assert all(phase.targets["timestamp"].max() < start for phase in phases[1:])


def test_per_user_selection_pools_only_blocks_inside_training(dataset):
    from cognitiverec.data import chronological_split
    from cognitiverec.evaluation.protocol import validation_phase

    split = chronological_split(dataset.interactions, 0.70, 0.15, mode="per_user")
    main = validation_phase(dataset, split)
    config = {
        "evaluation": {"positive_threshold": 4.0},
        "split": {"train": 0.70},
        "search": {
            "pool_user_blocks": [{"start": 0.45, "end": 0.60}, {"start": 0.60, "end": 0.80}]
        },
    }
    phases = stage2_cognitive.selection_phases(config, dataset, split, main)
    assert len(phases) == 2  # the block reaching past training is skipped
    block = phases[1]
    later = split.val.merge(block.targets, on=["user", "item"])
    assert later.empty  # no validation ratings reach the pooled block


def test_search_rejects_attention_that_only_follows_recency(val_phase):
    config = {
        "seeds": [1],
        "evaluation": {"k": 5, "positive_threshold": 4.0},
        "search": {
            "seed": 0,
            "n_trials": 2,
            "objective": "ndcg",
            "max_newest_attention_pct": 50.0,
            "robustness_candidates": 3,
            "fixed": {"n_factors": 4, "memory_size": 4, "use_rpe": False},
            "grid": {"attention_temperature": [1.0, 100.0], "decay_lambda": [0.0, 5.0]},
        },
    }
    params, table = stage2_cognitive._search_model_c(config, val_phase)
    chosen = table[table["selected"]]
    assert len(chosen) == 1
    assert chosen["newest_attention_pct"].iloc[0] <= 50.0
