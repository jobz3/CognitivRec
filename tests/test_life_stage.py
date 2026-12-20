"""Age-based parts: the loader, the formative-years prior and similar-age lists."""

import numpy as np
import pandas as pd
import pytest

from cognitiverec.data.life_stage import age_at_release, load_ages, load_release_years
from cognitiverec.evaluation.protocol import validation_phase
from cognitiverec.experiments.life_stage_study import (
    C,
    _check,
    formative_effect,
    star_effect,
    switch_point,
)
from cognitiverec.models import ItemKNN, Popularity
from cognitiverec.models.life_stage import LifeStagePrior, SimilarAgePopularity, formative_years


def test_loader_reads_ages_and_prefers_the_title_year(tmp_path):
    folder = tmp_path / "ml-100k"
    folder.mkdir()
    (folder / "u.user").write_text("2|40|M|x|1\n1|20|F|y|2\n")
    (folder / "u.data").write_text("")
    (folder / "u.item").write_text(
        "1|Old Film (1950)|01-Jan-1996|\n2|No Year|05-Mar-1980|\n3|unknown||\n", "latin-1"
    )
    np.testing.assert_array_equal(load_ages(tmp_path), [20, 40])
    np.testing.assert_array_equal(load_release_years(tmp_path), [1950, 1980, np.nan])


def test_curve_peaks_at_the_formative_age_and_ignores_unknown_years():
    ages = age_at_release(np.array([40.0]), np.array([1978.0, 1998.0, 1950.0, np.nan]))
    np.testing.assert_array_equal(ages[0, :3], [20, 40, -8])
    curve = formative_years(ages, peak=20, width=6)[0]
    assert curve[0] == 1.0
    assert curve[1] < 0.01 and curve[2] < 0.01
    assert curve[3] == 0.0


def test_prior_adds_the_curve_in_units_of_the_models_own_spread(dataset, split):
    phase = validation_phase(dataset, split)
    curve = np.random.default_rng(0).random((dataset.n_users, dataset.n_items))
    model = phase.fit(ItemKNN(top_k=10))
    plain = model.score(3)
    np.testing.assert_allclose(
        LifeStagePrior(model, curve, 0.5).score(3), plain + 0.5 * plain.std() * curve[3]
    )
    np.testing.assert_array_equal(LifeStagePrior(model, curve, 0.0).score(3), plain)


def test_similar_age_lists_follow_age_and_approach_popularity_when_wide():
    history = pd.DataFrame({"user": [0, 1, 2, 2], "item": [0, 0, 1, 2], "rating": 5.0})
    ages = np.array([20.0, 22.0, 60.0, 21.0, 61.0])
    model = SimilarAgePopularity(ages, width=3).fit(history, 5, 3)
    assert model.score(3).argmax() == 0
    assert model.score(4).argmax() in (1, 2)
    wide = SimilarAgePopularity(ages, width=1e6).fit(history, 5, 3).score(3)
    np.testing.assert_allclose(wide, Popularity().fit(history, 5, 3).score(3))
    with pytest.raises(ValueError, match="width"):
        SimilarAgePopularity(ages, width=0)


def simulated_likes(true_effect):
    """Likes that depend on popularity, activity, older users liking older films, and a bump."""
    rng = np.random.default_rng(1)
    ages, years = rng.uniform(18, 65, 500), rng.uniform(1940, 1998, 400)
    age_by_year = -0.9 * (ages[:, None] - 40) * (years[None, :] - 1970) / 1000
    curve = formative_years(age_at_release(ages, years), 20, 6)
    log_rate = age_by_year + np.log(true_effect) * curve
    log_rate = log_rate + rng.normal(0, 0.5, (500, 1)) + rng.normal(-3, 0.7, (1, 400))
    return rng.random((500, 400)) < np.exp(log_rate), ages, years


@pytest.mark.parametrize("flexible", [False, True])
@pytest.mark.parametrize("true_effect", [1.0, 1.8])
def test_effect_is_recovered_from_simulated_likes(true_effect, flexible):
    """Popularity, activity and a taste of older users for older films must not be mistaken."""
    likes, ages, years = simulated_likes(true_effect)
    found = formative_effect(likes, ages, years, 20, 6, flexible=flexible)
    assert found == pytest.approx(true_effect, rel=0.15)


def test_star_effect_is_recovered_next_to_user_film_and_age_by_year_effects():
    rng = np.random.default_rng(2)
    ages, years = rng.uniform(18, 65, 200), rng.uniform(1940, 1998, 150)
    users, films = np.divmod(rng.choice(200 * 150, 9000, replace=False), 150)
    at_release = ages[users] - (1998 - years[films])
    stars = 3 + rng.normal(0, 0.5, 200)[users] + rng.normal(0, 0.5, 150)[films]
    stars += 0.4 * formative_years(at_release, 20, 6)
    stars -= 0.05 * (ages[users] - 40) * (years[films] - 1970) / 100
    ratings = pd.DataFrame({"user": users, "item": films, "rating": stars})
    assert star_effect(ratings, ages, years, np.ones(200)) == pytest.approx(0.4, abs=0.02)


def test_checks_report_an_interval_or_a_shuffle_p_value(dataset):
    rng = np.random.default_rng(3)
    ages, years = rng.uniform(18, 65, dataset.n_users), rng.uniform(1940, 1998, dataset.n_items)
    picked = _check(dataset, ages, years, "picked", "all", 5)
    assert picked["low"] <= picked["high"] and np.isnan(picked["p_value"])
    shuffled = _check(dataset, ages, years, "ages shuffled", "35 and over", 5)
    assert 1 / 6 <= shuffled["p_value"] <= 1
    assert shuffled["users"] == (ages >= 35).sum()


def test_switch_point_stops_at_the_first_count_where_the_model_wins():
    curve = pd.DataFrame(
        {"ratings": [0, 1, 2, 3, 5, 10, 20], "Similar age": 0.2, C: [0.1, 0.1, 0.2, 0.3, 0.1, 1, 1]}
    )
    assert switch_point(curve) == 2
