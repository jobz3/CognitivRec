"""Do people favour films from their formative years, and does age help the recommender?

Three questions, each with its own control:

1. The effect. Among liked films, are those released when the user was about 20 over-represented?
   A Poisson model accounts for how many films each user liked, how popular each film is, and the
   general tendency of older users to like older films. The peak and width were fixed on one group
   of users and are checked here on the users who were not in that group.
2. Known users. Does a formative-years prior improve Model C? EASE gets the same prior.
3. New users. Does a list based on people of a similar age beat plain Popularity, and how many
   ratings does a user need before Model C is the better choice?

Weights and widths are chosen on validation, then used once on test. Run
`uv run python -m cognitiverec.experiments.life_stage_study`.

With `--checks`, only the descriptive checks of the first question run, on all users together, and
no recommender is fitted or tuned: a flexible control with a free level for every age band in every
film period, ages shuffled between users, and whether people also give these films more stars.
"""

from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from cognitiverec.config import load_config, resolve_path
from cognitiverec.data import Dataset, chronological_split
from cognitiverec.data.life_stage import (
    COLLECTED,
    age_at_release,
    load_ages,
    load_release_years,
)
from cognitiverec.evaluation.fairness import fairness_report
from cognitiverec.evaluation.protocol import (
    ColdStartFallback,
    Phase,
    evaluate_ranking,
    test_phase,
    validation_phase,
)
from cognitiverec.evaluation.stats import bootstrap_ci
from cognitiverec.experiments.common import (
    ModelSpec,
    load_context,
    record_cohorts,
    record_models,
    standard_models,
    start_run,
)
from cognitiverec.models import Popularity, Recommender
from cognitiverec.models.life_stage import LifeStagePrior, SimilarAgePopularity, formative_years

PEAK, WIDTH = 20.0, 6.0  # fixed on the discovery users before the confirmation users were examined
PRIOR_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)
AGE_WIDTHS = (2.0, 3.0, 5.0, 7.0, 10.0, 15.0)
COLD_WINDOWS = ((0.40, 0.15), (0.55, 0.15), (0.70, 0.15))
FIRST_RATINGS = (0, 1, 2, 3, 5, 10, 20)
AGE_BANDS = ((0, 25), (25, 35), (35, 50), (50, 100))
AGE_EDGES, YEAR_EDGES = (20, 30, 40, 50), (1960, 1970, 1980, 1990, 1995)  # flexible control
C, EASE = "C: Cognitive", "B3: EASE"


def taste_controls(ages: np.ndarray, years: np.ndarray, flexible: bool) -> list[np.ndarray]:
    """Return the terms that stand for "older people like older films" in the effect model.

    The default is one age times year term. The flexible version gives every age band its own level
    in every film period, so a wrong functional form cannot pass for a formative-years bump.
    """
    if not flexible:
        return [(ages[:, None] - ages.mean()) * (years[None, :] - years.mean()) / 1000.0]
    age_band = np.digitize(ages, AGE_EDGES)[:, None]
    period = np.digitize(years, YEAR_EDGES)[None, :]
    # The first age band and the last period are the reference levels.
    pairs = itertools.product(range(1, len(AGE_EDGES) + 1), range(len(YEAR_EDGES)))
    cells = [((age_band == a) & (period == p)).astype(float) for a, p in pairs]
    return [cell for cell in cells if cell.any()]


def formative_effect(
    likes: np.ndarray,
    ages: np.ndarray,
    years: np.ndarray,
    peak: float,
    width: float,
    flexible: bool = False,
) -> float:
    """Return how many times more often films from the peak age are liked than expected.

    Fits log(rate) = user + film + controls + b * curve by alternating margin scaling with Newton
    steps for the coefficients, and returns exp(b). `likes` has one row per user in `ages`, and
    every user needs at least one like.
    """
    known = (likes.sum(axis=0) > 0) & ~np.isnan(years)
    observed, years = likes[:, known].astype(float), years[known]
    per_user, per_film = observed.sum(axis=1, keepdims=True), observed.sum(axis=0, keepdims=True)
    curve = formative_years(age_at_release(ages, years), peak, width)
    terms = np.stack([*taste_controls(ages, years, flexible), curve])
    coefficients = np.zeros(len(terms))
    for _ in range(30):
        rate = np.exp(np.tensordot(coefficients, terms, axes=1)) * per_user * per_film
        for _ in range(8):
            rate *= per_user / rate.sum(axis=1, keepdims=True)
            rate *= per_film / rate.sum(axis=0, keepdims=True)
        # Centre each term within user and film, so the steps allow for the margins moving too.
        centred = terms.copy()
        for _ in range(8):
            centred -= (centred * rate).sum(axis=2, keepdims=True) / per_user
            centred -= (centred * rate).sum(axis=1, keepdims=True) / per_film
        flat = centred.reshape(len(terms), -1)
        gradient = flat @ (observed - rate).ravel()
        curvature = (flat * rate.ravel()) @ flat.T
        # Least squares, because a resampled group can leave an age band empty.
        step = np.linalg.lstsq(curvature, gradient, rcond=1e-9)[0]
        coefficients += np.clip(step, -1.0, 1.0)
        if np.abs(step).max() < 1e-4:
            break
    return float(np.exp(coefficients[-1]))


def effect_table(
    dataset: Dataset, ages: np.ndarray, years: np.ndarray, discovery: np.ndarray, n_boot: int
) -> pd.DataFrame:
    """Measure the effect for discovery and confirmation users, resampling whole users."""
    liked = dataset.interactions[dataset.interactions["rating"] >= 4.0]
    likes = np.zeros((dataset.n_users, dataset.n_items), dtype=bool)
    likes[liked["user"], liked["item"]] = True
    rng = np.random.default_rng(0)
    rows = []
    for group, member in (("discovery", discovery), ("confirmation", ~discovery)):
        for band, old in (("all", ages > 0), ("35 and over", ages >= 35), ("under 35", ages < 35)):
            users = np.flatnonzero(member & old & likes.any(axis=1))
            draws = [rng.choice(users, len(users)) for _ in range(n_boot)]
            samples = [formative_effect(likes[d], ages[d], years, PEAK, WIDTH) for d in draws]
            low, high = np.percentile(samples, [2.5, 97.5])
            effect = formative_effect(likes[users], ages[users], years, PEAK, WIDTH)
            rows.append((group, band, len(users), effect, low, high))
    return pd.DataFrame(rows, columns=["group", "ages", "users", "times_as_often", "low", "high"])


def star_effect(
    ratings: pd.DataFrame, ages: np.ndarray, years: np.ndarray, weights: np.ndarray
) -> float:
    """Return how many more stars films from the peak age get, among the films people rated.

    Least squares with a level per user and per film and the age times year control. `weights`
    counts how often each user is included, so whole users can be resampled.
    """
    users, films = ratings["user"].to_numpy(), ratings["item"].to_numpy()
    keep = (weights[users] > 0) & ~np.isnan(years[films])
    users, films, weight = users[keep], films[keep], weights[users[keep]]
    at_release = ages[users] - (COLLECTED - years[films])
    columns = [
        ratings["rating"].to_numpy(dtype=float)[keep],
        formative_years(at_release, PEAK, WIDTH),
        (ages[users] - ages.mean()) * (years[films] - 1985.0) / 100.0,
    ]
    for _ in range(20):
        for index in (users, films):
            total = np.maximum(np.bincount(index, weight), 1e-9)
            columns = [c - (np.bincount(index, weight * c) / total)[index] for c in columns]
    root = np.sqrt(weight)
    predictors = np.stack(columns[1:], axis=1) * root[:, None]
    return float(np.linalg.lstsq(predictors, columns[0] * root, rcond=None)[0][0])


def _check(
    dataset: Dataset, ages: np.ndarray, years: np.ndarray, check: str, band: str, draws: int
) -> dict:
    """Run one robustness check for one age band, on every user with at least one like."""
    ratings = dataset.interactions
    picked = np.zeros((dataset.n_users, dataset.n_items), dtype=bool)
    picked[ratings["user"], ratings["item"]] = True
    liked = np.zeros_like(picked)
    good = ratings[ratings["rating"] >= 4.0]
    liked[good["user"], good["item"]] = True
    old = {"all": ages > 0, "35 and over": ages >= 35, "under 35": ages < 35}[band]
    users = np.flatnonzero(old & liked.any(axis=1))
    rng = np.random.default_rng(0)
    row = {"check": check, "ages": band, "users": len(users)}

    if check == "ages shuffled":
        real = formative_effect(liked[users], ages[users], years, PEAK, WIDTH)
        null = [
            formative_effect(liked[users], rng.permutation(ages[users]), years, PEAK, WIDTH)
            for _ in range(draws)
        ]
        low, high = np.percentile(null, [2.5, 97.5])
        # The add-one rule: a finite number of shuffles cannot support a p value of zero.
        p_value = (1 + sum(value >= real for value in null)) / (1 + draws)
        return {**row, "effect": np.mean(null), "low": low, "high": high, "p_value": p_value}

    if check == "stars given":

        def effect(chosen: np.ndarray) -> float:
            weights = np.bincount(chosen, minlength=dataset.n_users).astype(float)
            return star_effect(ratings, ages, years, weights)

    else:
        outcome = picked if check == "picked" else liked

        def effect(chosen: np.ndarray) -> float:
            flexible = check == "liked, flexible control"
            return formative_effect(
                outcome[chosen], ages[chosen], years, PEAK, WIDTH, flexible=flexible
            )

    samples = [effect(rng.choice(users, len(users))) for _ in range(draws)]
    low, high = np.percentile(samples, [2.5, 97.5])
    return {**row, "effect": effect(users), "low": low, "high": high, "p_value": np.nan}


CHECKS = {  # number of bootstrap draws or shuffles
    "liked": 300,
    "liked, flexible control": 100,
    "ages shuffled": 300,
    "picked": 300,
    "stars given": 300,
}


def run_checks() -> None:
    """Descriptive checks only. Effects are ratios, except for stars, which are differences."""
    config = load_config()
    context = load_context(config)
    ages = load_ages(resolve_path(config, "data"))
    years = load_release_years(resolve_path(config, "data"))
    run_dir = start_run(config, "life_stage_checks")
    bands = ("all", "35 and over", "under 35")
    jobs = [(check, band, draws) for check, draws in CHECKS.items() for band in bands]
    with ProcessPoolExecutor(max_workers=4) as pool:  # each flexible fit needs about 1 GB
        futures = [pool.submit(_check, context.dataset, ages, years, *job) for job in jobs]
        table = pd.DataFrame([future.result() for future in futures])
    table.to_csv(run_dir / "checks.csv", index=False)
    print(table.to_string(index=False, float_format="%.3f"))
    print(f"\nResults saved to {run_dir}")


def discovery_users(dataset: Dataset) -> np.ndarray:
    """Users with ratings in the training part of both splits, which the peak was chosen on."""
    frames = [
        chronological_split(dataset.interactions, 0.70, 0.15, mode).train[["user", "item"]]
        for mode in ("global", "per_user")
    ]
    found = np.zeros(dataset.n_users, dtype=bool)
    found[frames[0].merge(frames[1])["user"].unique()] = True
    return found


def per_user_ndcg(model: Recommender, phase: Phase) -> pd.Series:
    return evaluate_ranking(model, phase).per_user.set_index("user")["ndcg"]


def new_users_of(phase: Phase) -> np.ndarray:
    return np.array([user for user in phase.users if int(user) not in phase.seen], dtype=np.int64)


def select_prior_weight(spec: ModelSpec, phase: Phase, curve: np.ndarray) -> tuple[float, dict]:
    """Pick the validation NDCG@10 winner. Zero is in the grid, so the prior can be rejected."""
    model = phase.fit(spec.build())
    scores = {
        weight: float(per_user_ndcg(LifeStagePrior(model, curve, weight), phase).mean())
        for weight in PRIOR_WEIGHTS
    }
    return max(scores, key=scores.get), scores


def select_age_width(dataset: Dataset, ages: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Pick the age width on users with no earlier ratings, pooled over validation windows."""
    rows = []
    for train, val in COLD_WINDOWS:
        end = round(min(1.0, train + val + 0.15), 2)
        split = chronological_split(dataset.interactions, train, val, "global", test_end=end)
        phase = validation_phase(dataset, split).with_cold_users()
        users = new_users_of(phase)
        models = {"Popularity": Popularity()}
        models.update({width: SimilarAgePopularity(ages, width) for width in AGE_WIDTHS})
        for name, model in models.items():
            for user, ndcg in per_user_ndcg(phase.fit(model), phase).loc[users].items():
                rows.append({"window": train, "user": user, "model": name, "ndcg": ndcg})
    table = pd.DataFrame(rows).groupby("model")["ndcg"].agg(["mean", "size"])
    return float(table.loc[list(AGE_WIDTHS), "mean"].astype(float).idxmax()), table


def first_ratings_curve(
    specs: dict[str, ModelSpec], phase: Phase, ages: np.ndarray, width: float
) -> pd.DataFrame:
    """Score every user with only their first n ratings known, in five folds of users.

    Items a user already rated stay hidden in every list, so all columns rank the same films.
    With no ratings, C and EASE have nothing to work with and are served by Popularity.
    """
    fold = pd.Series(np.random.default_rng(0).permutation(len(phase.users)) % 5, index=phase.users)
    size = (phase.n_users, phase.n_items)
    rows = []
    for n, part in itertools.product(FIRST_RATINGS, range(5)):
        users = fold.index[fold == part]
        cut = phase.history["user"].isin(users)
        first = phase.history[cut].groupby("user", sort=False).head(n)
        history = pd.concat([phase.history[~cut], first]).sort_values("user", kind="stable")
        popular = Popularity().fit(history, *size)
        models = {"Popularity": popular}
        models["Similar age"] = SimilarAgePopularity(ages, width).fit(history, *size)
        for name, spec in specs.items():
            models[name] = spec.build().fit(history, *size) if n else popular
        scores = {name: per_user_ndcg(model, phase).loc[users] for name, model in models.items()}
        rows.append(pd.DataFrame(scores).assign(ratings=n))
    return pd.concat(rows).rename_axis("user").reset_index()


def switch_point(curve: pd.DataFrame) -> int:
    """Return the largest n up to which similar-age lists are at least as good as Model C."""
    means = curve.groupby("ratings")[["Similar age", C]].mean()
    behind = means.index[means["Similar age"] < means[C]]
    return int(max(n for n in FIRST_RATINGS if not len(behind) or n < behind.min()))


def compare(new: pd.Series, old: pd.Series) -> dict[str, float]:
    mean, low, high = bootstrap_ci((new - old).to_numpy(), np.random.default_rng(0))
    return {"new": new.mean(), "old": old.mean(), "diff": mean, "low": low, "high": high}


def by_age(new: pd.Series, old: pd.Series, ages: np.ndarray, label: str) -> list[dict]:
    rows = [{"comparison": label, "ages": "all", "users": len(new), **compare(new, old)}]
    for low, high in AGE_BANDS:
        users = new.index[(ages[new.index] >= low) & (ages[new.index] < high)]
        band = f"{low}-{high - 1}" if high < 100 else f"{low}+"
        rows.append(
            {
                "comparison": label,
                "ages": band,
                "users": len(users),
                **compare(new.loc[users], old.loc[users]),
            }
        )
    return rows


def run() -> None:
    per_user = {
        "split": {"mode": "per_user"},
        "paths": {"results": "results/per_user", "tuned": "results/per_user/tuned"},
    }
    contexts = {
        "per_user": load_context(load_config(overrides=per_user)),
        "global": load_context(load_config()),
    }
    config, dataset = contexts["global"].config, contexts["global"].dataset
    ages = load_ages(resolve_path(config, "data"))
    years = load_release_years(resolve_path(config, "data"))
    curve = formative_years(age_at_release(ages, years), PEAK, WIDTH)
    run_dir = start_run(config, "life_stage_study")

    effect = effect_table(dataset, ages, years, discovery_users(dataset), n_boot=500)
    effect.to_csv(run_dir / "effect.csv", index=False)
    print("=== How often films from around age 20 are liked, against expectation ===")
    print(effect.to_string(index=False, float_format="%.3f"))

    # Everything below that is chosen is chosen here, on validation.
    width, widths = select_age_width(dataset, ages)
    widths.to_csv(run_dir / "validation_age_width.csv")
    print(f"\nNew users, validation. Chosen age width: {width}")
    print(widths.to_string(float_format="%.4f"))
    specs, weights = {}, {}
    for mode, context in contexts.items():
        chosen = {s.name: s for s in standard_models(context.config) if s.name in (C, EASE)}
        specs[mode] = chosen
        phase = validation_phase(dataset, context.split, context.positive_threshold)
        for name, spec in chosen.items():
            weights[mode, name], scores = select_prior_weight(spec, phase, curve)
            print(f"{mode} {name}: prior weight {weights[mode, name]}, validation {scores}")
        if mode == "per_user":
            learning = first_ratings_curve(chosen, phase, ages, width)
            switch = switch_point(learning)
            print(f"\nFirst ratings, validation. Similar-age lists are used up to {switch} ratings")
            print(learning.groupby("ratings").mean().drop(columns="user").round(4).to_string())

    rows, exposure = [], []
    for mode, context in contexts.items():
        phase = test_phase(dataset, context.split, context.positive_threshold)
        folder = run_dir / mode
        folder.mkdir()
        record_cohorts(folder, phase)
        record_models(folder, list(specs[mode].values()))
        fitted = {name: phase.fit(spec.build()) for name, spec in specs[mode].items()}
        for name, model in fitted.items():
            prior = LifeStagePrior(model, curve, weights[mode, name])
            runs = {
                "without": evaluate_ranking(model, phase),
                "with": evaluate_ranking(prior, phase),
            }
            ndcg = {key: r.per_user.set_index("user")["ndcg"] for key, r in runs.items()}
            rows += by_age(ndcg["with"], ndcg["without"], ages, f"{mode}: {name} + life stage")
            for key, result in runs.items():
                top = {u: items[0] for u, items in result.recommendations.items()}
                changed = np.mean([runs["without"].recommendations[u][0] != top[u] for u in top])
                exposure.append(
                    {
                        "split": mode,
                        "model": name,
                        "prior": key,
                        "ndcg": ndcg[key].mean(),
                        "top_film_changed_pct": 100 * changed,
                        **fairness_report(result, phase),
                    }
                )

        if mode == "global":
            everyone = phase.with_cold_users()
            new = new_users_of(everyone)
            popular, similar = (
                phase.fit(m) for m in (Popularity(), SimilarAgePopularity(ages, width))
            )
            base = per_user_ndcg(popular, everyone)
            aged = per_user_ndcg(similar, everyone)
            rows += by_age(aged.loc[new], base.loc[new], ages, "new users: similar age")
            rng = np.random.default_rng(0)
            shuffled = [
                per_user_ndcg(
                    phase.fit(SimilarAgePopularity(rng.permutation(ages), width)), everyone
                )
                for _ in range(20)
            ]
            control = pd.concat(shuffled, axis=1).mean(axis=1)
            rows += by_age(control.loc[new], base.loc[new], ages, "new users: shuffled ages")
            for name, model in fitted.items():
                served = [
                    per_user_ndcg(ColdStartFallback(model, fallback, set(phase.seen)), everyone)
                    for fallback in (similar, popular)
                ]
                rows += by_age(*served, ages, f"all 211 users: {name} with similar-age start")
        else:
            learning = first_ratings_curve(specs[mode], phase, ages, width)
            learning.to_csv(folder / "first_ratings.csv", index=False)
            hybrid = learning["Similar age"].where(learning["ratings"] <= switch, learning[C])
            learning["C with similar-age start"] = hybrid
            print("\n=== First ratings, test ===")
            print(learning.groupby("ratings").mean().drop(columns="user").round(4).to_string())
            for n, part in learning.set_index("user").groupby("ratings"):
                for other in ("Popularity", C, EASE):
                    label = f"first {n} ratings: similar-age start vs {other}"
                    pair = compare(part["C with similar-age start"], part[other])
                    rows.append({"comparison": label, "ages": "all", "users": len(part), **pair})

    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "comparisons.csv", index=False)
    exposure = pd.DataFrame(exposure)
    exposure.to_csv(run_dir / "exposure.csv", index=False)
    print("\n=== Test, NDCG@10 differences with 95% intervals ===")
    print(table.to_string(index=False, float_format="%.4f"))
    shown = ["ndcg", "top_film_changed_pct", "coverage_pct", "rank_merit_gap", "recall_tail"]
    print(exposure[["split", "model", "prior", *shown]].round(4).to_string(index=False))
    print(f"\nResults saved to {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Life-stage study")
    parser.add_argument("--checks", action="store_true", help="Only the descriptive checks")
    run_checks() if parser.parse_args().checks else run()
