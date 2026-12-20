"""Do the main findings from MovieLens 100K hold for a second group of people?

MovieLens 1M has 6,040 users who joined in 2000, none of them in MovieLens 100K. This plan was
written on 20 December 2026, after looking only at group sizes and run times.

Main questions, each answered by one interval on test data, whatever the result:

1. Does Model C beat EASE on NDCG@10? Asked for the global split and for the per-user split.
2. Do people aged 35 and over like films from around age 20 more often than expected? The peak
   (20) and width (6 years) stay as they were. Ages come in bands here, so the middle of each band
   stands in for the age, which blurs the effect.
3. Do similar-age lists beat Popularity for users with no earlier ratings?

Everything else is secondary: Model D and fairness, replay, the next-film measure, the stress
tests, and how well the settings tuned on 100K work here without retuning.

Tuning follows Stages 1 and 2 on this dataset's own validation data. The grids are the same, with
room added where more data may need it, for EASE as well as for Model C: ItemKNN up to 600
neighbours, EASE regularisation up to 5,000 and Model C vectors up to 128 numbers.

MovieLens 100K stays the main dataset. Run `tune` for both splits, then `score`, then `age`:
`uv run python -m cognitiverec.experiments.second_dataset tune --split global`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cognitiverec.config import PROJECT_ROOT, load_config, load_tuned, resolve_path
from cognitiverec.data import Dataset, life_stage
from cognitiverec.data.movielens_1m import COLLECTED, load_movielens_1m
from cognitiverec.evaluation.protocol import ColdStartFallback, Phase, test_phase
from cognitiverec.experiments import stage1_baselines, stage2_cognitive
from cognitiverec.experiments.common import (
    ModelSpec,
    load_context,
    paired_comparisons,
    ranking_and_replay,
    record_cohorts,
    record_models,
    reliability_stress,
    standard_models,
    start_run,
)
from cognitiverec.experiments.life_stage_study import (
    PEAK,
    WIDTH,
    by_age,
    formative_effect,
    new_users_of,
    per_user_ndcg,
    select_age_width,
)
from cognitiverec.experiments.next_film_study import next_film_hits
from cognitiverec.models import Popularity
from cognitiverec.models.life_stage import SimilarAgePopularity

KNN, EASE, C, D = "B1: ItemKNN", "B3: EASE", "C: Cognitive", "D: Cognitive + UCB"
C_100K, EASE_100K = "C, settings from 100K", "EASE, settings from 100K"
PAIRS = [(C, EASE), (D, EASE), (D, C), (C_100K, EASE_100K), (C, C_100K)]
WIDER = {
    "stage1_baselines": {
        "baselines": {
            "ItemKNN": {"top_k": [20, 50, 80, 150, 300, 600]},
            "EASE": {
                "regularization": [10.0, 50.0, 100.0, 200.0, 300.0, 500.0, 1000.0, 2000.0, 5000.0]
            },
        }
    },
    "stage2_cognitive": {"search": {"grid": {"n_factors": [16, 32, 64, 128]}}},
}


def settings(stage: str | None, mode: str) -> dict[str, Any]:
    folder = f"results/ml_1m/{mode}"
    return load_config(
        stage,
        {
            "split": {"mode": mode},
            "paths": {"results": folder, "tuned": f"{folder}/tuned"},
            **WIDER.get(stage or "", {}),
        },
    )


def tune(mode: str, stage: str) -> None:
    dataset, _, _ = load_movielens_1m(resolve_path(load_config(), "data"))
    if stage in ("baselines", "all"):
        stage1_baselines.run(settings("stage1_baselines", mode), dataset)
    if stage in ("cognitive", "all"):
        stage2_cognitive.run(settings("stage2_cognitive", mode), dataset)


def _with_100k_settings(mode: str) -> list[ModelSpec]:
    folder = "configs/tuned" if mode == "global" else "results/per_user/tuned"
    config = load_config(overrides={"paths": {"tuned": str(PROJECT_ROOT / folder)}})
    return [
        ModelSpec(EASE_100K, "EASE", load_tuned(config, "baselines")["EASE"]),
        ModelSpec(C_100K, "Cognitive", load_tuned(config, "cognitive")["model_c"]),
    ]


def score(mode: str) -> None:
    """Score every model once on test."""
    dataset, _, _ = load_movielens_1m(resolve_path(load_config(), "data"))
    config = settings("stage3_trust", mode)
    context = load_context(config, dataset)
    phase = test_phase(dataset, context.split, context.positive_threshold)
    models = [*standard_models(config), *_with_100k_settings(mode)]
    run_dir = start_run(config, "score")
    record_cohorts(run_dir, phase)
    record_models(run_dir, models)

    summaries, per_user, hits = [], [], []
    for spec in models:
        print(f"{mode}: {spec.name}...", flush=True)
        model = phase.fit(spec.build())
        # Only Model D depends on the order in which users are served.
        seeds = config["seeds"] if spec.name == D else config["seeds"][:1]
        results = [ranking_and_replay(model, phase, context.k, seed) for seed in seeds]
        summary = pd.DataFrame([row for row, _ in results]).mean().to_dict()
        per_user.extend(frame.assign(model=spec.name) for _, frame in results)
        if spec.name not in (C_100K, EASE_100K):
            stress, _ = reliability_stress(model, phase, config, config["seeds"][0])
            summary.update(stress)
            people = next_film_hits(model, phase, context.k)
            people["next_film_pct"] = 100 * people["listed"] / people["ratings"]
            summary["next_film_pct"] = people["next_film_pct"].mean()
            hits.append(people.assign(model=spec.name))
        summaries.append({"model": spec.name, **summary})
        pd.DataFrame(summaries).to_csv(run_dir / "metrics.csv", index=False)

    users = pd.concat(per_user, ignore_index=True)
    users.to_csv(run_dir / "per_user.csv", index=False)
    people = pd.concat(hits, ignore_index=True)
    people.to_csv(run_dir / "next_film.csv", index=False)
    table = pd.concat(
        [
            paired_comparisons(users, KNN, PAIRS),
            paired_comparisons(people, KNN, PAIRS, ("next_film_pct",)),
        ]
    )
    table.to_csv(run_dir / "comparisons.csv", index=False)
    print(table.to_string(index=False, float_format="%.4f"))
    print(f"Results saved to {run_dir}")


_SHARED: dict[str, Any] = {}  # filled before the worker processes start, so they share memory


def _effect(job: tuple[str, np.ndarray]) -> float:
    outcome, users = job
    return formative_effect(
        _SHARED[outcome][users], _SHARED["ages"][users], _SHARED["years"], PEAK, WIDTH
    )


def formative_table(dataset: Dataset, ages: np.ndarray, years: np.ndarray) -> pd.DataFrame:
    """Answer question 2, with the other age groups and "picked" as secondary rows."""
    ratings = dataset.interactions
    picked = np.zeros((dataset.n_users, dataset.n_items), dtype=bool)
    picked[ratings["user"], ratings["item"]] = True
    liked = np.zeros_like(picked)
    good = ratings[ratings["rating"] >= 4.0]
    liked[good["user"], good["item"]] = True
    # The age helpers assume ratings from 1998. Moving the release years back by the difference
    # gives the age at release in the year these ratings were made.
    moved = years - (COLLECTED - life_stage.COLLECTED)
    _SHARED.update(ages=ages, years=moved, liked=liked, picked=picked)
    groups = {"35 and over": ages >= 35, "under 35": ages < 35, "all": ages > 0}
    rng = np.random.default_rng(0)
    rows = []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for band, member in groups.items():
            users = np.flatnonzero(member & liked.any(axis=1))
            draws = 200 if band == "35 and over" else 60
            for outcome in ("liked", "picked"):
                jobs = [(outcome, rng.choice(users, len(users))) for _ in range(draws)]
                effect, *samples = pool.map(_effect, [(outcome, users), *jobs])
                low, high = np.percentile(samples, [2.5, 97.5])
                rows.append((outcome, band, len(users), effect, low, high, draws))
                print(rows[-1], flush=True)
    names = ["outcome", "ages", "users", "times_as_often", "low", "high", "draws"]
    return pd.DataFrame(rows, columns=names)


def new_user_table(dataset: Dataset, ages: np.ndarray, phase: Phase) -> tuple[list[dict], float]:
    """Answer question 3. The age width is chosen on new users in validation windows."""
    width, _ = select_age_width(dataset, ages)
    everyone = phase.with_cold_users()
    new = new_users_of(everyone)
    popular = phase.fit(Popularity())
    similar = phase.fit(SimilarAgePopularity(ages, width))
    base, aged = per_user_ndcg(popular, everyone), per_user_ndcg(similar, everyone)
    rows = by_age(aged.loc[new], base.loc[new], ages, "new users: similar age vs Popularity")
    rng = np.random.default_rng(0)
    shuffled = [
        per_user_ndcg(phase.fit(SimilarAgePopularity(rng.permutation(ages), width)), everyone)
        for _ in range(20)
    ]
    control = pd.concat(shuffled, axis=1).mean(axis=1)
    rows += by_age(control.loc[new], base.loc[new], ages, "new users: shuffled ages vs Popularity")
    for spec in standard_models(settings(None, "global")):
        if spec.name in (EASE, C):
            model = phase.fit(spec.build())
            served = [
                per_user_ndcg(ColdStartFallback(model, start, set(phase.seen)), everyone)
                for start in (similar, popular)
            ]
            rows += by_age(*served, ages, f"all users: {spec.name} with similar-age start")
    return rows, width


def age() -> None:
    dataset, ages, years = load_movielens_1m(resolve_path(load_config(), "data"))
    config = settings(None, "global")
    context = load_context(config, dataset)
    phase = test_phase(dataset, context.split, context.positive_threshold)
    run_dir = start_run(config, "age")
    rows, width = new_user_table(dataset, ages, phase)
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "new_users.csv", index=False)
    (run_dir / "age_width.yaml").write_text(yaml.safe_dump({"width": width}), encoding="utf-8")
    print(f"Age width from validation: {width}")
    print(table.to_string(index=False, float_format="%.4f"), flush=True)
    formative_table(dataset, ages, years).to_csv(run_dir / "effect.csv", index=False)
    print(f"Results saved to {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Second dataset: MovieLens 1M")
    parser.add_argument("part", choices=("tune", "score", "age"))
    parser.add_argument("--split", choices=("global", "per_user"), default="global")
    parser.add_argument("--models", choices=("baselines", "cognitive", "all"), default="all")
    args = parser.parse_args()
    if args.part == "tune":
        tune(args.split, args.models)
    elif args.part == "score":
        score(args.split)
    else:
        age()


if __name__ == "__main__":
    main()
