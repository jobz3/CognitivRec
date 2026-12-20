"""Was the film a person rated next already in the top 10?

Every later rating of every test user is played in order. Each model makes its list first, then
learns from the rating. The result is the share of next films that were already in the list,
averaged over people. This is the measure the live demo shows.

It is a different question from NDCG@10. NDCG scores one list, made once, against everything the
user goes on to like. This asks for the very next film, whether or not the user liked it, and the
model may learn along the way. 75.8% of ratings share a timestamp with another rating by the same
user, so the order inside such a batch is arbitrary, though it is the same for every model.

Nothing is tuned here. Run `uv run python -m cognitiverec.experiments.next_film_study`.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from cognitiverec.config import load_config
from cognitiverec.evaluation.protocol import Phase, rank_top_k, test_phase
from cognitiverec.evaluation.stats import bootstrap_ci
from cognitiverec.experiments.common import (
    load_context,
    record_cohorts,
    record_models,
    standard_models,
    start_run,
)
from cognitiverec.models import Recommender

PAIRS = (
    ("C: Cognitive", "B3: EASE"),
    ("D: Cognitive + UCB", "B3: EASE"),
    ("C: Cognitive", "B1: ItemKNN"),
    ("D: Cognitive + UCB", "C: Cognitive"),
)


def next_film_hits(model: Recommender, phase: Phase, k: int = 10) -> pd.DataFrame:
    """Return, for each person, how many next films were already listed, and listed then liked."""
    model = copy.deepcopy(model)
    rows = []
    for user, stream in phase.streams.items():
        hidden = phase.excluded_items(user).tolist()
        listed = liked = 0
        for row in stream.itertuples(index=False):
            film, rating, when = int(row.item), float(row.rating), float(row.timestamp)
            model.set_request_time(user, when)
            top = rank_top_k(model.score(user), np.array(hidden), k)
            model.record_impression(top)
            hit = film in top
            listed += hit
            liked += hit and rating >= phase.positive_threshold
            model.observe(user, film, rating, when)
            hidden.append(film)
        rows.append((user, len(stream), listed, liked))
    return pd.DataFrame(rows, columns=["user", "ratings", "listed", "listed_and_liked"])


def run() -> None:
    per_user = {
        "split": {"mode": "per_user"},
        "paths": {"results": "results/per_user", "tuned": "results/per_user/tuned"},
    }
    contexts = {
        "per_user": load_context(load_config(overrides=per_user)),
        "global": load_context(load_config()),
    }
    run_dir = start_run(contexts["global"].config, "next_film_study")
    for mode, context in contexts.items():
        phase = test_phase(context.dataset, context.split, context.positive_threshold)
        specs = standard_models(context.config)
        folder = run_dir / mode
        folder.mkdir()
        record_cohorts(folder, phase)
        record_models(folder, specs)

        frames = [
            next_film_hits(phase.fit(spec.build()), phase, context.k).assign(model=spec.name)
            for spec in specs
        ]
        people = pd.concat(frames, ignore_index=True)
        for name in ("listed", "listed_and_liked"):
            people[f"{name}_pct"] = 100 * people[name] / people["ratings"]
        people.to_csv(folder / "per_user.csv", index=False)

        measures = ["listed_pct", "listed_and_liked_pct"]
        summary = people.groupby("model", sort=False)[measures].mean().reset_index()
        summary["people"] = people["user"].nunique()
        summary["ratings"] = int(frames[0]["ratings"].sum())
        summary.to_csv(folder / "summary.csv", index=False)

        pairs = []
        for measure in measures:
            table = people.pivot(index="user", columns="model", values=measure)
            for model, baseline in PAIRS:
                gap = (table[model] - table[baseline]).to_numpy()
                mean, low, high = bootstrap_ci(gap, np.random.default_rng(0))
                pairs.append(
                    {
                        "measure": measure,
                        "model": model,
                        "compared_with": baseline,
                        "points": mean,
                        "ci_low": low,
                        "ci_high": high,
                        "people_ahead_pct": 100 * (gap > 0).mean(),
                        "people_tied_pct": 100 * (gap == 0).mean(),
                        "people_behind_pct": 100 * (gap < 0).mean(),
                    }
                )
        pairs = pd.DataFrame(pairs)
        pairs.to_csv(folder / "comparisons.csv", index=False)
        print(f"\n=== {mode} test ===")
        print(summary.to_string(index=False, float_format="%.2f"))
        print(pairs.to_string(index=False, float_format="%.2f"))
    print(f"\nResults saved to {run_dir}")


if __name__ == "__main__":
    run()
