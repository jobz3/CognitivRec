"""Would a different long-term memory and fairer tuning make Model C better?

An outside review (20 December 2026) suggested replacing Model C's long-term memory, one average
film vector per user, with EASE's film-to-film links. This study tests that and three related
changes. The plan below was written after looking at validation data only.

What changes in the model:

- Links. Both memories can recall films through links as well as through vectors (`link_share`).
- Exact reasons. A reason is what a liked film adds to the score, not its attention weight. Until
  now, tuning had to reject settings with strong recency, because their attention nearly always
  named the newest film. The same limit now applies to the exact reasons.
- Two goals. Settings are chosen on the mean of first-list NDCG@10 and replay NDCG@10.

Every candidate gets the same number of random trials, the same pooled validation users and the
same goal, and so do the controls:

- EASE retuned for both goals.
- EASE with recent likes counted more, which gives EASE the same knowledge of rating order.
- The plain average of Model C's and EASE's rescaled scores, so a gain is not just an ensemble.

The new Model C is whichever of "vectors", "links" and "vectors and links" scores best on
validation. Main questions on test, for both splits and both goals:

1. Is the new Model C better than the current one?
2. Is it better than EASE tuned for both goals?
3. Is it better than the two controls?

Test data has been used before in this project, so a small gain needs care.

The same study on MovieLens 1M (`--data 1m`) was planned after the 100K results and before any
1M run of these models:

- The new Model C is fixed as "vectors and links", which validation chose on both 100K splits.
- Main question: does the current Model C beat EASE with recent likes counted more? On 100K it did
  so only narrowly on the per-user split, and it lost on the global split.
- Second: is the new Model C better than the current one? Third: is "links" alone better than the
  current one on the global split, as it was for 76 users on 100K?
- The grids also offer centred vectors and stronger regularisation, because tuning on 1M had
  picked both before. Stress tests use one seed instead of five to save time.

Run
`uv run python -m cognitiverec.experiments.links_study tune --split global`, then `score` with the
folder it printed as `--tuned`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cognitiverec.config import load_config, load_tuned, resolve_path
from cognitiverec.data.movielens_1m import load_movielens_1m
from cognitiverec.evaluation.explainability import evaluate_fidelity
from cognitiverec.evaluation.protocol import Phase, evaluate_ranking, test_phase, validation_phase
from cognitiverec.evaluation.reliability import evaluate_noise, evaluate_replay
from cognitiverec.experiments.common import (
    load_context,
    paired_comparisons,
    ranking_and_replay,
    record_cohorts,
    reliability_stress,
    start_run,
)
from cognitiverec.experiments.next_film_study import next_film_hits
from cognitiverec.experiments.second_dataset import settings
from cognitiverec.experiments.stage2_cognitive import memory_report, selection_phases
from cognitiverec.models import EASE, CognitiveRecommender, Recommender

C_NOW, C_NOW_EXACT, EASE_NOW = "C now", "C now, exact reasons", "EASE now"
VECTORS, LINKS, MIXED = "C, vectors", "C, links", "C, vectors and links"
EASE_BOTH, EASE_RECENT, AVERAGE = "EASE, both goals", "EASE, recent likes", "Average of C and EASE"
CANDIDATES = (VECTORS, LINKS, MIXED)
FOLDER = {"100k": "links_study", "1m": "links_study/ml_1m"}
SHOWN = [
    "ndcg",
    "replay_ndcg",
    "next_film_pct",
    "ndcg_debiased",
    "coverage_pct",
    "rank_merit_gap",
    "recall_tail",
    "shift_adaptation_gain",
    "shift_retention_pct",
    "noise_retention_5_pct",
    "fidelity_gap",
    "top1_change_strongest_pct",
    "top1_change_other_pct",
    "kendall_tau",
    "score_rises_pct",
]

REGULARIZATION = [50.0, 100.0, 200.0, 300.0, 500.0, 1000.0, 2000.0]
REGULARIZATION_1M = [200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0]
MEMORY = {
    "memory_size": [6, 12, 24],
    "base_alpha": [0.25, 0.4, 0.55, 0.75, 0.9],
    "alpha_after_break": [None, 0.0, 0.1, 0.25, 0.4, 0.75],
    "decay_lambda": [0.0, 0.15, 0.3, 0.5],
    "attention_temperature": [0.3, 1.0, 3.0],
}
FILM_VECTORS = {"n_factors": [16, 32, 64, 128], "norm_damping": [0.0, 0.25, 0.5, 0.75]}
FIXED = {
    "embedding": "pure",
    "use_rpe": False,
    "normalize_embeddings": False,
    "lt_rate": 0.05,
    "exact_reasons": True,
}
GRIDS: dict[str, dict[str, list]] = {
    VECTORS: {**FILM_VECTORS, **MEMORY},
    LINKS: {
        **FILM_VECTORS,
        **MEMORY,
        "link_share": [1.0],
        "link_regularization": REGULARIZATION,
    },
    MIXED: {
        **FILM_VECTORS,
        **MEMORY,
        "link_share": [0.1, 0.2, 0.35, 0.5, 0.65, 0.8],
        "link_regularization": REGULARIZATION,
    },
    # A huge temperature switches attention to similarity off, so only recency is left.
    EASE_RECENT: {
        **MEMORY,
        "attention_temperature": [1e9],
        "link_share": [1.0],
        "link_regularization": REGULARIZATION,
    },
    AVERAGE: {
        **FILM_VECTORS,
        **MEMORY,
        "ease_weight": [0.1, 0.25, 0.5, 1.0, 2.0],
        "ease_regularization": REGULARIZATION,
    },
}


class AverageOfTwo(Recommender):
    """Model C's scores plus EASE's, each divided by its spread. A control, not a proposal."""

    def __init__(self, ease_weight: float, ease_regularization: float, **params: Any) -> None:
        self.ease_weight = ease_weight
        self.cognitive = CognitiveRecommender(**params)
        self.ease = EASE(ease_regularization)

    def fit(self, history: pd.DataFrame, n_users: int, n_items: int) -> AverageOfTwo:
        self.cognitive.fit(history, n_users, n_items)
        self.ease.fit(history, n_users, n_items)
        return self

    def score(self, user: int) -> np.ndarray:
        first, second = self.cognitive.score(user), self.ease.score(user)
        return first / max(first.std(), 1e-12) + self.ease_weight * second / max(
            second.std(), 1e-12
        )

    def observe(self, user: int, item: int, rating: float, timestamp: float) -> None:
        self.cognitive.observe(user, item, rating, timestamp)
        self.ease.observe(user, item, rating, timestamp)

    def set_request_time(self, user: int, timestamp: float) -> None:
        self.cognitive.set_request_time(user, timestamp)


def build(name: str, params: dict[str, Any]) -> Recommender:
    if name in (EASE_NOW, EASE_BOTH):
        return EASE(**params)
    return AverageOfTwo(**params) if name == AVERAGE else CognitiveRecommender(**params)


def grids_for(data: str) -> tuple[list[float], dict[str, dict[str, list]]]:
    """Return EASE's regularisation values and the other models' grids for a dataset."""
    if data == "100k":
        return REGULARIZATION, GRIDS
    grids = {}
    for name, grid in GRIDS.items():
        grids[name] = dict(grid)
        for key in ("link_regularization", "ease_regularization"):
            if key in grid:
                grids[name][key] = REGULARIZATION_1M
        if "n_factors" in grid:
            grids[name]["embedding"] = ["pure", "centred"]
    return REGULARIZATION_1M, grids


def trials(n_trials: int, seed: int, data: str = "100k") -> list[tuple[str, dict[str, Any]]]:
    """Return every setting to try: EASE's whole grid, and random picks for the others."""
    regularization, grids = grids_for(data)
    jobs = [(EASE_BOTH, {"regularization": value}) for value in regularization]
    for name, grid in grids.items():
        rng = np.random.default_rng(seed)
        seen = set()
        for _ in range(n_trials * 20):
            if len(seen) == n_trials:
                break
            pick = {key: values[int(rng.integers(len(values)))] for key, values in grid.items()}
            if tuple(pick.values()) not in seen:
                seen.add(tuple(pick.values()))
                jobs.append((name, {**FIXED, **pick}))
    return jobs


_PHASES: list[Phase] = []  # filled before the worker processes start, so they share memory


def _try(job: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    name, params = job
    first, replay = [], []
    for phase in _PHASES:
        model = phase.fit(build(name, params))
        first.append(evaluate_ranking(model, phase).per_user["ndcg"])
        replay.append(evaluate_replay(model, phase)["ndcg"])
    row = {"model": name, "params": params, "ndcg": float(pd.concat(first).mean())}
    row["replay_ndcg"] = float(pd.concat(replay).mean())
    return {**row, "both": (row["ndcg"] + row["replay_ndcg"]) / 2}


def _check(job: tuple[str, dict[str, Any]]) -> dict[str, float]:
    """Return what the two robustness rules need, measured on the main validation phase."""
    name, params = job
    phase = _PHASES[0]
    model = phase.fit(build(name, params))
    checks = {
        "noise_retention_5_pct": evaluate_noise(model, phase, 5, 10, np.random.default_rng(42))
    }
    if name in CANDIDATES:
        checks["newest_reason_pct"] = memory_report(model, phase)["attention_on_newest_memory_pct"]
    return checks


def select(
    config: dict[str, Any], phases: list[Phase], n_trials: int, workers: int, data: str = "100k"
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Return the best setting per model that passes the rules of Stage 2, and every trial."""
    search = config["search"]
    _PHASES[:] = phases
    with ProcessPoolExecutor(max_workers=workers) as pool:
        table = pd.DataFrame(pool.map(_try, trials(n_trials, search["seed"], data)))
        table = table.sort_values("both", ascending=False, kind="stable").reset_index(drop=True)
        top = table.groupby("model", sort=False).head(search["robustness_candidates"]).index
        jobs = [(table.at[i, "model"], table.at[i, "params"]) for i in top]
        checks = pd.DataFrame(list(pool.map(_check, jobs)), index=top)
    table = table.join(checks)
    passes = (table["noise_retention_5_pct"] >= search["min_noise_retention"]) & ~(
        table["newest_reason_pct"] > search["max_newest_attention_pct"]
    )
    best = table[passes].groupby("model", sort=False).head(1)
    table["selected"] = table.index.isin(best.index)
    return dict(zip(best["model"], best["params"], strict=True)), table


def context_for(mode: str, data: str = "100k") -> Any:
    if data == "1m":
        dataset, _, _ = load_movielens_1m(resolve_path(load_config(), "data"))
        return load_context(settings("stage2_cognitive", mode), dataset)
    overrides: dict[str, Any] = {"split": {"mode": mode}}
    if mode == "per_user":
        overrides["paths"] = {"results": "results/per_user", "tuned": "results/per_user/tuned"}
    return load_context(load_config("stage2_cognitive", overrides))


def tune(mode: str, n_trials: int, workers: int, data: str = "100k") -> None:
    context = context_for(mode, data)
    main = validation_phase(context.dataset, context.split, context.positive_threshold)
    phases = selection_phases(context.config, context.dataset, context.split, main)
    run_dir = start_run(load_config(), f"{FOLDER[data]}/{mode}/tune")
    record_cohorts(run_dir, *phases)
    chosen, table = select(context.config, phases, n_trials, workers, data)
    scores = table[table["selected"]].set_index("model")["both"]
    new = scores[[name for name in CANDIDATES if name in scores]].idxmax()
    new = MIXED if data == "1m" else new  # fixed in advance, see the plan above
    table.to_csv(run_dir / "trials.csv", index=False)
    (run_dir / "chosen.yaml").write_text(
        yaml.safe_dump({"new_model_c": new, "settings": chosen}), encoding="utf-8"
    )
    shown = table[table["selected"]].drop(columns=["params", "selected"])
    print(f"=== {mode}, validation ===\n{shown.to_string(index=False, float_format='%.4f')}")
    for name, params in chosen.items():
        print(name, {key: value for key, value in params.items() if key not in FIXED})
    print(f"New Model C: {new}\nResults saved to {run_dir}")


def _score(job: tuple[str, dict[str, Any], dict[str, Any]]) -> tuple[dict, pd.DataFrame]:
    """Run every measure on test for one model."""
    name, params, config = job
    phase = _PHASES[0]
    model = phase.fit(build(name, params))
    k, seed = config["evaluation"]["k"], config["seeds"][0]
    summary, users = ranking_and_replay(model, phase, k, seed)
    stress = [reliability_stress(model, phase, config, seed)[0] for seed in config["seeds"]]
    summary.update(pd.DataFrame(stress).mean().to_dict())
    summary.update(evaluate_fidelity(model, phase, k, np.random.default_rng(seed)))
    people = next_film_hits(model, phase, k)
    people["next_film_pct"] = 100 * people["listed"] / people["ratings"]
    summary["next_film_pct"] = people["next_film_pct"].mean()
    users = users.merge(people[["user", "next_film_pct"]], on="user", how="outer")
    return {"model": name, **summary}, users.assign(model=name)


def score(mode: str, tuned: Path, workers: int, data: str = "100k") -> None:
    """Score the chosen settings once on test, next to the current Model C and EASE."""
    context = context_for(mode, data)
    config = load_config("stage3_trust", {"split": {"mode": mode}})
    if data == "1m":
        config["seeds"] = config["seeds"][:1]
    phase = test_phase(context.dataset, context.split, context.positive_threshold)
    chosen = yaml.safe_load((tuned / "chosen.yaml").read_text(encoding="utf-8"))
    new = chosen["new_model_c"]
    current = load_tuned(context.config, "cognitive")["model_c"]
    models = {
        EASE_NOW: load_tuned(context.config, "baselines")["EASE"],
        C_NOW: current,
        C_NOW_EXACT: {**current, "exact_reasons": True},
        **chosen["settings"],
    }
    run_dir = start_run(load_config(), f"{FOLDER[data]}/{mode}/score")
    record_cohorts(run_dir, phase)
    (run_dir / "models.yaml").write_text(
        yaml.safe_dump({"tuned_in": str(tuned), "new_model_c": new, "settings": models}),
        encoding="utf-8",
    )
    _PHASES[:] = [phase]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_score, [(*item, config) for item in models.items()]))
    metrics = pd.DataFrame([row for row, _ in results])
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    users = pd.concat([frame for _, frame in results], ignore_index=True)
    users.to_csv(run_dir / "per_user.csv", index=False)
    others = [C_NOW, EASE_NOW, EASE_BOTH, EASE_RECENT, AVERAGE, *CANDIDATES]
    pairs = [(new, other) for other in others if other not in (new, C_NOW)]
    pairs += [(C_NOW, EASE_NOW), (C_NOW, EASE_RECENT), (EASE_RECENT, EASE_BOTH)]
    pairs += [(LINKS, EASE_RECENT)]
    measures = ("ndcg", "replay_ndcg", "next_film_pct", "ndcg_debiased")
    table = paired_comparisons(users, C_NOW, pairs, measures)
    table.to_csv(run_dir / "comparisons.csv", index=False)
    print(f"=== {mode}, test, {len(phase.users)} users. New Model C: {new} ===")
    print(metrics.set_index("model")[SHOWN].T.to_string(float_format="%.4f"))
    print(table.to_string(index=False, float_format="%.4f"))
    print(f"Results saved to {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Links, exact reasons and two goals for Model C")
    parser.add_argument("part", choices=("tune", "score"))
    parser.add_argument("--split", choices=("global", "per_user"), default="global")
    parser.add_argument("--data", choices=("100k", "1m"), default="100k")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--tuned", type=Path, help="the folder that `tune` wrote, for `score`")
    args = parser.parse_args()
    if args.part == "tune":
        tune(args.split, args.trials, args.workers, args.data)
    elif args.tuned is None:
        parser.error("score needs --tuned")
    else:
        score(args.split, args.tuned, args.workers, args.data)


if __name__ == "__main__":
    main()
