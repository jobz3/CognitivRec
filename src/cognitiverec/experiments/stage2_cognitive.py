"""Stage 2: tune Models C and D on validation. Owners: Mudit and Abhinav."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import yaml

from cognitiverec.config import load_config, save_tuned
from cognitiverec.data import Dataset, Split, chronological_split
from cognitiverec.evaluation.protocol import Phase, evaluate_ranking, validation_phase
from cognitiverec.evaluation.reliability import evaluate_noise, evaluate_replay
from cognitiverec.experiments.common import (
    StageOutput,
    candidate_score_scale,
    load_context,
    ranking_summary,
    record_cohorts,
    start_run,
)
from cognitiverec.models import CognitiveRecommender


def _sample_trials(search: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the model's defaults, as a baseline trial, plus distinct random grid picks."""
    rng = np.random.default_rng(search["seed"])
    grid = search["grid"]
    defaults = CognitiveRecommender()
    trials: list[dict[str, Any]] = [{name: getattr(defaults, name) for name in grid}]
    seen = {tuple(trials[0].values())}
    for _ in range(search["n_trials"] * 20):
        if len(trials) > search["n_trials"]:
            break
        trial = {name: values[int(rng.integers(len(values)))] for name, values in grid.items()}
        key = tuple(trial.values())
        if key not in seen:
            seen.add(key)
            trials.append(trial)
    return trials


def selection_phases(
    config: dict[str, Any], dataset: Dataset, split: Split, phase: Phase
) -> list[Phase]:
    """Return the main validation phase plus earlier phases, so selection does not fit one block.

    Global split: the main validation window holds only about a hundred users, too few to rank a
    large search reliably. Earlier windows add users whose validation ratings all come before the
    main validation window starts, so no later data can reach the selection.

    Per-user split: a setting tuned on one block of each user's ratings can transfer badly to
    other points in their history, as an exploration weight did. `pool_user_blocks` adds earlier
    blocks, given as shares of each user's ratings, that end inside the training portion.
    """
    phases = [phase]
    threshold = config["evaluation"]["positive_threshold"]
    if split.mode == "per_user":
        train_share = config["split"]["train"]
        ordered = dataset.interactions.sort_values(["user", "timestamp"], kind="stable")
        ordered = ordered.reset_index(drop=True)
        position = ordered.groupby("user").cumcount() / ordered.groupby("user")["item"].transform(
            "size"
        )
        for block in config["search"].get("pool_user_blocks", []):
            if not 0 < block["start"] < block["end"] <= train_share:
                continue
            history = ordered[position < block["start"]].reset_index(drop=True)
            targets = ordered[(position >= block["start"]) & (position < block["end"])]
            extra = Phase(
                f"block {block['start']}-{block['end']}",
                history,
                targets.reset_index(drop=True),
                dataset,
                threshold,
            )
            if len(extra.users):
                phases.append(extra)
        return phases
    if split.mode != "global" or not len(split.val):
        return phases
    start = split.val["timestamp"].min()
    for window in config["search"].get("pool_windows", []):
        end = round(window["train"] + window["val"], 10)
        try:
            earlier = chronological_split(
                dataset.interactions,
                window["train"],
                window["val"],
                mode="global",
                test_end=min(1.0, end + window["val"]),
            )
        except ValueError:
            continue
        if not len(earlier.val) or earlier.val["timestamp"].max() >= start:
            continue
        extra = validation_phase(dataset, earlier, threshold)
        if len(extra.users):
            phases.append(extra)
    return phases


def _pooled_ndcg(model_params: dict[str, Any], phases: list[Phase], k: int) -> tuple[float, list]:
    """Return NDCG averaged over every user in the pooled phases, and each phase's mean."""
    scores = [
        evaluate_ranking(phase.fit(CognitiveRecommender(**model_params)), phase, k).per_user["ndcg"]
        for phase in phases
    ]
    return float(pd.concat(scores).mean()), [float(score.mean()) for score in scores]


def _search_model_c(
    config: dict[str, Any], phase: Phase, phases: list[Phase] | None = None
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Random search over Model C's hyperparameters, on validation only.

    Trials are ranked by the objective. The selected trial is the best one that passes two
    checks on the main validation phase:

    - noise retention of at least `min_noise_retention`, so a setting that only wins by reacting
      to every rating is not chosen;
    - attention that picks the newest memory at most `max_newest_attention_pct` of the time, so
      attention stays associative and its explanations can name the memory that mattered,
      instead of collapsing into "most recent first".
    """
    search = config["search"]
    k = config["evaluation"]["k"]
    threshold = config["evaluation"]["positive_threshold"]
    phases = phases or [phase]
    rows = []
    for trial in _sample_trials(search):
        params = {
            **search.get("fixed", {}),
            **trial,
            "positive_threshold": threshold,
            "exploration_beta": 0.0,
        }
        pooled, per_phase = _pooled_ndcg(params, phases, k)
        model = phase.fit(CognitiveRecommender(**params))
        metrics = {
            "ndcg": pooled,
            "main_ndcg": per_phase[0],
            "pooled_users": int(sum(len(p.users) for p in phases)),
            "replay_ndcg": float(evaluate_replay(model, phase, k)["ndcg"].mean()),
        }
        rows.append({"params": params, **metrics})
    if not rows:
        raise ValueError(f"No eligible validation users for {search['objective']}.")
    table = pd.DataFrame(rows).sort_values(search["objective"], ascending=False, kind="stable")
    table["noise_retention_5_pct"] = np.nan
    table["newest_attention_pct"] = np.nan
    floor = search.get("min_noise_retention")
    ceiling = search.get("max_newest_attention_pct")
    best_params = table["params"].iloc[0]
    if floor is not None or ceiling is not None:
        seed = config["seeds"][0]
        for index in table.index[: search.get("robustness_candidates", 10)]:
            model = phase.fit(CognitiveRecommender(**table.at[index, "params"]))
            passes = True
            if ceiling is not None and model.use_short_term:
                newest = memory_report(model, phase)["attention_on_newest_memory_pct"]
                table.at[index, "newest_attention_pct"] = newest
                passes = newest <= ceiling
            if passes and floor is not None:
                retention = evaluate_noise(model, phase, 5, k, np.random.default_rng(seed))
                table.at[index, "noise_retention_5_pct"] = retention
                passes = retention >= floor
            if passes:
                best_params = table.at[index, "params"]
                break
        else:
            print("  No checked trial passed the robustness checks; keeping the best NDCG.")
    expanded = pd.concat(
        [
            pd.json_normalize(list(table["params"])),
            table.reset_index(drop=True).drop(columns="params"),
        ],
        axis=1,
    )
    expanded["selected"] = [params == best_params for params in table["params"]]
    if not len(best_params):
        raise ValueError(f"No eligible validation users for {search['objective']}.")
    return best_params, expanded


def _select_beta(
    config: dict[str, Any],
    phase: Phase,
    model_c: dict[str, Any],
    phases: list[Phase] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Choose Model D's exploration bonus on validation.

    Weights are multiples of Model C's median candidate-score spread, so the same grid means the
    same strength whatever the embedding. Each weight is tried on all items and within the
    model's own top-N candidates. Among settings that keep NDCG within the budget, the one with
    the highest tail recall wins: the project's fairness definition needs relevant tail items to
    be found, not just shown. Coverage breaks ties, then the weakest bonus and the smallest N.
    Metrics are averaged over the pooled validation phases, weighted by their users.
    """
    selection = config["beta_selection"]
    k = config["evaluation"]["k"]
    phases = phases or [phase]
    weights = np.array([len(current.users) for current in phases], dtype=float)
    names = ("ndcg", "coverage_pct", "gini", "rank_merit_gap", "recall_tail")

    def pooled_summary(params: dict[str, Any]) -> dict[str, float]:
        per_phase = []
        for current in phases:
            model = current.fit(CognitiveRecommender(**params))
            # The order users are served in affects exposure counts, so average over seeds.
            runs = [ranking_summary(model, current, k, seed) for seed in config["seeds"]]
            per_phase.append([np.nanmean([run[name] for run in runs]) for name in names])
        values = np.average(np.nan_to_num(np.array(per_phase)), axis=0, weights=weights)
        return dict(zip(names, map(float, values), strict=True))

    if "multipliers" in selection:
        scale = candidate_score_scale(phase.fit(CognitiveRecommender(**model_c)), phase)
        betas = sorted({0.0, *(float(m) * scale for m in selection["multipliers"])})
    else:
        scale, betas = 1.0, sorted({0.0, *selection["grid"]})
    rows = []
    for top_n in selection.get("top_n", [None]):
        for beta in betas:
            if beta == 0.0 and rows and rows[0]["exploration_beta"] == 0.0:
                continue
            params = {**model_c, "exploration_beta": beta, "exploration_top_n": top_n}
            rows.append(
                {
                    "exploration_beta": beta,
                    "multiplier": beta / scale,
                    "exploration_top_n": None if beta == 0.0 else top_n,
                    **pooled_summary(params),
                }
            )
    table = pd.DataFrame(rows)
    base = table[table["exploration_beta"] == 0.0].iloc[0]
    allowed = table[table["ndcg"] >= (1.0 - selection["max_ndcg_loss"]) * base["ndcg"]]
    chosen = allowed.assign(
        top_n_order=allowed["exploration_top_n"].fillna(np.inf),
        tail=allowed["recall_tail"].round(12),
    ).sort_values(
        ["tail", "coverage_pct", "exploration_beta", "top_n_order"],
        ascending=[False, False, True, True],
    )
    best = chosen.iloc[0]
    top_n = best["exploration_top_n"]
    top_n = None if top_n is None or pd.isna(top_n) else int(top_n)
    table["selected"] = (table["exploration_beta"] == best["exploration_beta"]) & (
        table["exploration_top_n"].fillna(-1) == (-1 if top_n is None else top_n)
    )
    return {"exploration_beta": float(best["exploration_beta"]), "exploration_top_n": top_n}, table


def memory_report(model: CognitiveRecommender, phase: Phase) -> dict[str, float]:
    """Summarise whether short-term memory reaches the ranking, or sits unused."""
    rows = [
        model.memory_diagnostics(int(user), phase.excluded_items(int(user))) for user in phase.users
    ]
    rows = [row for row in rows if row is not None]
    long_term = float(np.mean([row["long_term_spread"] for row in rows]))
    short_term = float(np.mean([row["short_term_spread"] for row in rows]))
    return {
        "short_to_long_term_spread": short_term / long_term if long_term > 0 else float("nan"),
        "attention_on_newest_memory_pct": float(
            100 * np.mean([row["recency_share"] for row in rows])
        ),
    }


def tune_cognitive(
    config: dict[str, Any], dataset: Dataset, split: Split
) -> tuple[dict[str, dict[str, Any]], dict[str, pd.DataFrame]]:
    """Tune Model C, then Model D's beta on top of it. Never touches `split.test`."""
    phase = validation_phase(dataset, split, config["evaluation"]["positive_threshold"])
    phases = selection_phases(config, dataset, split, phase)
    model_c, search_table = _search_model_c(config, phase, phases)
    exploration, beta_table = _select_beta(config, phase, model_c, phases)
    params = {"model_c": model_c, "model_d": {**model_c, **exploration}}
    return params, {"search": search_table, "beta": beta_table}


def run(config: dict[str, Any] | None = None, dataset: Dataset | None = None) -> StageOutput:
    config = load_config("stage2_cognitive") if config is None else config
    context = load_context(config, dataset)
    run_dir = start_run(config, "stage2")

    print("Tuning Models C and D on validation...", flush=True)
    params, tables = tune_cognitive(config, context.dataset, context.split)
    tuned_path = save_tuned(config, "cognitive", params)
    tables["search"].to_csv(run_dir / "search.csv", index=False)
    tables["beta"].to_csv(run_dir / "beta_sweep.csv", index=False)

    phase = validation_phase(context.dataset, context.split, context.positive_threshold)
    record_cohorts(run_dir, phase)
    diagnostics = memory_report(phase.fit(CognitiveRecommender(**params["model_c"])), phase)
    with (run_dir / "memory_report.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(diagnostics, handle)

    print(f"  Model C: {params['model_c']}")
    print(
        f"  Model D: exploration_beta = {params['model_d']['exploration_beta']:.4f}, "
        f"top_n = {params['model_d'].get('exploration_top_n')}"
    )
    print(f"  written to {tuned_path}")
    print("\nDoes short-term memory reach the ranking?")
    for name, value in diagnostics.items():
        print(f"  {name}: {value:.3f}")
    print("\n=== Exploration weight on validation ===")
    print(tables["beta"].to_string(index=False, float_format="%.4f"))
    print(f"\nResults saved to {run_dir}")
    return StageOutput(run_dir, tables)


if __name__ == "__main__":
    run()
