"""Can the model tell a real change of taste from random noise, and react only to the first?

Two matched tests per user, using the same injected films for every model:

- Shift: 5-star ratings for films from a genre the user rarely watches. We count how many more
  films of that genre reach the top 10 than if the model had ignored the ratings, and how much of
  NDCG@10 on the films the user already liked is kept.
- Noise: 5-star ratings for random films. We measure how much of NDCG@10 on the films the user
  really liked is kept, against a list that ignored the ratings.

No model sees genres. Three controls matter most. "Any surprise" counts surprising films without
checking that they fit together, as the old RPE gate did. "Short-term always on" simply raises the
short-term weight for everyone, and may forget as much as the detector. EASE is the strongest
baseline.

Settings are chosen on per-user validation, then used on both test splits: the largest gain after
5 ratings that keeps the old taste within 5 points of Model C, noise retention no worse than
Model C, and 97% of its NDCG when real ratings are replayed. Run
`uv run python -m cognitiverec.experiments.shift_study`.
"""

from __future__ import annotations

import copy
import itertools

import numpy as np
import pandas as pd

from cognitiverec.config import load_config
from cognitiverec.evaluation.protocol import Phase, rank_top_k, test_phase, validation_phase
from cognitiverec.evaluation.quality import ndcg_at_k
from cognitiverec.evaluation.reliability import _draw_noise, _shift_plan, evaluate_replay
from cognitiverec.evaluation.stats import bootstrap_ci
from cognitiverec.experiments.common import (
    load_context,
    record_cohorts,
    record_models,
    standard_models,
    start_run,
)
from cognitiverec.experiments.dislike_study import _user_copy
from cognitiverec.models import CognitiveRecommender, Recommender

STEPS = (1, 2, 3, 5, 10)
KNOWN = 5  # a film needs this many ratings to be injected as a shift or as known noise
FORGETTING_BUDGET = 5.0  # points of old-taste accuracy a setting may lose against Model C
MIN_REPLAY_SHARE = 0.97
GRID = {
    "shift_expected": (0.9, 0.95),
    "shift_threshold": (1.0, 1.5),
    "shift_share": (0.4, 0.5, 0.6),
}
ALWAYS_ON = (0.6, 0.65, 0.7, 0.8, 0.9)
C = "C: Cognitive"
C_SHIFT = "C + shift detector"
C_ON = "C, short-term always on"
C_ANY = "C, any surprise"


class AnySurprise(CognitiveRecommender):
    """The detector without its coherence check: confidence grows with the count of surprises."""

    def shift_confidence(self, user: int, memory: list[int]) -> tuple[float, list[int]]:
        _, fresh = super().shift_confidence(user, memory)
        if len(fresh) < 2 or self._after_break(user):
            return 0.0, fresh
        return min(1.0, (len(fresh) - 1) / 4), fresh


def _draw_known(phase: Phase, user: int, rng: np.random.Generator) -> np.ndarray:
    used = np.concatenate([phase.excluded_items(user), phase.streams[user]["item"].to_numpy()])
    return rng.choice(np.setdiff1d(np.flatnonzero(phase.popularity >= KNOWN), used), 5, False)


def _alarm(model: Recommender, user: int) -> float:
    """Return 1 if the model is at least half sure that this user's taste changed, else 0."""
    if not isinstance(model, CognitiveRecommender):
        return np.nan
    return float(model.shift_confidence(user, model.memory[user])[0] >= 0.5)


def react(model: Recommender, phase: Phase, seeds: tuple[int, ...]) -> pd.DataFrame:
    """Return one row per user with the effect of each kind of injected rating, over seeds."""
    now = float(phase.history["timestamp"].max()) + 1
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for user in map(int, phase.users):
            seen, liked = phase.excluded_items(user), phase.positives[user]
            plan = _shift_plan(phase, user, STEPS[-1], 10, KNOWN, rng)
            injected = {
                "noise": _draw_noise(phase, user, 5, rng),
                "known_noise": _draw_known(phase, user, rng),
            }
            model.request_time = {}  # every test takes place inside one sitting
            ignoring, state = model.score(user).copy(), _user_copy(model, user)
            if hasattr(model, "surprising"):
                state["surprising"] = set(model.surprising[user])
            row = {"user": user, "seed": seed}

            def undo(user=user, state=state):
                for name, value in state.items():
                    getattr(model, name)[user] = copy.copy(value)

            if plan is not None:
                genre, films = plan
                in_genre = phase.item_genres[:, genre].astype(bool)
                for step, film in enumerate(films, start=1):
                    model.observe(user, int(film), 5.0, now)
                    if step not in STEPS:
                        continue
                    hide = np.concatenate([seen, films[:step]])
                    after = rank_top_k(model.score(user), hide, 10)
                    ignored = rank_top_k(ignoring, hide, 10)
                    row[f"gain_{step}"] = float(in_genre[after].sum() - in_genre[ignored].sum())
                    row[f"old_{step}_ndcg"] = ndcg_at_k(after, liked, 10)
                    row[f"old_{step}_clean"] = ndcg_at_k(ignored, liked, 10)
                    if step == 5:
                        row["alarm_shift"] = _alarm(model, user)
                undo()
            for kind, films in injected.items():
                for film in films:
                    model.observe(user, int(film), 5.0, now)
                hide = np.concatenate([seen, films])
                row[f"{kind}_ndcg"] = ndcg_at_k(rank_top_k(model.score(user), hide, 10), liked, 10)
                row[f"{kind}_clean"] = ndcg_at_k(rank_top_k(ignoring, hide, 10), liked, 10)
                row[f"alarm_{kind}"] = _alarm(model, user)
                undo()
            own = phase.streams[user]
            own = own[own["rating"] >= phase.positive_threshold].head(5)
            if len(own) == 5:
                for item in own["item"]:
                    model.observe(user, int(item), 5.0, now)
                row["alarm_own"] = _alarm(model, user)
                undo()
            rows.append(row)
    return pd.DataFrame(rows).groupby("user").mean().drop(columns="seed")


def kept_pct(table: pd.DataFrame, kind: str) -> tuple[float, float, float]:
    """NDCG kept after the injected ratings, in percent, with a 95% bootstrap interval."""
    table = table.dropna(subset=[f"{kind}_ndcg"])
    after, clean = table[f"{kind}_ndcg"].to_numpy(), table[f"{kind}_clean"].to_numpy()
    draws = np.random.default_rng(0).integers(len(after), size=(2000, len(after)))
    samples = 100 * after[draws].sum(axis=1) / clean[draws].sum(axis=1)
    return (100 * after.sum() / clean.sum(), *np.percentile(samples, [2.5, 97.5]))


def summarise(name: str, table: pd.DataFrame, replay: pd.DataFrame) -> dict:
    row = {"model": name}
    for step in STEPS:
        row[f"gain_{step}"] = table[f"gain_{step}"].mean()
    for kind in ("old_3", "old_5", "old_10", "noise", "known_noise"):
        row[f"{kind}_kept"], row[f"{kind}_low"], row[f"{kind}_high"] = kept_pct(table, kind)
    row["replay_ndcg"] = replay["ndcg"].mean()
    row["drift_replay_ndcg"] = replay.loc[replay["observed_drift"], "ndcg"].mean()
    for kind in ("shift", "noise", "known_noise", "own"):
        row[f"alarm_{kind}_pct"] = 100 * table[f"alarm_{kind}"].mean()
    return row


def measure(name: str, model: Recommender, phase: Phase, seeds: tuple[int, ...]):
    replay = evaluate_replay(model, phase, 10, np.random.default_rng(42))
    table = react(model, phase, seeds)
    replay = replay.set_index("user")
    table["replay_ndcg"] = replay["ndcg"]
    table["drift_replay_ndcg"] = replay["ndcg"].where(replay["observed_drift"])
    return summarise(name, table, replay), table


def select(params: dict, phase: Phase) -> tuple[dict, float, pd.DataFrame]:
    """Pick the largest gain after 5 ratings within the budgets in the module docstring.

    The always-on control only has to respect the forgetting budget, which favours it.
    """

    def row(kind: str, setting: dict) -> dict:
        model = phase.fit(CognitiveRecommender(**{**params, **setting}))
        return {**setting, **measure(kind, model, phase, (0,))[0]}

    reference = row(C, {})
    rows = [
        row(C_SHIFT, {"detect_shift": True, **dict(zip(GRID, values, strict=True))})
        for values in itertools.product(*GRID.values())
    ]
    rows += [row(C_ON, {"base_alpha": alpha}) for alpha in ALWAYS_ON]
    table = pd.DataFrame([reference, *rows])
    allowed = table[table["old_5_kept"] >= reference["old_5_kept"] - FORGETTING_BUDGET]
    steady = allowed[allowed["model"] == C_ON]
    detector = allowed[
        (allowed["model"] == C_SHIFT)
        & (allowed["noise_kept"] >= reference["noise_kept"])
        & (allowed["replay_ndcg"] >= MIN_REPLAY_SHARE * reference["replay_ndcg"])
    ]
    if detector.empty or steady.empty:
        raise ValueError("No setting stays within the budgets.")
    best = detector.loc[detector["gain_5"].idxmax()]
    setting = {"detect_shift": True, **{name: float(best[name]) for name in GRID}}
    return setting, float(steady.loc[steady["gain_5"].idxmax(), "base_alpha"]), table


def run() -> None:
    per_user = {
        "split": {"mode": "per_user"},
        "paths": {"results": "results/per_user", "tuned": "results/per_user/tuned"},
    }
    contexts = {
        "per_user": load_context(load_config(overrides=per_user)),
        "global": load_context(load_config()),
    }
    run_dir = start_run(contexts["global"].config, "shift_study")

    context = contexts["per_user"]
    validation = validation_phase(context.dataset, context.split, context.positive_threshold)
    tuned = {spec.name: spec for spec in standard_models(context.config)}[C].params
    setting, alpha, sweep = select(tuned, validation)
    sweep.to_csv(run_dir / "validation_sweep.csv", index=False)
    print(f"Selected on per-user validation: {setting}, always-on weight {alpha}")

    for mode, context in contexts.items():
        phase = test_phase(context.dataset, context.split, context.positive_threshold)
        specs = standard_models(context.config)[1:-1]  # Popularity cannot react at all
        params = {spec.name: spec.params for spec in specs}[C]
        models = {spec.name: spec.build() for spec in specs}
        models[C_ON] = CognitiveRecommender(**{**params, "base_alpha": alpha})
        models[C_ANY] = AnySurprise(**params, **setting)
        models[C_SHIFT] = CognitiveRecommender(**params, **setting)

        summaries, tables = [], {}
        for name, model in models.items():
            summary, tables[name] = measure(
                name, phase.fit(model), phase, tuple(context.config["seeds"])
            )
            summaries.append(summary)
        summary = pd.DataFrame(summaries)
        folder = run_dir / mode
        folder.mkdir()
        record_cohorts(folder, phase)
        record_models(folder, specs)
        summary.to_csv(folder / "summary.csv", index=False)
        pd.concat(tables, names=["model"]).to_csv(folder / "per_user.csv")

        rng = np.random.default_rng(0)
        pairs = []
        measured = ("gain_3", "gain_5", "replay_ndcg", "drift_replay_ndcg")
        for table in tables.values():
            for kind in ("old_5", "noise"):  # NDCG lost, so that models can be paired by user
                table[f"{kind}_lost"] = table[f"{kind}_clean"] - table[f"{kind}_ndcg"]
        for metric, baseline in itertools.product((*measured, "old_5_lost", "noise_lost"), models):
            if baseline != C_SHIFT:
                gap = (tables[C_SHIFT][metric] - tables[baseline][metric]).to_numpy()
                pairs.append((metric, baseline, *bootstrap_ci(gap, rng)))
        pairs = pd.DataFrame(pairs, columns=["metric", "compared_with", "diff", "low", "high"])
        pairs.to_csv(folder / "comparisons.csv", index=False)
        print(f"\n=== {mode} test, {len(phase.users)} users ===")
        print(summary.set_index("model").T.to_string(float_format="%.3f"))
        print(pairs.to_string(index=False, float_format="%.4f"))
    print(f"\nResults saved to {run_dir}")


if __name__ == "__main__":
    run()
