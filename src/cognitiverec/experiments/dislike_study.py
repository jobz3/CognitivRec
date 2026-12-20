"""How does each model react when a user dislikes a recommendation?

A simulated user gives 1 star to the top film on their own list, leaving out films they go on to
like. The next list is compared with the list the model would have shown had it ignored the
rating. Both lists exclude the disliked film itself, so hiding that one film earns no credit.

"Similar" means a genre overlap (Jaccard) of at least 0.5. Genres are not used by any model, so
the yardstick favours none of them. The control dislikes an unrelated film instead.

The dislike settings are chosen on per-user validation, where the cohort is large, then used on
both test splits. Run `uv run python -m cognitiverec.experiments.dislike_study`.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from cognitiverec.config import load_config
from cognitiverec.evaluation.protocol import Phase, rank_top_k, test_phase, validation_phase
from cognitiverec.evaluation.quality import ndcg_at_k
from cognitiverec.evaluation.stats import bootstrap_ci
from cognitiverec.experiments.common import (
    load_context,
    record_cohorts,
    record_models,
    standard_models,
    start_run,
)
from cognitiverec.models import EASE, CognitiveRecommender, Recommender
from cognitiverec.models.cognitive import DISLIKED_RATING

CLICKS = (1, 3)
SIMILAR = 0.5
MIN_POPULARITY = 20  # for the unrelated film, so that every model knows something about it
WEIGHTS = (0.1, 0.2, 0.4, 0.8)
MEMORY_SIZES = (3, 6, 12, 24)
MIN_NDCG_SHARE = 0.97
C = "C: Cognitive"
C_DISLIKE = "C + dislike memory"


class SignedEASE(EASE):
    """EASE with its published weights, but disliked films enter the profile as -weight.

    This is the obvious way to give EASE the same ability, so it is the fair control.
    """

    def __init__(self, dislike_weight: float, **params) -> None:
        super().__init__(**params)
        self.dislike_weight = dislike_weight

    def fit(self, history: pd.DataFrame, n_users: int, n_items: int) -> SignedEASE:
        super().fit(history, n_users, n_items)
        low = history[history["rating"] <= DISLIKED_RATING]
        self.profiles[low["user"].to_numpy(), low["item"].to_numpy()] = -self.dislike_weight
        return self

    def score(self, user: int) -> np.ndarray:
        items = np.flatnonzero(self.profiles[user])
        return self.profiles[user, items] @ self.weights[items]

    def observe(self, user: int, item: int, rating: float, timestamp: float) -> None:
        super().observe(user, item, rating, timestamp)
        if rating <= DISLIKED_RATING:
            self.profiles[user, item] = -self.dislike_weight


def genre_similarity(item_genres: np.ndarray) -> np.ndarray:
    genres = item_genres.astype(float)
    shared = genres @ genres.T
    either = genres.sum(axis=1)[:, None] + genres.sum(axis=1)[None, :] - shared
    return np.divide(shared, either, out=np.zeros_like(shared), where=either > 0)


def _user_copy(model: Recommender, user: int) -> dict:
    """Copy the one user's state that `observe` can change, so a click can be undone."""
    names = ("profiles", "user_means", "user_vecs", "u_lt", "memory", "dislikes", "alpha")
    names += ("likes", "trace")
    state = {name: copy.copy(getattr(model, name)[user]) for name in names if hasattr(model, name)}
    if hasattr(model, "seen"):
        state["seen"] = set(model.seen[user])
        state["last_time"] = model.last_time[user]
    return state


def _react(
    model: Recommender, phase: Phase, user: int, films: list[int], near: np.ndarray, hide: list[int]
) -> tuple[int, int, float]:
    """Dislike `films`, then undo it.

    Returns how many `near` films the next list holds if the model ignores the dislikes and if it
    uses them, and the change in NDCG. `hide` is left out of both lists.
    """
    state = _user_copy(model, user)
    ignoring = model.score(user).copy()
    for film in films:
        model.observe(user, film, 1.0, float(phase.history["timestamp"].max()) + 1)
    using = model.score(user).copy()
    for name, value in state.items():
        getattr(model, name)[user] = value
    excluded = np.concatenate([phase.excluded_items(user), hide]).astype(np.int64)
    ignored, after = rank_top_k(ignoring, excluded, 10), rank_top_k(using, excluded, 10)
    liked = phase.positives[user]
    change = ndcg_at_k(after, liked, 10) - ndcg_at_k(ignored, liked, 10)
    return int(near[ignored].sum()), int(near[after].sum()), change


def dislike_response(
    model: Recommender, phase: Phase, min_popularity: int = MIN_POPULARITY
) -> pd.DataFrame:
    """Return one row per user: list quality, then what one and three dislikes changed."""
    similarity = genre_similarity(phase.item_genres)
    rng = np.random.default_rng(0)
    rows = []
    for user in map(int, phase.users):
        model.set_request_time(user, phase.request_time(user))
        seen = phase.excluded_items(user)
        top = rank_top_k(model.score(user), seen, 10)
        targets = phase.streams[user]
        liked = phase.positives[user]
        disliked = set(targets.loc[targets["rating"] <= DISLIKED_RATING, "item"])
        row = {"user": user, "ndcg": ndcg_at_k(top, liked, 10)}
        if disliked:
            row["disliked_in_list_pct"] = 10 * len(disliked & set(top.tolist()))
        clicks = [int(item) for item in top if int(item) not in liked]
        for n in CLICKS:
            if len(clicks) >= n:
                films = clicks[:n]
                near = similarity[films].max(axis=0) >= SIMILAR
                result = _react(model, phase, user, films, near, films)
                row[f"ignored_{n}"], row[f"after_{n}"], row[f"ndcg_change_{n}"] = result
        if clicks:
            unrelated = (similarity[clicks[0]] == 0) & (phase.popularity >= min_popularity)
            unrelated[seen] = False
            if unrelated.any():
                film = int(rng.choice(np.flatnonzero(unrelated)))
                near = similarity[clicks[0]] >= SIMILAR
                result = _react(model, phase, user, [film], near, [clicks[0], film])
                row["ignored_control"], row["after_control"], _ = result
        rows.append(row)
    return pd.DataFrame(rows).set_index("user")


def removed_pct(table: pd.DataFrame, suffix: str) -> tuple[float, float, float]:
    """Share of similar films removed, with a 95% bootstrap interval over users."""
    ignored = table[f"ignored_{suffix}"].dropna().to_numpy()
    after = table[f"after_{suffix}"].dropna().to_numpy()
    draws = np.random.default_rng(0).integers(len(ignored), size=(2000, len(ignored)))
    samples = 100 * (1 - after[draws].sum(axis=1) / ignored[draws].sum(axis=1))
    return (100 * (1 - after.sum() / ignored.sum()), *np.percentile(samples, [2.5, 97.5]))


def summarise(name: str, table: pd.DataFrame) -> dict:
    row = {"model": name, "ndcg": table["ndcg"].mean()}
    for n in CLICKS:
        value, low, high = removed_pct(table, str(n))
        row.update({f"removed_{n}_pct": value, f"removed_{n}_low": low, f"removed_{n}_high": high})
        row[f"ndcg_change_{n}"] = table[f"ndcg_change_{n}"].mean()
    row["removed_control_pct"] = removed_pct(table, "control")[0]
    row["disliked_in_list_pct"] = table["disliked_in_list_pct"].mean()
    return row


def select_dislike_memory(params: dict, phase: Phase) -> tuple[dict, pd.DataFrame]:
    """Pick the strongest reaction to one dislike that keeps 97% of NDCG before and after it."""
    base = dislike_response(phase.fit(CognitiveRecommender(**params)), phase)["ndcg"].mean()
    rows = []
    for weight in WEIGHTS:
        for size in MEMORY_SIZES:
            setting = {"dislike_weight": weight, "dislike_memory_size": size}
            model = phase.fit(CognitiveRecommender(**params, **setting))
            rows.append({**setting, **summarise(C_DISLIKE, dislike_response(model, phase))})
    table = pd.DataFrame(rows).drop(columns="model")
    allowed = (table["ndcg"] >= MIN_NDCG_SHARE * base) & (
        table["ndcg_change_1"] >= (MIN_NDCG_SHARE - 1) * base
    )
    if not allowed.any():
        raise ValueError("No dislike setting stays within the NDCG budget.")
    best = table[allowed].sort_values("removed_1_pct", ascending=False).iloc[0]
    table["selected"] = table.index == best.name
    return {
        "dislike_weight": float(best["dislike_weight"]),
        "dislike_memory_size": int(best["dislike_memory_size"]),
    }, table


def run() -> None:
    per_user = {
        "split": {"mode": "per_user"},
        "paths": {"results": "results/per_user", "tuned": "results/per_user/tuned"},
    }
    contexts = {
        "per_user": load_context(load_config(overrides=per_user)),
        "global": load_context(load_config()),
    }
    run_dir = start_run(contexts["global"].config, "dislike_study")

    context = contexts["per_user"]
    validation = validation_phase(context.dataset, context.split, context.positive_threshold)
    tuned = {spec.name: spec for spec in standard_models(context.config)}[C].params
    setting, sweep = select_dislike_memory(tuned, validation)
    sweep.to_csv(run_dir / "validation_sweep.csv", index=False)
    print(f"Selected on per-user validation: {setting}")

    for mode, context in contexts.items():
        phase = test_phase(context.dataset, context.split, context.positive_threshold)
        specs = standard_models(context.config)[:-1]  # Model D is C plus exploration
        params = {spec.name: spec.params for spec in specs}
        models = {spec.name: spec.build() for spec in specs}
        for weight in (0.25, 1.0):
            models[f"EASE, dislikes as -{weight}"] = SignedEASE(weight, **params["B3: EASE"])
        models[C_DISLIKE] = CognitiveRecommender(**params[C], **setting)

        tables = {name: dislike_response(phase.fit(model), phase) for name, model in models.items()}
        summary = pd.DataFrame([summarise(name, table) for name, table in tables.items()])
        folder = run_dir / mode
        folder.mkdir()
        record_cohorts(folder, phase)
        record_models(folder, specs)
        summary.to_csv(folder / "summary.csv", index=False)
        pd.concat(tables, names=["model"]).to_csv(folder / "per_user.csv")
        print(f"\n=== {mode} test, {len(phase.users)} users ===")
        print(summary.to_string(index=False, float_format="%.4f"))

        rng = np.random.default_rng(0)
        pairs = []
        for baseline in models:
            for metric in ("ndcg", "disliked_in_list_pct"):
                if baseline != C_DISLIKE:
                    gap = (tables[C_DISLIKE][metric] - tables[baseline][metric]).to_numpy()
                    mean, low, high = bootstrap_ci(gap, rng)
                    pairs.append((metric, baseline, mean, low, high))
        pairs = pd.DataFrame(pairs, columns=["metric", "compared_with", "diff", "low", "high"])
        pairs.to_csv(folder / "comparisons.csv", index=False)
        print(pairs.to_string(index=False, float_format="%.4f"))
    print(f"\nResults saved to {run_dir}")


if __name__ == "__main__":
    run()
