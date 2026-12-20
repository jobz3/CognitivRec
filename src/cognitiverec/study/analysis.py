"""Analyse the study logs: how often people want the films each slot type shows.

Slot type (exploit or explore) and exploration pool (near or far) are randomised with known
probabilities, so comparing their interest rates is a randomised within-participant comparison.
Intervals resample participants, not single films, because one person's answers are correlated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cognitiverec.data import Dataset
from cognitiverec.evaluation.fairness import popularity_bands
from cognitiverec.study.storage import StudyLog

ARMS = ("exploit", "explore near", "explore far")


def load_events(log: StudyLog, dataset: Dataset) -> pd.DataFrame:
    """Join every shown film with the participant's response and its popularity band."""
    shown, responses = log.read("shown"), log.read("response")
    if shown.empty or responses.empty:
        return pd.DataFrame()
    events = shown.merge(
        responses[["participant", "round", "item", "response", "interested"]],
        on=["participant", "round", "item"],
        how="inner",
    )
    bands = popularity_bands(
        np.bincount(dataset.interactions["item"].to_numpy(), minlength=dataset.n_items)
    )
    events["band"] = np.array(["head", "mid", "tail"])[bands[events["item"].to_numpy()]]
    events["arm"] = np.where(events["slot"] == "exploit", "exploit", "explore " + events["pool"])
    return events


def _cluster_bootstrap(
    events: pd.DataFrame, column: str, rng: np.random.Generator, n_boot: int = 2000
) -> tuple[float, float, float]:
    """Mean of `column` with a 95% interval that resamples whole participants."""
    per_person = events.groupby("participant")[column].agg(["sum", "count"])
    if per_person.empty:
        return (np.nan, np.nan, np.nan)
    sums, counts = per_person["sum"].to_numpy(float), per_person["count"].to_numpy(float)
    draws = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    rates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def interest_by_arm(events: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Interest rate (liked or want to watch) for each arm, overall and by popularity band."""
    rng = np.random.default_rng(seed)
    rows = []
    for arm in ARMS:
        subset = events[events["arm"] == arm]
        for band in ("all", "head", "mid", "tail"):
            part = subset if band == "all" else subset[subset["band"] == band]
            rate, low, high = _cluster_bootstrap(
                part.assign(hit=part["interested"].astype(float)), "hit", rng
            )
            rows.append(
                {
                    "arm": arm,
                    "band": band,
                    "shown": len(part),
                    "participants": part["participant"].nunique(),
                    "interest_rate": rate,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def arm_difference(events: pd.DataFrame, arm: str, baseline: str, seed: int = 0) -> dict:
    """Paired difference in interest rate between two arms, resampling participants."""
    rng = np.random.default_rng(seed)
    table = (
        events.assign(hit=events["interested"].astype(float))
        .groupby(["participant", "arm"])["hit"]
        .agg(["sum", "count"])
        .unstack("arm")
    )
    if arm not in table["sum"] or baseline not in table["sum"]:
        return {"difference": np.nan, "ci_low": np.nan, "ci_high": np.nan, "participants": 0}
    table = table.dropna()
    s_a, n_a = table["sum"][arm].to_numpy(), table["count"][arm].to_numpy()
    s_b, n_b = table["sum"][baseline].to_numpy(), table["count"][baseline].to_numpy()
    draws = rng.integers(0, len(table), size=(2000, len(table)))
    diffs = s_a[draws].sum(1) / n_a[draws].sum(1) - s_b[draws].sum(1) / n_b[draws].sum(1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "difference": float(s_a.sum() / n_a.sum() - s_b.sum() / n_b.sum()),
        "ci_low": float(low),
        "ci_high": float(high),
        "participants": len(table),
    }


def replay_estimate(events: pd.DataFrame, chooses: pd.Series) -> dict:
    """Estimate the interest rate of an exploration policy from the logged exploration slots.

    `chooses` marks, for each logged exploration slot, whether the policy being evaluated would
    have shown exactly the logged film there. Matching slots are weighted by the inverse of the
    logged propensity (Li et al., 2011), and the self-normalised estimate is returned.
    """
    explore = events[events["slot"] == "explore"]
    match = chooses.reindex(explore.index).fillna(False).astype(bool)
    weights = 1.0 / explore["propensity"].to_numpy(float)
    hits = explore["interested"].to_numpy(float)
    matched = match.to_numpy()
    if not matched.any():
        return {"estimate": np.nan, "matched_slots": 0}
    return {
        "estimate": float((weights * hits * matched).sum() / (weights * matched).sum()),
        "matched_slots": int(matched.sum()),
    }


def summary(log: StudyLog, dataset: Dataset) -> dict[str, pd.DataFrame | dict]:
    events = load_events(log, dataset)
    if events.empty:
        return {"events": events}
    return {
        "events": events,
        "by_arm": interest_by_arm(events),
        "near_vs_exploit": arm_difference(events, "explore near", "exploit"),
        "far_vs_exploit": arm_difference(events, "explore far", "exploit"),
        "near_vs_far": arm_difference(events, "explore near", "explore far"),
        "by_position": events.groupby("position")["interested"].mean().rename("interest_rate"),
    }
