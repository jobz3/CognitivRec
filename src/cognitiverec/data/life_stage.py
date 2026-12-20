"""User ages and film release years, loaded only by the life-stage study.

`u.user` also holds gender, occupation and postcode. Only the age column is read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cognitiverec.data.movielens import ensure_movielens_100k

COLLECTED = 1998  # ratings run from September 1997 to April 1998


def load_ages(data_dir: str | Path) -> np.ndarray:
    """Return each user's age, in the same order as `Dataset` user ids."""
    path = ensure_movielens_100k(data_dir, ("u.user",)) / "u.user"
    users = pd.read_csv(path, sep="|", header=None, usecols=[0, 1], names=["user_id", "age"])
    return users.sort_values("user_id")["age"].to_numpy(dtype=np.float64)


def load_release_years(data_dir: str | Path) -> np.ndarray:
    """Return each film's release year, in the same order as `Dataset` item ids.

    The year in the title comes first, because the release date is sometimes a re-release. A film
    with neither gets NaN.
    """
    path = ensure_movielens_100k(data_dir) / "u.item"
    items = pd.read_csv(
        path, sep="|", encoding="latin-1", header=None, usecols=[0, 1, 2]
    ).sort_values(0, kind="stable")
    in_title = items[1].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    released = pd.to_datetime(items[2], format="%d-%b-%Y").dt.year
    return in_title.fillna(released).to_numpy(dtype=np.float64)


def age_at_release(ages: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Return how old each user was when each film came out. Negative means before birth."""
    return ages[:, None] - (COLLECTED - years)[None, :]
