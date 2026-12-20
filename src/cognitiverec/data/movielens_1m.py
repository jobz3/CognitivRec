"""MovieLens 1M, used only to check the main findings on a second group of people.

These are 6,040 users who joined MovieLens in 2000, so none of them is in MovieLens 100K. Put
`ratings.dat`, `movies.dat` and `users.dat` in `data/ml-1m/`. The files may not be redistributed,
so they are not part of this repository. `users.dat` also holds gender, occupation and postcode.
Only the age band is read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cognitiverec.data.movielens import GENRES, Dataset

COLLECTED = 2000
# Ages come in bands. The middle of each band stands in for the exact age.
BAND_MIDDLE = {1: 16.0, 18: 21.0, 25: 29.5, 35: 39.5, 45: 47.0, 50: 52.5, 56: 61.0}


def _read(folder: Path, name: str, columns: list[str]) -> pd.DataFrame:
    path = folder / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Download MovieLens 1M from GroupLens first.")
    lines = path.read_text(encoding="latin-1").splitlines()
    return pd.DataFrame([line.split("::") for line in lines], columns=columns)


def load_movielens_1m(data_dir: str | Path) -> tuple[Dataset, np.ndarray, np.ndarray]:
    """Return the dataset, each user's approximate age and each film's release year.

    Films nobody rated are left out, as in MovieLens 100K. Ratings are shuffled once, so that
    the order of ratings with the same timestamp carries no information.
    """
    folder = Path(data_dir) / "ml-1m"
    ratings = _read(folder, "ratings.dat", ["user", "item", "rating", "timestamp"]).astype(int)
    ratings = ratings.sample(frac=1.0, random_state=0).reset_index(drop=True)
    users = _read(folder, "users.dat", ["user", "gender", "age", "job", "zip"])[["user", "age"]]
    users = users.astype(int).sort_values("user")
    films = _read(folder, "movies.dat", ["item", "title", "genres"])
    films["item"] = films["item"].astype(int)
    films = films[films["item"].isin(ratings["item"])].sort_values("item").reset_index(drop=True)

    genres = np.zeros((len(films), len(GENRES)), dtype=np.int8)
    for row, names in enumerate(films["genres"].str.replace("Children's", "Children").str.split("|")):
        genres[row, [GENRES.index(name) for name in names]] = 1
    interactions = pd.DataFrame(
        {
            "user": np.searchsorted(users["user"], ratings["user"]),
            "item": np.searchsorted(films["item"], ratings["item"]),
            "rating": ratings["rating"].to_numpy(dtype=np.float64),
            "timestamp": ratings["timestamp"].to_numpy(dtype=np.int64),
        }
    )
    dataset = Dataset(
        interactions, genres, tuple(films["title"]), GENRES, n_users=len(users), n_items=len(films)
    )
    years = films["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    return dataset, users["age"].map(BAND_MIDDLE).to_numpy(), years.to_numpy()
