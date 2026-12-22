# CognitiveRec

A film recommender inspired by human memory. It keeps a long-term memory of everything a person rated and a short-term memory of their latest likes, and uses attention to decide which recent film matters for each suggestion. The project asks whether this keeps recommendations accurate while making them fairer, easier to explain and more reliable.

Group E project for Human Centred Applications and Technologies, Otto von Guericke University Magdeburg. The [project report](PROJECT_REPORT.md) has the full method, results and limitations.

## Models

| Model | Description |
|---|---|
| A | Popularity |
| B1 | ItemKNN, similar films from rating patterns |
| B2 | SVD matrix factorisation |
| B3 | EASE, a linear film-to-film model and the strongest baseline |
| C | Cognitive: long-term and short-term memory, attention, and a time gate after a 30-minute break |
| D | Model C plus a bonus for rarely shown films (UCB exploration) |

Model C also has optional parts. All of them are switched off in the main results:

| Setting | What it adds | What we found |
|---|---|---|
| `use_rpe` | The original surprise gate (reward prediction error) | No gain, and it reacts to noise |
| `detect_shift` | A detector for changes of taste | Works in simulation, lowers accuracy on real ratings |
| `dislike_weight` | A memory for 1 and 2 star ratings | Reacts to a dislike at once, at a small cost in accuracy. On in the live demo |
| `link_share` | EASE's film-to-film links inside both memories | No clear gain in NDCG@10 on MovieLens 100K |
| `exact_reasons` | Names the film that added most to the score, instead of the one with the most attention | More faithful reasons, same scores |

`use_rpe` is the only one that is on by default in the Python class. The settings in `configs/` switch it off.

## Results in brief

NDCG@10 on MovieLens 100K test data. Higher is better.

| Split | What it tests | Users | ItemKNN | EASE | Model C | Model D |
|---|---|---|---|---|---|---|
| Per-user | People continuing the same sitting | 899 | 0.157 | 0.173 | **0.186** | 0.185 |
| Global | People returning, typically weeks later | 76 | 0.164 | **0.199** | 0.178 | 0.176 |

Model C is clearly ahead of EASE on the per-user split. On the global split the two cannot be told apart, because the group is small. Model D improves the fairness measures on the per-user split at no clear cost in accuracy. The report gives the intervals, the other three research questions and what did not work.

## Quick start

You need Python 3.10 or newer (we use 3.11) and [uv](https://docs.astral.sh/uv/).

```bash
make setup     # create the environment
make test      # offline tests
make stages    # all four stages on the global split
```

On Windows, or without `make`:

```powershell
uv sync --locked
uv run python -m pytest
uv run python -m cognitiverec.experiments
```

Without uv, run `pip install -e . pytest ruff nbformat`, then the commands inside the `Makefile`.

MovieLens 100K downloads to `data/` on first use. If the download fails, put `u.data` and `u.item` in `data/ml-100k/`. Every run writes to its own dated folder under `results/`, with its configuration and code version. Git ignores both folders.

## Main experiments

| Command | What it does | Time* |
|---|---|---|
| `make stage1` | Tune the baselines on validation, report on test | 30 s |
| `make stage2` | Tune Models C and D on validation | 1 min 40 s |
| `make stage3` | All four research questions for every model, on test | 45 s |
| `make stage4` | Ablations and trade-off curves | 40 s |

\* One December run on a desktop computer. Other machines may be slower.

Stages 1 and 2 write the chosen settings to `configs/tuned/`, which is in git, so stage 3 also works straight after cloning.

The same module has more options:

| Command | What it does |
|---|---|
| `uv run python -m cognitiverec.experiments --split per_user --all-questions` | The per-user split, with its own tuning. Writes its settings to `results/per_user/tuned/` |
| `uv run python -m cognitiverec.experiments --followup` | Rolling time windows, tuned again in each window |
| `uv run python -m cognitiverec.experiments --exploration-study <run folder>` | The same exploration bonus on two models. Needs a finished rolling run |
| `uv run python -m cognitiverec.experiments.paper_figures --help` | Export the report figures from finished runs |

Add `--quick` to the first three for a smoke run with a tiny search. The rolling and exploration results in the report come from the November version of Model C, so a new run will give different numbers.

## Further studies

Run the per-user command above first. These studies read the settings it writes.

| Command | Question | Time* |
|---|---|---|
| `uv run python -m cognitiverec.experiments.dislike_study` | How does each model react to a dislike? | 1 min |
| `uv run python -m cognitiverec.experiments.shift_study` | Can the model tell a new taste from noise? | 6 min |
| `uv run python -m cognitiverec.experiments.life_stage_study` | Do age and formative years matter? Add `--checks` for the robustness checks | 5 min |
| `uv run python -m cognitiverec.experiments.next_film_study` | Was the next film already in the top 10? | 30 s |
| `uv run python -m cognitiverec.experiments.links_study tune --split global` | Do film links and exact reasons improve Model C? Then run `score` with the folder it prints as `--tuned` | 12 to 35 min per split on 13 cores |
| `uv run python -m cognitiverec.experiments.second_dataset tune --split global` | Do the main findings hold on MovieLens 1M? Then run `score --split global` and `age` | Hours |

The life-stage study also needs `u.user`, which downloads on first use. It reads only the age column.

**MovieLens 1M** is used only as a check. Its files may not be redistributed, so download them from [GroupLens](https://grouplens.org/datasets/movielens/1m/) and put `ratings.dat`, `movies.dat` and `users.dat` in `data/ml-1m/`. `links_study` accepts `--data 1m` too.

## Live demo

```bash
uv run python -m cognitiverec.demo
```

Open http://127.0.0.1:8010. Pick five films, then search or browse by genre to rate any of the 1,682 films, or press "Not for me". The list updates at once, without retraining, next to what EASE would show. The "Does it work?" page replays the later ratings of random MovieLens users and counts how often their next film was already in the top 10.

The demo saves nothing. Film images load live from Wikimedia Commons when a free one exists, and the other posters are drawn. Without internet, or with `--no-images`, every poster is drawn and everything else works. Settings are in `configs/demo.yaml`.

## User study

Offline data cannot show how people react to films they would not normally see. This command starts a small local web study:

```bash
uv run python -m cognitiverec.study serve
```

Participants rate films, then see lists that mix Model C's top films with randomly drawn exploration films. Every shown film is logged with its selection probability. No data has been collected yet. [STUDY.md](STUDY.md) describes the design and what to settle before inviting anyone, such as whether the study needs ethics approval.

## Notebook

`notebooks/CognitiveRec_GroupE.ipynb` runs the stages, the rolling windows, the exploration study, the figures and an explanation demo, using the same code as the commands above. It starts in smoke mode. Set `QUICK` to `False` for full results. For Colab, put the repository in `/content/CognitivRec` and follow the setup cell. We have not yet tested it on hosted Colab.

## Where things are

| Path | Contents |
|---|---|
| `src/cognitiverec/data/` | Loading and the time-based splits |
| `src/cognitiverec/models/` | All models, behind one interface in `base.py` |
| `src/cognitiverec/evaluation/` | The shared protocol and the measures for each research question |
| `src/cognitiverec/experiments/` | The stages and studies above |
| `src/cognitiverec/demo/`, `src/cognitiverec/study/` | The live demo and the user-study app |
| `configs/` | Settings for each stage. `configs/tuned/` holds the chosen ones |
| `tests/` | Offline tests, and checks against the real data |

## Changing the code

- **Branch for each change,** and run `make lint test` before opening a pull request. CI runs the same checks.
- **Tune on validation data only.** The tests run the tuning without the test data to make sure of it.
- **Adding a model.** Implement the `Recommender` interface in `models/base.py`, register it in `models/__init__.py` and add it to the experiment that should use it. For RQ3 it also needs `attributions`, `evidence_items` and `score_without`.
- **Models never hide films a user has already rated.** The evaluation does that in one place, so every model is compared on the same candidates.
- **Keep experiment code in `src/`.** Notebook cells should only run it and show the results.
- **Real data.** `make test-network` checks the loader and that the baselines still reproduce their known numbers.
