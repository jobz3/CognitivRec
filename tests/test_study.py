"""The user-study tool: logged exploration policy, session flow, storage, analysis and server."""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from cognitiverec.study.analysis import arm_difference, interest_by_arm, replay_estimate, summary
from cognitiverec.study.server import StudyApp, make_handler
from cognitiverec.study.session import RESPONSES, StudyConfig, StudySession, build_list
from cognitiverec.study.storage import StudyLog

PARAMS = {"n_factors": 4, "memory_size": 4, "embedding": "pure", "use_rpe": False}
CONFIG = StudyConfig(
    list_length=6,
    exploration_slots=2,
    near_pool_size=5,
    rounds=2,
    onboarding_size=12,
    min_onboarding_ratings=3,
    min_item_ratings=1,
)


def test_logged_list_keeps_the_model_order_and_records_propensities():
    scores = np.linspace(1.0, 0.0, 30)
    eligible = np.ones(30, dtype=bool)
    eligible[[0, 5]] = False
    config = StudyConfig(list_length=10, exploration_slots=4, near_pool_size=8)
    slots = build_list(scores, eligible, config, np.random.default_rng(0))
    items = [slot["item"] for slot in slots]
    assert len(slots) == 10 and len(set(items)) == 10
    assert not {0, 5} & set(items)
    exploit = [slot for slot in slots if slot["slot"] == "exploit"]
    assert [slot["model_rank"] for slot in exploit] == list(range(6))
    for slot in slots:
        if slot["slot"] == "explore":
            assert slot["model_rank"] >= 6
            assert 0 < slot["propensity"] <= 0.5
            if slot["pool"] == "near":
                assert slot["model_rank"] < 6 + 8


def test_first_exploration_draw_has_the_exact_logged_probability():
    scores = np.linspace(1.0, 0.0, 20)
    config = StudyConfig(list_length=3, exploration_slots=1, near_pool_size=4, near_probability=0.5)
    slots = build_list(scores, np.ones(20, dtype=bool), config, np.random.default_rng(1))
    explore = next(slot for slot in slots if slot["slot"] == "explore")
    pool_size = 4 if explore["pool"] == "near" else 20 - 2 - 4
    assert explore["propensity"] == pytest.approx(0.5 / pool_size)


def run_session(dataset, log, answer="want_to_watch"):
    session = StudySession("P1", dataset, PARAMS, CONFIG, seed=3, log=log, clock=lambda: 5_000.0)
    with pytest.raises(ValueError, match="at least"):
        session.submit_onboarding({session.onboarding[0]: 5})
    session.submit_onboarding({item: 4 for item in session.onboarding[:5]})
    rounds = []
    while not session.finished:
        films = session.next_round()
        if not films:
            break
        rounds.append(films)
        with pytest.raises(ValueError, match="every film"):
            session.submit_feedback({films[0]["item"]: answer})
        session.submit_feedback({film["item"]: answer for film in films})
    return session, rounds


def test_session_runs_every_round_and_never_repeats_a_film(dataset, tmp_path):
    log = StudyLog(tmp_path)
    session, rounds = run_session(dataset, log)
    assert len(rounds) == CONFIG.rounds
    shown = [film["item"] for films in rounds for film in films]
    assert len(shown) == len(set(shown))
    assert not set(shown) & set(session.onboarding)
    assert len(log.read("shown")) == len(shown) == len(log.read("response"))


def test_feedback_reaches_the_model(dataset, tmp_path):
    session = StudySession("P2", dataset, PARAMS, CONFIG, seed=4, log=StudyLog(tmp_path))
    session.submit_onboarding({item: 5 for item in session.onboarding[:4]})
    films = session.next_round()
    before = session.model.memory[session.user].copy()
    session.submit_feedback({film["item"]: "watched_liked" for film in films})
    assert session.model.memory[session.user] != before


def test_participants_can_be_deleted(dataset, tmp_path):
    log = StudyLog(tmp_path)
    run_session(dataset, log)
    assert log.delete_participant("P1") > 0
    assert log.read("shown").empty or "P1" not in set(log.read("shown")["participant"])


def synthetic_events(n_people=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for person in range(n_people):
        for position in range(10):
            arm = rng.choice(["exploit", "explore near", "explore far"], p=[0.6, 0.2, 0.2])
            rate = {"exploit": 0.6, "explore near": 0.4, "explore far": 0.1}[arm]
            rows.append(
                {
                    "participant": f"P{person}",
                    "arm": arm,
                    "position": position,
                    "slot": "exploit" if arm == "exploit" else "explore",
                    "pool": arm.split()[-1] if arm != "exploit" else "model",
                    "propensity": 1.0 if arm == "exploit" else 0.02,
                    "band": rng.choice(["head", "mid", "tail"]),
                    "interested": rng.random() < rate,
                }
            )
    return pd.DataFrame(rows)


def test_analysis_recovers_the_arms_ordering():
    events = synthetic_events()
    table = interest_by_arm(events).set_index(["arm", "band"])
    assert (
        table.loc[("exploit", "all"), "interest_rate"]
        > table.loc[("explore far", "all"), "interest_rate"]
    )
    diff = arm_difference(events, "explore near", "explore far")
    assert diff["difference"] > 0 and diff["ci_low"] <= diff["difference"] <= diff["ci_high"]


def test_replay_estimate_uses_only_matching_exploration_slots():
    events = synthetic_events()
    near = events["arm"] == "explore near"
    estimate = replay_estimate(events, near)
    explore_near = events.loc[near, "interested"].mean()
    assert estimate["matched_slots"] == int(near.sum())
    assert estimate["estimate"] == pytest.approx(explore_near)


def test_server_round_trip(dataset, tmp_path):
    log = StudyLog(tmp_path)
    app = StudyApp(dataset, PARAMS, CONFIG, log)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path, body):
        request = urllib.request.Request(
            base + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())

    try:
        with urllib.request.urlopen(base + "/") as response:
            assert b"Film recommendation study" in response.read()
        start = post("/api/start", {"consent": True})
        ratings = {str(film["item"]): 4 for film in start["films"][:4]}
        state = post("/api/onboarding", {"participant": start["participant"], "ratings": ratings})
        while not state["done"]:
            answers = {str(film["item"]): "not_interested" for film in state["films"]}
            state = post(
                "/api/feedback", {"participant": start["participant"], "responses": answers}
            )
        assert state["participant"] == start["participant"]
        result = summary(log, dataset)
        assert len(result["events"]) == CONFIG.rounds * CONFIG.list_length
        assert set(RESPONSES) >= set(result["events"]["response"])
    finally:
        server.shutdown()
        server.server_close()
