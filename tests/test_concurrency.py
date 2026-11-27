import os
import sys
import threading

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import service, scoring  # noqa: E402
from app.db import initialise  # noqa: E402
from app.main import create_app  # noqa: E402


# ---------------------------------------------------------------------------
# Scoring reference cross-check
# ---------------------------------------------------------------------------


def _key(o):
    return (o.team is None, o.team or "", o.points)


def score_key(match):
    """Identify which single team scored end 1 and how many points."""
    end = match.ends[0]
    assert end.is_scored
    return end.score.team, end.score.points


@pytest.mark.parametrize("seed", range(60))
def test_fast_scoring_matches_brute_force(seed):
    import random

    rng = random.Random(seed)
    nr = rng.randint(0, 4)
    ny = rng.randint(0, 4)
    if nr + ny == 0:
        return
    colors = ["red"] * nr + ["yellow"] * ny
    rng.shuffle(colors)
    n = len(colors)
    perm = list(range(n))
    rng.shuffle(perm)
    rank = {s: i for i, s in enumerate(perm)}
    edges = [
        (a, b)
        for a in range(n)
        for b in range(n)
        if a != b and rank[a] < rank[b] and rng.random() < 0.4
    ]
    reach = scoring.closure(n, edges)
    fast = sorted(scoring.possible_outcomes(colors, reach), key=_key)
    slow = scoring.brute_force_outcomes(colors, reach)
    assert fast == slow


@pytest.mark.parametrize("seed", range(3))
def test_fast_scoring_matches_brute_force_sixteen(seed):
    # Dense poset (near total order) keeps the brute-force walk tractable while
    # still exercising the full 8-per-colour size.
    import random

    rng = random.Random(1000 + seed)
    colors = ["red"] * 8 + ["yellow"] * 8
    rng.shuffle(colors)
    n = 16
    perm = list(range(n))
    rng.shuffle(perm)
    rank = {s: i for i, s in enumerate(perm)}
    edges = [
        (a, b)
        for a in range(n)
        for b in range(n)
        if a != b and rank[a] < rank[b] and rng.random() < 0.9
    ]
    reach = scoring.closure(n, edges)
    assert sorted(scoring.possible_outcomes(colors, reach), key=_key) == (
        scoring.brute_force_outcomes(colors, reach)
    )


# ---------------------------------------------------------------------------
# Concurrency: opening the next end racing a correction
# ---------------------------------------------------------------------------


def _interleaved(tmp_path, correction_targets_end_one: bool):
    """Run open-next and a correction concurrently and check a serial ordering.

    Whichever order wins, the final state must be one of:
      * correction committed first, then open (open must be refused if the
        corrected end no longer implies a unique hammer), or
      * open committed first, then the correction is refused if it breaks the
        opened hammer.
    In all cases the persisted state must be internally consistent.
    """
    db = str(tmp_path / "race.db")
    initialise(db)
    app = create_app(db)
    match_id = service.create_match(db, "red").id
    r1 = service.add_stone(db, match_id, 1, "red").stones[0].id
    y1 = service.add_stone(db, match_id, 1, "yellow").stones[1].id
    service.add_comparison(db, match_id, 1, r1, y1)  # red 1 -> hammer yellow

    barrier = threading.Barrier(2)
    results: dict[str, str] = {}

    def do_open():
        barrier.wait()
        try:
            service.open_next_end(db, match_id, 1)
            results["open"] = "ok"
        except service.Conflict:
            results["open"] = "conflict"

    def do_correct():
        barrier.wait()
        # Flip the measurement so red would NOT score -> would imply red hammer.
        try:
            service.replace_measurements(db, match_id, 1, [(y1, r1)])
            results["correct"] = "ok"
        except service.Conflict:
            results["correct"] = "conflict"

    t1 = threading.Thread(target=do_open)
    t2 = threading.Thread(target=do_correct)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    match = service.get_match(db, match_id)
    end1 = match.ends[0]

    # Whatever interleaving happened, the committed state must be a consistent
    # serial order:
    #  * end 1 must store one of the two measurement sets, never a mix;
    #  * if end 2 is open, end 1 must still uniquely imply its hammer;
    #  * totals must match the end-1 outcome actually stored.
    stored = {(c.closer_id, c.farther_id) for c in end1.comparisons}
    assert stored in ({(r1, y1)}, {(y1, r1)})

    expected_hammer = "yellow" if (r1, y1) in stored else "red"
    if len(match.ends) == 2:
        assert match.ends[1].hammer == expected_hammer
        assert end1.next_hammers == [expected_hammer]
        assert results["open"] == "ok"
    else:
        assert results["open"] == "conflict"
        # The correction may or may not have landed; both are serial outcomes.
        assert results["correct"] in ("ok", "conflict")

    if (r1, y1) in stored:
        assert score_key(match) == ("red", 1)
    else:
        assert score_key(match) == ("yellow", 1)

    assert results["open"] in ("ok", "conflict")
    assert results["correct"] in ("ok", "conflict")


def test_race_open_vs_correction(tmp_path):
    for _ in range(5):
        _interleaved(tmp_path, False)


def test_race_open_vs_preserving_correction(tmp_path):
    """A hammer-preserving correction racing an open: both must commit.

    Whichever serial order wins, each request is still valid at commit time
    (the correction keeps the uniquely implied hammer), so both succeed and
    the final state reflects both.
    """
    db = str(tmp_path / "race_keep.db")
    initialise(db)
    for _ in range(5):
        match_id = service.create_match(db, "red").id
        r1 = service.add_stone(db, match_id, 1, "red").stones[0].id
        r2 = service.add_stone(db, match_id, 1, "red").stones[1].id
        y1 = service.add_stone(db, match_id, 1, "yellow").stones[2].id
        service.add_comparison(db, match_id, 1, r1, y1)  # red 1 or 2 -> yellow

        barrier = threading.Barrier(2)
        results: dict[str, str] = {}

        def do_open():
            barrier.wait()
            try:
                service.open_next_end(db, match_id, 1)
                results["open"] = "ok"
            except service.Conflict:
                results["open"] = "conflict"

        def do_correct():
            barrier.wait()
            # Pin red 2: red still scores, so the hammer stays yellow.
            try:
                service.replace_measurements(
                    db, match_id, 1, [(r1, y1), (r2, y1), (r1, r2)]
                )
                results["correct"] = "ok"
            except service.Conflict:
                results["correct"] = "conflict"

        t1 = threading.Thread(target=do_open)
        t2 = threading.Thread(target=do_correct)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert results == {"open": "ok", "correct": "ok"}
        match = service.get_match(db, match_id)
        assert len(match.ends) == 2
        assert match.ends[1].hammer == "yellow"
        stored = {(c.closer_id, c.farther_id) for c in match.ends[0].comparisons}
        assert stored == {(r1, y1), (r2, y1), (r1, r2)}
        assert match.ends[0].score == scoring.Outcome("red", 2)
        assert match.total_red == 2


def test_same_sheet_interleaved_soak(tmp_path):
    """Round after round of racing open/correction on one sheet stays serial."""
    db = str(tmp_path / "soak.db")
    initialise(db)
    match_id = service.create_match(db, "red").id

    for end_no in range(1, 6):
        r1 = service.add_stone(db, match_id, end_no, "red").stones[0].id
        y1 = service.add_stone(db, match_id, end_no, "yellow").stones[1].id
        service.add_comparison(db, match_id, end_no, r1, y1)  # red 1

        barrier = threading.Barrier(2)
        outcomes: dict[str, str] = {}

        def do_open(n=end_no):
            barrier.wait()
            try:
                service.open_next_end(db, match_id, n)
                outcomes["open"] = "ok"
            except service.Conflict:
                outcomes["open"] = "conflict"

        def do_correct(n=end_no, r=r1, y=y1):
            barrier.wait()
            # Flip the measurement; whether this is refused depends on whether
            # the open committed first.
            try:
                service.replace_measurements(db, match_id, n, [(y, r)])
                outcomes["correct"] = "ok"
            except service.Conflict:
                outcomes["correct"] = "conflict"

        t1 = threading.Thread(target=do_open)
        t2 = threading.Thread(target=do_correct)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert outcomes["open"] == "ok"  # a single comparison always implies one hammer
        match = service.get_match(db, match_id)
        end = match.ends[end_no - 1]
        stored = {(c.closer_id, c.farther_id) for c in end.comparisons}
        assert stored in ({(r1, y1)}, {(y1, r1)})
        if outcomes["correct"] == "conflict":
            # The refused correction changed nothing: original measurement,
            # score and the recorded hammer all stand.
            assert stored == {(r1, y1)}
        implied = "yellow" if (r1, y1) in stored else "red"
        assert end.next_hammers == [implied]
        assert match.ends[end_no].hammer == implied  # opened end agrees

    # Global invariant after all rounds: every opened hammer is still the one
    # uniquely implied by the predecessor's committed measurements.
    match = service.get_match(db, match_id)
    assert len(match.ends) == 6
    for prev, nxt in zip(match.ends, match.ends[1:]):
        assert prev.next_hammers == [nxt.hammer]


# ---------------------------------------------------------------------------
# Cross-sheet: two matches sharing the service never block each other
# ---------------------------------------------------------------------------


def _play_sheet(db, match_id, ends):
    """Play ``ends`` ends on one sheet, correcting each after the next opens."""
    for end_no in range(1, ends + 1):
        r1 = service.add_stone(db, match_id, end_no, "red").stones[-1].id
        y1 = service.add_stone(db, match_id, end_no, "yellow").stones[-1].id
        service.add_comparison(db, match_id, end_no, r1, y1)  # red 1
        nxt = service.open_next_end(db, match_id, end_no)
        assert nxt.hammer == "yellow"  # red scored -> yellow holds the hammer
        # Hammer-preserving correction must succeed with end n+1 already open.
        service.replace_measurements(db, match_id, end_no, [(r1, y1)])
        # A correction that would flip the opened hammer must be refused and
        # must leave the stored measurements, score and hammer untouched.
        try:
            service.replace_measurements(db, match_id, end_no, [(y1, r1)])
        except service.Conflict:
            pass
        else:  # pragma: no cover - the guard must hold
            raise AssertionError("hammer-breaking correction was not refused")
        end = service.get_end(db, match_id, end_no)
        assert [(c.closer_id, c.farther_id) for c in end.comparisons] == [(r1, y1)]
        assert end.score == scoring.Outcome("red", 1)


def _assert_sheet_consistent(db, match_id, ends_played):
    match = service.get_match(db, match_id)
    assert len(match.ends) == ends_played + 1
    for prev, nxt in zip(match.ends, match.ends[1:]):
        assert prev.next_hammers == [nxt.hammer]
    assert match.total_red == ends_played
    assert match.total_yellow == 0


def test_cross_sheet_scoring(tmp_path):
    """Two sheets play full matches concurrently; neither ever blocks the other."""
    db = str(tmp_path / "cross.db")
    initialise(db)
    sheet_a = service.create_match(db, "red").id
    sheet_b = service.create_match(db, "yellow").id

    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def play(match_id):
        barrier.wait()
        try:
            _play_sheet(db, match_id, ends=6)
        except BaseException as exc:  # noqa: BLE001 - collected and re-raised
            errors.append(exc)

    threads = [
        threading.Thread(target=play, args=(sheet_a,)),
        threading.Thread(target=play, args=(sheet_b,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    _assert_sheet_consistent(db, sheet_a, 6)
    _assert_sheet_consistent(db, sheet_b, 6)


def test_scoped_queries_do_not_scan_whole_match(tmp_path, monkeypatch):
    """Correction and open-next do constant work however long the match is.

    Both entries must read stones/measurements of the current end only and
    probe the successor end for existence and its recorded hammer, so the
    writer-lock window stays small for the other sheet.
    """
    from app import db as dbmod

    def statements_for(played_ends):
        db = str(tmp_path / f"scope{played_ends}.db")
        initialise(db)
        match_id = service.create_match(db, "red").id
        last = played_ends + 1
        for end_no in range(1, last):
            r = service.add_stone(db, match_id, end_no, "red").stones[-1].id
            y = service.add_stone(db, match_id, end_no, "yellow").stones[-1].id
            service.add_comparison(db, match_id, end_no, r, y)
            service.open_next_end(db, match_id, end_no)
        r = service.add_stone(db, match_id, last, "red").stones[-1].id
        y = service.add_stone(db, match_id, last, "yellow").stones[-1].id
        service.add_comparison(db, match_id, last, r, y)

        counts = {"n": 0}
        real_connect = dbmod._connect

        def counting_connect(path):
            conn = real_connect(path)
            conn.set_trace_callback(
                lambda _statement: counts.__setitem__("n", counts["n"] + 1)
            )
            return conn

        monkeypatch.setattr(dbmod, "_connect", counting_connect)
        service.replace_measurements(db, match_id, last, [(r, y)])
        service.open_next_end(db, match_id, last)
        monkeypatch.undo()
        return counts["n"]

    short_match = statements_for(2)
    long_match = statements_for(8)
    assert short_match == long_match


def test_http_cross_sheet_scoring(tmp_path):
    """Sheet A corrects in a loop while sheet B registers, measures and opens."""
    db = str(tmp_path / "cross_http.db")
    app = create_app(db)
    with TestClient(app) as client:
        ma = client.post("/matches", json={"first_hammer": "red"}).json()["id"]
        mb = client.post("/matches", json={"first_hammer": "yellow"}).json()["id"]

        # Sheet A: play end 1 and open end 2, then keep correcting end 1.
        r1 = client.post(
            f"/matches/{ma}/ends/1/stones", json={"color": "red"}
        ).json()["stones"][0]["id"]
        y1 = client.post(
            f"/matches/{ma}/ends/1/stones", json={"color": "yellow"}
        ).json()["stones"][1]["id"]
        client.post(
            f"/matches/{ma}/ends/1/comparisons",
            json={"closer_id": r1, "farther_id": y1},
        )
        assert client.post(f"/matches/{ma}/ends/1/open-next").status_code == 201

        barrier = threading.Barrier(2)
        failures: list[str] = []

        def sheet_a_corrections():
            barrier.wait()
            for _ in range(30):
                keep = client.put(
                    f"/matches/{ma}/ends/1/comparisons",
                    json={"pairs": [{"closer_id": r1, "farther_id": y1}]},
                )
                if keep.status_code != 200:
                    failures.append(f"preserving correction -> {keep.status_code}")
                flip = client.put(
                    f"/matches/{ma}/ends/1/comparisons",
                    json={"pairs": [{"closer_id": y1, "farther_id": r1}]},
                )
                if flip.status_code != 409:
                    failures.append(f"breaking correction -> {flip.status_code}")

        def sheet_b_play():
            barrier.wait()
            for end_no in range(1, 5):
                s1 = client.post(
                    f"/matches/{mb}/ends/{end_no}/stones", json={"color": "yellow"}
                )
                s2 = client.post(
                    f"/matches/{mb}/ends/{end_no}/stones", json={"color": "red"}
                )
                if s1.status_code != 201 or s2.status_code != 201:
                    failures.append(
                        f"stones -> {s1.status_code}/{s2.status_code}"
                    )
                    return
                y = s1.json()["stones"][-1]["id"]
                r = s2.json()["stones"][-1]["id"]
                cmp_resp = client.post(
                    f"/matches/{mb}/ends/{end_no}/comparisons",
                    json={"closer_id": y, "farther_id": r},
                )
                if cmp_resp.status_code != 201:
                    failures.append(f"comparison -> {cmp_resp.status_code}")
                    return
                opened = client.post(f"/matches/{mb}/ends/{end_no}/open-next")
                if opened.status_code != 201:
                    failures.append(f"open-next -> {opened.status_code}")
                    return

        threads = [
            threading.Thread(target=sheet_a_corrections),
            threading.Thread(target=sheet_b_play),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not failures

        # Sheet A: refused corrections left everything untouched.
        state_a = client.get(f"/matches/{ma}").json()
        end1 = state_a["ends"][0]
        assert [(c["closer_id"], c["farther_id"]) for c in end1["comparisons"]] == [
            (r1, y1)
        ]
        assert end1["score"] == {"team": "red", "points": 1}
        assert state_a["ends"][1]["hammer"] == "yellow"
        assert state_a["total"] == {"red": 1, "yellow": 0}

        # Sheet B played its four ends to completion.
        state_b = client.get(f"/matches/{mb}").json()
        assert len(state_b["ends"]) == 5
        assert state_b["total"] == {"red": 0, "yellow": 4}
        for prev, nxt in zip(state_b["ends"], state_b["ends"][1:]):
            assert prev["next_hammers"] == [nxt["hammer"]]


def test_http_race_open_vs_correction(tmp_path):
    """Same race via the HTTP layer, which opens its own connections."""
    db = str(tmp_path / "race_http.db")
    app = create_app(db)
    with TestClient(app) as client:
        m = client.post("/matches", json={"first_hammer": "red"}).json()["id"]
        r1 = client.post(
            f"/matches/{m}/ends/1/stones", json={"color": "red"}
        ).json()["stones"][0]["id"]
        y1 = client.post(
            f"/matches/{m}/ends/1/stones", json={"color": "yellow"}
        ).json()["stones"][1]["id"]
        client.post(
            f"/matches/{m}/ends/1/comparisons",
            json={"closer_id": r1, "farther_id": y1},
        )

        barrier = threading.Barrier(2)
        outcomes: dict[str, int] = {}

        def do_open():
            barrier.wait()
            outcomes["open"] = client.post(
                f"/matches/{m}/ends/1/open-next"
            ).status_code

        def do_correct():
            barrier.wait()
            outcomes["correct"] = client.put(
                f"/matches/{m}/ends/1/comparisons",
                json={"pairs": [{"closer_id": y1, "farther_id": r1}]},
            ).status_code

        threads = [threading.Thread(target=do_open), threading.Thread(target=do_correct)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        match = client.get(f"/matches/{m}").json()
        stored = (match["ends"][0]["comparisons"][0]["closer_id"],
                  match["ends"][0]["comparisons"][0]["farther_id"])
        expected_hammer = "yellow" if stored == (r1, y1) else "red"
        if outcomes["open"] == 201:
            assert len(match["ends"]) == 2
            # Consistency is the invariant: the opened hammer must match what
            # end 1 actually persists.  Both calls may succeed when the
            # correction ran first (then open already saw the corrected set).
            assert match["ends"][1]["hammer"] == expected_hammer
            assert match["ends"][0]["next_hammers"] == [expected_hammer]
            if outcomes["correct"] == 200:
                assert stored == (y1, r1)  # only the flip-first order permits it
            else:
                assert outcomes["correct"] == 409
        else:
            assert outcomes["open"] == 409
            assert match["total"] in (
                {"red": 1, "yellow": 0},
                {"red": 0, "yellow": 1},
            )
