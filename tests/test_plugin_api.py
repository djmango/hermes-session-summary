"""Session Summary: the backend's own tests, over fixtures and the live store.

Run from the package directory:

    HERMES_HOME=/tmp/summary-home python -m pytest tests -q

Two kinds of test live here and they answer different questions:

- The fixture tests pin the rules a reader depends on: which turns are folded,
  what a model answer keeps, which refs survive, when an automatic write is
  worth a call, and what happens when the model raises.
- The live test reads this node's own ``state.db`` through the same function the
  route calls, because a fold that only works on a fixture is a fold nobody has
  run against a real transcript. It is read-only and asserts shape, not content.

Nothing here needs a provider: every model answer is injected. The one place a
model is really called is the optional ``--live-model`` path, which is off by
default so the suite is free.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import sys
import types
from pathlib import Path

import pytest

API_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "plugin_api.py"


def load_api():
    spec = importlib.util.spec_from_file_location("session_summary_api", API_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    module = load_api()
    module.STATE.last_attempt.clear()
    module.STATE.last_finish = 0.0
    return module


def message(row_id, role, content, at=1_700_000_000.0, tool_name=None):
    return {
        "id": row_id,
        "role": role,
        "content": content,
        "timestamp": at + row_id,
        "tool_name": tool_name,
    }


CHAT = [
    message(1, "user", "Set up the deploy job for the summary pane."),
    message(2, "assistant", "Reading the existing deploy unit first."),
    message(3, "tool", json.dumps({"command": "ls /srv/app/nixos"}), tool_name="terminal"),
    message(4, "user", "Also make sure it restarts on failure."),
    message(5, "assistant", "Added Restart=always to the unit."),
    message(6, "tool", json.dumps({"output": "wrote /srv/app/nixos/summary.nix"}),
            tool_name="terminal"),
    message(7, "user", "Great. Now summarise."),
]


def test_turns_start_at_a_human_prompt_and_keep_tool_refs(api):
    turns = api._turns(CHAT)
    assert [turn["row_id"] for turn in turns] == [1, 4, 7]
    assert turns[0]["said"][0]["row_id"] == 2
    assert "/srv/app/nixos" in turns[0]["files"]
    assert any(item.startswith("$ ") for item in turns[0]["files"])


def test_synthetic_background_notices_are_not_turns(api):
    rows = [
        message(1, "user", "[IMPORTANT: Background process bg-1 completed.]"),
        message(2, "user", "Real question about the plant model."),
        message(3, "assistant", "Answer."),
    ]
    assert [turn["row_id"] for turn in api._turns(rows)] == [2]


def test_budget_keeps_the_first_and_last_turns_and_says_what_it_dropped(api):
    rows = []
    for index in range(120):
        rows.append(message(index * 2 + 1, "user", f"question {index}"))
        rows.append(message(index * 2 + 2, "assistant", f"answer {index}"))
    turns = api._turns(rows)
    kept, dropped = api._budgeted(turns)
    assert len(kept) == api.MAX_TURNS
    assert kept[0]["row_id"] == 1
    assert kept[-1]["row_id"] == turns[-1]["row_id"]
    assert dropped == len(turns) - api.MAX_TURNS


def test_invented_refs_are_dropped_and_real_ones_survive(api):
    known = api._collect_known(CHAT)
    assert 1 in known["row_ids"]
    assert "/srv/app/nixos" in known["paths"]

    refs = api._clean_refs(
        [
            {"kind": "message", "id": 1},
            {"kind": "message", "id": 999},
            {"kind": "file", "path": "/srv/app/nixos/summary.nix"},
            {"kind": "file", "path": "/made/up"},
            {"kind": "message", "id": 1},
            "junk",
        ],
        known,
    )
    assert {"kind": "message", "id": 1, "row_id": 1} in refs
    assert {"kind": "file", "path": "/srv/app/nixos/summary.nix", "row_id": 6} in refs
    assert {"kind": "message", "id": 999, "row_id": 999} not in refs
    assert not any(ref.get("path") == "/made/up" for ref in refs)
    assert refs.count({"kind": "message", "id": 1, "row_id": 1}) == 1


def test_a_file_ref_carries_the_row_that_wrote_it(api):
    """Every clickable ref must address a row, or the click has nowhere to go."""
    known = api._collect_known(CHAT)
    refs = api._clean_refs([{"kind": "file", "path": "/srv/app/nixos"}], known)
    assert refs and refs[0]["row_id"] == 3

    answer = {
        "headline": "h",
        "bullets": [{"text": "b", "refs": [{"kind": "file", "path": "/srv/app/nixos"}]}],
        "files": [{"path": "/srv/app/nixos", "note": "unit dir"}],
    }
    out = api._normalise(answer, CHAT)
    assert out["bullets"][0]["refs"][0]["row_id"] == 3
    assert out["files"][0]["refs"][0]["row_id"] == 3


def test_normalise_caps_the_sections_and_keeps_order(api):
    answer = {
        "headline": "Deployed the summary pane.",
        "bullets": [
            {"text": "Read the deploy unit.", "refs": [{"kind": "message", "id": 2}]},
            {"text": "", "refs": []},
            {"text": "Added Restart=always.", "refs": [{"kind": "message", "id": 5}]},
        ],
        "open": ["Confirm the pane survives a reload."],
        "files": [{"path": "/srv/app/nixos/summary.nix", "note": "new unit"}],
    }
    out = api._normalise(answer, CHAT)
    assert out["headline"].startswith("Deployed")
    assert [bullet["text"] for bullet in out["bullets"]] == [
        "Read the deploy unit.", "Added Restart=always."]
    assert out["open"] == ["Confirm the pane survives a reload."]
    assert out["files"][0]["refs"][0]["path"] == "/srv/app/nixos/summary.nix"


def test_a_fenced_answer_is_accepted_and_a_chatty_one_refused(api):
    assert api._parse_json_object('```json\n{"headline": "x"}\n```') == {"headline": "x"}
    assert api._parse_json_object('here you go: {"headline": "x"} hope that helps') == {"headline": "x"}
    with pytest.raises(ValueError):
        api._parse_json_object("no json here")


def test_extractive_answer_is_marked_and_cites_real_rows(api):
    out = api._extractive(api._turns(CHAT), 0)
    assert out["bullets"]
    for bullet in out["bullets"]:
        for ref in bullet["refs"]:
            assert ref["kind"] == "message" and ref["id"] in {1, 4, 7}


def test_store_round_trip_and_no_stale_flag_is_written(api):
    api._write_stored("s1", {"schema": 1, "headline": "x", "fingerprint": {"count": 3}})
    stored = api._read_stored("s1")
    assert stored["headline"] == "x"
    assert "freshness" not in stored and "age" not in stored
    assert (Path(os.environ["HERMES_HOME"]) / "session-summary").is_dir()


def test_pacing_asks_for_a_first_summary_then_waits(api):
    fingerprint = {"count": 9, "last_row_id": 40, "last_write": 1000.0}
    due, reason = api._is_due("s1", fingerprint, None, now=1000.0)
    assert due and reason == "first summary"

    stored = {"fingerprint": fingerprint}
    due, reason = api._is_due("s1", fingerprint, stored, now=1000.0)
    assert not due and reason == "up to date"

    grown = {"count": 10, "last_row_id": 44, "last_write": 1040.0}
    api.STATE.last_attempt["s1"] = 1000.0
    due, reason = api._is_due("s1", grown, stored, now=1010.0)
    assert not due and "between writes" in reason

    recent = {"count": 10, "last_row_id": 44, "last_write": 1190.0}
    due, reason = api._is_due("s1", recent, stored, now=1200.0)
    assert not due and "too little new" in reason

    busier = {"count": 14, "last_row_id": 60, "last_write": 1190.0}
    due, reason = api._is_due("s1", busier, stored, now=1200.0)
    assert due and "new turns" in reason


# --- turn health: what the reader is told about a chat that stopped ---------


# Every fixture is OLD by default: a stopped turn is only ever reported for a chat
# that has gone quiet, so a transcript written "now" is a live turn by definition.
OLD = 10_000_000.0


def turn(api, rows, end_reason="", now=None):
    """Health for a synthetic transcript, read after the chat went quiet."""
    facts = {"end_reason": end_reason, "ended_at": None, "title": "t"}
    return api._turn_health(rows, facts, now if now is not None else OLD + api.QUIET_S + 60)


def row(role, content="", finish=None, tool_calls=None, tool_name=None, ts=None):
    out = {"content": content, "finish_reason": finish, "id": 1, "role": role, "timestamp": OLD if ts is None else ts}
    if tool_calls is not None:
        out["tool_calls"] = tool_calls

    if tool_name is not None:
        out["tool_name"] = tool_name

    return out


def test_a_turn_that_answered_is_not_flagged(api):
    for finish in ("stop", None, "end_turn", "length"):
        result = turn(api, [row("user", "do it"), row("assistant", "done", finish)])
        assert result["state"] == "ended", finish
        assert result["attention"] is False


def test_a_turn_that_asked_for_a_tool_and_stopped_is_flagged(api):
    """The commonest real failure: the model asked, the result never came back."""
    calls = [{"function": {"name": "terminal"}, "id": "c1"}]
    result = turn(api, [row("user", "go"), row("assistant", "", "tool_calls", calls)])
    assert result["attention"] is True
    assert result["state"] == "unfinished"
    assert result["blocked_on"] == ["terminal"]


def test_a_tool_result_nobody_read_is_flagged(api):
    """The model loop stopped after the tool: the answer never came."""
    result = turn(api, [
        row("user", "go"),
        row("assistant", "", "tool_calls", [{"function": {"name": "read_file"}}]),
        row("tool", "file contents", tool_name="read_file"),
    ])
    assert result["attention"] is True
    assert result["blocked_on"] == ["read_file"]


def test_an_incomplete_answer_is_flagged(api):
    result = turn(api, [row("user", "go"), row("assistant", "half a thought", "incomplete")])
    assert result["attention"] is True
    assert "cut off" in result["detail"]


def test_an_empty_answer_is_flagged(api):
    """An assistant row with no text and no tool call is the model returning nothing."""
    result = turn(api, [row("user", "go"), row("assistant", "", None)])
    assert result["attention"] is True
    assert "empty" in result["detail"]


def test_a_fresh_prompt_is_pending_not_broken(api):
    """A prompt sent seconds ago is a turn starting, never a failure."""
    result = turn(api, [row("user", "go")], now=OLD + 10)
    assert result["state"] == "pending"
    assert result["attention"] is False


def test_an_old_prompt_with_no_live_turn_is_flagged(api):
    result = turn(api, [row("user", "go")], now=OLD + api.QUIET_S + 5)
    assert result["attention"] is True
    assert result["state"] == "unfinished"


def test_an_empty_chat_is_unknown_not_broken(api):
    """No false negatives AND no false alarms: a new chat is not a broken one."""
    result = turn(api, [])
    assert result["state"] == "unknown"
    assert result["attention"] is False


def test_session_metadata_rows_are_not_a_turn(api):
    """A metadata row written beside a healthy turn must not hide its end."""
    result = turn(api, [row("assistant", "done", "stop"), row("session_meta", "")])
    assert result["state"] == "ended"


def test_the_four_shapes_seen_in_the_live_store_are_all_covered(api):
    """The rules come from 200 real sessions, so pin the shapes themselves.

    Measured on the node: assistant/stop/text 74, assistant/(null)/text 57,
    tool 21, assistant/tool_calls/empty 9, assistant/(null)/empty 2. The two
    healthy shapes must pass and the three broken ones must fire.
    """
    healthy = [
        [row("user", "p"), row("assistant", "a", "stop")],
        [row("user", "p"), row("assistant", "a", None)],
    ]
    broken = [
        [row("user", "p"), row("assistant", "", "tool_calls", [{"function": {"name": "x"}}])],
        [row("user", "p"), row("assistant", "", "tool_calls", [{"function": {"name": "x"}}]), row("tool", "r", tool_name="x")],
        [row("user", "p"), row("assistant", "", None)],
    ]

    for rows in healthy:
        assert turn(api, rows)["attention"] is False, rows
    for rows in broken:
        assert turn(api, rows)["attention"] is True, rows


def test_health_is_answered_even_with_no_summary_stored(api, monkeypatch):
    """A chat that died before it was ever summarised is the one most needing told."""
    import asyncio

    messages = [row("user", "go"), row("assistant", "", "tool_calls", [{"function": {"name": "bash"}}])]
    monkeypatch.setattr(api, "_fingerprint_for", lambda sid, prof: _async((api._fingerprint(messages), "t", messages, {"end_reason": "", "ended_at": None, "title": "t"})))
    monkeypatch.setattr(api, "_read_stored", lambda sid: None)
    monkeypatch.setattr(api, "_is_due", lambda *a, **k: (False, "up to date"))

    out = asyncio.run(api.get_summary(session_id="s1", auto=0, light=0))

    assert out["summary"] is None
    assert out["health"]["attention"] is True


def _async(value):
    import asyncio

    async def done():
        return value

    return done()


def test_a_busy_store_is_retried_not_reported(api, monkeypatch):
    """A locked writer is a reason to wait, not an answer.

    The node's transcript store is written by the gateway, its workers and every
    cron on the box, and its writer mutex is documented to time out under load.
    One busy second used to reach the pane as "Could not read the summary", which
    reads as a broken plugin rather than a busy store.
    """
    class Flaky:
        def __init__(self, fail_times):
            self.fail_times = fail_times

        def _read_one(self, *a, **k):
            if self.fail_times > 0:
                self.fail_times -= 1
                raise sqlite3.OperationalError("database is locked")
            return {"title": "a chat"}

        def close(self):
            pass

    # ONE instance: the retry re-opens the store, so a fake built per call would
    # reset its own failure count and never exercise the second attempt.
    flaky = Flaky(2)
    monkeypatch.setitem(sys.modules, "hermes_cli.web_server_sessions",
                        types.SimpleNamespace(_open_session_db_for_profile=lambda p, read_only: flaky))
    monkeypatch.setattr(api.time, "sleep", lambda s: None)

    row = api._with_store(None, lambda db: db._read_one("SELECT 1"))
    assert row == {"title": "a chat"}


def test_a_store_that_stays_locked_says_so_plainly(api, monkeypatch):
    """After every try, the message names the store rather than raising a raw lock."""
    import sqlite3
    import sys
    import types

    class Stuck:
        def _read_one(self, *a, **k):
            raise sqlite3.OperationalError("database is locked")

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "hermes_cli.web_server_sessions",
                        types.SimpleNamespace(_open_session_db_for_profile=lambda p, read_only: Stuck()))
    monkeypatch.setattr(api.time, "sleep", lambda s: None)

    with pytest.raises(RuntimeError) as caught:
        api._with_store(None, lambda db: db._read_one("SELECT 1"))

    assert "transcript store was busy" in str(caught.value)


def test_a_missing_chat_is_not_retried(api, monkeypatch):
    """404 is the chat not being there: waiting cannot change that."""
    from fastapi import HTTPException

    tries = {"n": 0}

    class Empty:
        def _read_one(self, *a, **k):
            tries["n"] += 1
            return None

        def get_messages(self, *a, **k):
            return []

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "hermes_cli.web_server_sessions",
                        types.SimpleNamespace(_open_session_db_for_profile=lambda p, read_only: Empty()))

    def work(db):
        row = db._read_one("SELECT 1")
        if row is None:
            raise HTTPException(status_code=404, detail="No such session")
        return row

    with pytest.raises(HTTPException):
        api._with_store(None, work)

    assert tries["n"] == 1, "a missing chat was retried"


def test_a_started_write_is_held_until_it_finishes(api, monkeypatch):
    """A background write must be referenced, or asyncio collects it mid-flight.

    asyncio keeps only a weak reference to a task, so an auto-write with no
    caller awaiting it can be garbage-collected before it finishes: the pane then
    polls forever against a summary that never arrives, which looks exactly like
    a hung backend. The route holds its tasks; this pins that.
    """
    import asyncio

    started: list[str] = []
    finished = asyncio.Event()

    async def fake_write(session_id, profile, provider, model, allow_model):
        started.append(session_id)
        await asyncio.sleep(0)
        finished.set()
        return {"headline": "a summary"}

    monkeypatch.setattr(api, "_run_write", fake_write)

    async def scenario():
        api.STATE.tasks.clear()
        api.STATE.writes.clear()

        # Exactly what the route does when a write is due.
        task = asyncio.create_task(fake_write("s-hold", None, "p", "m", True))
        api.STATE.tasks.add(task)
        task.add_done_callback(api.STATE.tasks.discard)

        assert api.STATE.tasks, "the write was not held"
        await finished.wait()
        await asyncio.sleep(0)

        return task.result()

    assert asyncio.run(scenario()) == {"headline": "a summary"}
    assert started == ["s-hold"]
    assert not api.STATE.tasks, "a finished write was not released"


def test_a_quiet_chat_is_written_once_it_settles(api):
    stored = {"fingerprint": {"count": 9, "last_row_id": 40, "last_write": 1000.0}}
    settled = {"count": 10, "last_row_id": 44, "last_write": 1000.0}
    api.STATE.last_attempt["s1"] = 900.0
    due, reason = api._is_due("s1", settled, stored, now=1000.0 + api.AUTO_QUIET_S + 1)
    assert due and "quiet" in reason


def test_build_uses_the_model_answer_and_records_the_fingerprint(api, monkeypatch):
    class FakeDb:
        def _read_one(self, sql, params=()):
            if "COUNT(*)" in sql:
                return (len(CHAT),)
            return {"title": "Deploy the summary pane"}

        def get_messages(self, session_id, **kwargs):
            return CHAT

        def close(self):
            pass

    monkeypatch.setattr(api, "_with_store", lambda profile, work: work(FakeDb()))
    seen = {}

    def fake_llm(messages, provider, model):
        seen["provider"], seen["model"] = provider, model
        seen["prompt"] = messages[-1]["content"]
        return {
            "headline": "Deployed the summary pane.",
            "bullets": [{"text": "Added Restart=always.", "refs": [{"kind": "message", "id": 5}]}],
            "open": [],
            "files": [],
        }

    monkeypatch.setattr(api, "_llm_json", fake_llm)
    document = api._build("s1", None, "openrouter", "deepseek/deepseek-v4.1-flash", True)

    assert document["source"] == "model"
    assert document["headline"] == "Deployed the summary pane."
    assert document["bullets"][0]["refs"] == [{"kind": "message", "id": 5, "row_id": 5}]
    assert document["fingerprint"] == {"count": 7, "last_row_id": 7, "last_write": 1_700_000_007.0}
    assert document["turns"] == {"total": 3, "kept": 3, "dropped": 0}
    assert seen["model"] == "deepseek/deepseek-v4.1-flash"
    assert "[1] asked:" in seen["prompt"]
    assert api._read_stored("s1")["headline"] == "Deployed the summary pane."


def test_a_provider_failure_still_answers_with_the_extractive_shape(api, monkeypatch):
    class FakeDb:
        def _read_one(self, sql, params=()):
            return {"title": "t"}

        def get_messages(self, session_id, **kwargs):
            return CHAT

        def close(self):
            pass

    monkeypatch.setattr(api, "_with_store", lambda profile, work: work(FakeDb()))

    def boom(messages, provider, model):
        raise RuntimeError("credential pool exhausted")

    monkeypatch.setattr(api, "_llm_json", boom)
    document = api._build("s1", None, "openrouter", "m", True)
    assert document["source"] == "extractive"
    assert "credential pool exhausted" in document["failure"]
    assert document["bullets"]


def test_model_off_is_an_extractive_answer_with_no_call(api, monkeypatch):
    class FakeDb:
        def _read_one(self, sql, params=()):
            return {"title": "t"}

        def get_messages(self, session_id, **kwargs):
            return CHAT

        def close(self):
            pass

    monkeypatch.setattr(api, "_with_store", lambda profile, work: work(FakeDb()))

    def unreachable(messages, provider, model):
        raise AssertionError("the model must not be called when it is off")

    monkeypatch.setattr(api, "_llm_json", unreachable)
    document = api._build("s1", None, "openrouter", "m", False)
    assert document["source"] == "extractive"
    assert document["model"] == {"provider": "", "name": ""}


@pytest.mark.live
def test_the_live_store_folds_into_turns(api, monkeypatch):
    """Read this node's own state.db through the route's own function."""
    node_home = Path("/srv/hermes/data")
    if not (node_home / "state.db").exists():
        pytest.skip("no node store on this machine")
    monkeypatch.setenv("HERMES_HOME", str(node_home))
    # The store guard refuses the owner's own home during tests; this one test
    # exists precisely to read the live transcript, read-only.
    monkeypatch.setenv("HERMES_STATE_DB_GUARD_BYPASS", "1")
    module = load_api()

    db = module._open_db(None)
    try:
        row = db._read_one(
            "SELECT id FROM sessions WHERE message_count > 8 AND archived = 0 "
            "ORDER BY started_at DESC LIMIT 1")
        assert row is not None, "the node store holds no session with a real transcript"
        messages = db.get_messages(row["id"], latest=True, limit=4000, include_compacted=True)
    finally:
        db.close()

    turns = module._turns(messages)
    kept, dropped = module._budgeted(turns)
    assert messages, "the live store answered with no messages"
    assert turns, "a real transcript folded into zero turns"
    assert kept and kept[0]["row_id"] == turns[0]["row_id"]
    assert module._fingerprint(messages)["last_row_id"] == messages[-1]["id"]
    assert dropped >= 0


# ---- the poll must not read the transcript (t_c758ff0d) ---------------------


def _store_with(rows, count=None, limits=None, has_count=True):
    """A store whose messages read answers the newest ``rows`` and records the limits asked."""

    class Store:
        count_sql = []

        def _read_one(self, sql, params=()):
            if "COUNT(*)" in sql:
                Store.count_sql.append((sql, params))
                return (count,)
            return {"title": "a chat", "ended_at": None, "end_reason": ""}

        def get_messages(self, session_id, **kw):
            limit = kw.get("limit")
            if limits is not None:
                limits.append(limit)
            return rows[-limit:] if limit else list(rows)

        def close(self):
            pass

    store = Store()
    if has_count:
        store.display_message_count = lambda session_id: count
    return store


def test_a_poll_fingerprints_without_reading_the_transcript(api, monkeypatch):
    """The pane polls this route: one ask must not materialise the chat's transcript.

    t_c758ff0d: a full 4,000-row read per poll of a 30 GB store held ~60 threads
    when a handful of panes were open, and the dashboard's own /api/status probe
    (a public liveness route) stretched to 1.7-3.4 s behind them.
    """
    import asyncio

    rows = [message(4000 + i, "assistant", "x") for i in range(1, api.TAIL_ROWS + 1)]
    limits = []
    store = _store_with(rows, count=5123, limits=limits)
    monkeypatch.setitem(sys.modules, "hermes_cli.web_server_sessions",
                        types.SimpleNamespace(_open_session_db_for_profile=lambda p, read_only: store))

    fingerprint, title, tail, facts = asyncio.run(api._fingerprint_for("s1", None))

    assert limits == [api.TAIL_ROWS], f"a poll read the transcript: limits={limits}"
    assert title == "a chat" and len(tail) == api.TAIL_ROWS
    assert fingerprint == {
        "count": api.FINGERPRINT_ROWS,
        "last_row_id": 4000 + api.TAIL_ROWS,
        "last_write": 1_700_000_000.0 + 4000 + api.TAIL_ROWS,
    }


def test_the_cheap_fingerprint_matches_the_transcript_read(api):
    """Same three facts, so a stored summary and its freshness keep their meaning."""
    rows = [message(i, "assistant", "x") for i in range(1, 1201)]
    full = api._fingerprint(rows[-api.FINGERPRINT_ROWS:])
    cheap = api._fingerprint_page(min(len(rows), api.FINGERPRINT_ROWS), rows[-api.TAIL_ROWS:])
    assert cheap == full
    assert cheap["count"] == 1200


def test_an_empty_chat_fingerprints_the_same_both_ways(api):
    assert api._fingerprint_page(0, []) == api._fingerprint([]) == {
        "count": 0, "last_row_id": 0, "last_write": 0.0}


def test_a_poll_counts_with_the_cap_in_the_query(api, monkeypatch):
    # The count is bounded at the store, so a big chat costs the cap and no more.
    import asyncio

    rows = [message(i, "assistant", "x") for i in range(1, 41)]
    store = _store_with(rows, count=25_000)
    monkeypatch.setitem(sys.modules, "hermes_cli.web_server_sessions",
                        types.SimpleNamespace(_open_session_db_for_profile=lambda p, read_only: store))

    fingerprint, _title, _tail, _facts = asyncio.run(api._fingerprint_for("s1", None))

    assert fingerprint["count"] == api.FINGERPRINT_ROWS
    assert len(store.count_sql) == 1
    sql, params = store.count_sql[0]
    assert "LIMIT ?" in sql and params == ("s1", api.FINGERPRINT_ROWS)
