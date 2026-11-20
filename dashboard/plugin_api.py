"""Session Summary: the one paragraph a long chat needs before you read it.

This module is the summary itself, not a proxy. It reads this node's own
``state.db`` (never a second index), folds the chat into bounded turns, asks a
model for one structured answer, and stores the answer keyed by the transcript
revision it was written from. The desktop half draws that answer in a pane
beside the files tree and jumps the transcript to the message a bullet cites.

Why the summary lives here rather than in the app
-------------------------------------------------
The app's desktop half cannot import a database client and cannot run a model,
so both have to be on this side of ``ctx.rest``. Keeping them in one module is
also what makes the stored summary trustworthy: the same read produces the
fingerprint the freshness check compares, so a stale summary is detected by the
bytes it was made from rather than by a timestamp somebody remembered to update.

The four rules this file tries to keep
--------------------------------------
1. **A summary is never silently wrong about freshness.** Every read returns the
   transcript's own fingerprint (message count, highest row id, last write) so
   the pane can say "written from N of M messages" without asking a second route.
2. **Work is bounded and paced.** A chat is folded into at most ``MAX_TURNS``
   turns of at most ``TURN_CHARS`` characters, oldest to newest, with the first
   and last turns always kept. A very long chat summarises the shape of the work
   rather than its first 4,000 words.
3. **One model call per write, and it is optional.** No model, no key, a slow
   provider: the route still answers, with a deterministic summary built from the
   same turns, marked ``source: "extractive"`` so nobody mistakes it for prose
   the model wrote.
4. **Concurrency is per session and serialised.** Two windows on one chat, or a
   poll racing a manual redo, join the same in-flight call instead of paying for
   two; a different chat runs in parallel.

What is stored, and where
-------------------------
``$HERMES_HOME/session-summary/<sha256 of session id>.json`` - one small JSON
document per chat, written atomically. Inputs only: the model's words, the turn
boundaries, and the fingerprint they were written from. Nothing computed is
stored (no "is this stale" flag, no age, no percentages) because those change
while the file sits still.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict

router = APIRouter()

log = logging.getLogger("session-summary")

# Fold budget. A turn is one human prompt plus everything the agent did about
# it; the folding below keeps whole turns and drops the middle of very long
# ones, so a chat with 300 turns still costs one call of a fixed size.
MAX_TURNS = 60
TURN_CHARS = 1400
PROMPT_CHARS = 320
RESULT_CHARS = 240
SUMMARY_MAX_TOKENS = 1400
SUMMARY_TIMEOUT_S = 180.0

# The default model is the INSTALL'S OWN default.
#
# Empty strings, not a model name: `call_llm` reads them as None and routes through
# whatever this machine is configured to use. A plugin that hardcoded a particular
# provider would work on the machine it was written on and fail on every other
# one, and the pane's own picker still overrides this per reader.
DEFAULT_PROVIDER = ""
DEFAULT_MODEL = ""

STORE_DIRNAME = "session-summary"

# How long a chat must be SILENT before its trailing row reads as a stopped turn.
#
# This is the app's own watchdog window (`SESSION_WATCHDOG_TIMEOUT_MS`,
# store/session-states.ts): the app already calls a turn quiet after five minutes
# with nothing arriving, so the summary uses the same five minutes rather than
# inventing a second, disagreeing idea of quiet. Measured on 300 recent sessions,
# a shorter window flagged 36 chats of which most were live turns mid-tool-call
# (56 messages in the last hour, last one seconds ago). Same number, same verdict.
QUIET_S = 300.0

# How many of a chat's last rows a health-only read needs. One is enough to judge
# the end; a handful leaves room for metadata rows written beside a turn. Bounded
# so a hover costs a keyset read and never a transcript scan.
TAIL_ROWS = 8

#: The rows a stored fingerprint was built under. A poll learns the same three
#: facts from an index count plus the tail above, so nothing here reads a
#: transcript: one open pane was costing seconds of a 30 GB store per poll and
#: starving the dashboard's own /api/status probe (t_c758ff0d).
FINGERPRINT_ROWS = 4000

#: How long one poll's answer is reused and how many polls may read at once. The
#: pane polls, and a reconnect burst of open panes put ~60 threads into this read
#: of a 30 GB store, starving the dashboard's own /api/status probe (t_c758ff0d).
#: A short lease collapses duplicate polls; the gate keeps the storm off the store.
POLL_LEASE_S = 2.0
POLL_READERS = 2
_POLL_LEASE: dict[Any, tuple[float, Any]] = {}
_POLL_LOCK = threading.Lock()
_POLL_READERS_GATE = threading.Semaphore(POLL_READERS)

# Roles whose text is worth reading when summarising. Tool payloads are half of
# every transcript and mostly noise, so they are read only for the files and
# commands they touched, never sent whole.
_TEXT_ROLES = ("user", "assistant")

_SYNTHETIC = re.compile(
    r"^\s*(?:\[IMPORTANT: Background process |\[ASYNC (?:DELEGATION )?(?:BATCH )?COMPLETE\b|"
    r"A background fan-out of \d+ subagent\(s\)|A background subagent you dispatched)",
    re.IGNORECASE,
)

# What a bullet may cite: a message id, a file path, a URL, a command. The
# model is told to copy ids exactly; anything it invents is dropped on the way
# out rather than drawn as a link that goes nowhere.
_REF_KINDS = ("message", "file", "url", "command")


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------


def _store_dir() -> Path:
    home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
    path = Path(home) / STORE_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _store_path(session_id: str) -> Path:
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:40]
    return _store_dir() / f"{digest}.json"


def _read_stored(session_id: str) -> Optional[dict[str, Any]]:
    path = _store_path(session_id)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        log.warning("session-summary: unreadable stored summary at %s", path)
        return None


def _write_stored(session_id: str, document: dict[str, Any]) -> None:
    """Land one document whole: a reader never sees half a summary."""
    path = _store_path(session_id)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, path)



# ---------------------------------------------------------------------------
# how a turn ended, read from the transcript
# ---------------------------------------------------------------------------

# A turn is the unit a reader cares about: one prompt, one answer. Whether a chat
# needs attention is a question about its LAST turn, and the transcript answers it
# without asking anything live.
#
# The rules below are shaped by one asymmetry the owner named: a FALSE NEGATIVE is
# much worse than a false positive. A chat that died and says nothing leaves work
# silently unfinished; a chat flagged while it is merely slow costs a glance. So
# every rule here fires only on positive evidence in the stored rows, and the
# unknown case is reported as unknown rather than as fine.
#
# What a finished turn looks like, measured over 200 recent sessions on this node:
#
#   assistant / stop / text            74   <- the healthy end
#   assistant / (null) / text          57   <- an older writer's normal end
#   tool / (null)                       21  <- the LAST message is a tool result
#   assistant / tool_calls / empty       9  <- asked for a tool, never came back
#   assistant / (null) / empty           2  <- an empty answer
#
# The healthy ends are any assistant row that carries text and no pending tool
# call. The three failure shapes are exactly the rest, and each means the same
# thing: the model stopped mid-turn.
_HEALTHY_FINISH = ("stop", "end_turn", "length", "max_tokens", "content_filter")


def _turn_health(messages: list[dict[str, Any]], session: dict[str, Any], now: float) -> dict[str, Any]:
    """Whether the last turn ended, with the reason and the evidence.

    Returns ``state``, one of:

      ``ended``     the last assistant row answered with text and no pending call
      ``pending``   a user prompt with nothing after it yet
      ``unfinished`` positive evidence the turn stopped mid-way
      ``unknown``   too little transcript to say (an empty or brand-new chat)

    ``attention`` is true for ``unfinished`` only. ``unknown`` is deliberately not
    attention: an empty chat is not a broken one.
    """
    if not messages:
        return {"attention": False, "blocked_on": [], "detail": "no messages yet", "state": "unknown"}

    # The last row that is a turn's own content. Session metadata rows are written
    # beside a turn, not part of it.
    rows = [m for m in messages if m.get("role") in ("user", "assistant", "tool")]
    if not rows:
        return {"attention": False, "blocked_on": [], "detail": "no turns yet", "state": "unknown"}

    last = rows[-1]
    role = str(last.get("role") or "")
    finish = str(last.get("finish_reason") or "")

    # Silence is half the evidence. A dangling row on a chat that received a write
    # seconds ago is a turn in the middle of a tool call, not a stopped turn: the
    # live store has 56-messages-an-hour sessions whose last row is a tool result.
    # Only a chat that has gone QUIET with a dangling row is stopped.
    quiet_for = max(0.0, now - float(last.get("timestamp") or 0.0))
    silent = quiet_for >= QUIET_S

    def stopped(blocked_on: list[str], detail: str) -> dict[str, Any]:
        """A mid-turn stop, but only once the chat has stopped writing."""
        if not silent:
            return {
                "attention": False,
                "blocked_on": blocked_on,
                "detail": f"{detail}, but it wrote {int(quiet_for)}s ago",
                "state": "pending",
            }

        return {"attention": True, "blocked_on": blocked_on, "detail": detail, "state": "unfinished"}

    # Evidence of a turn stopping mid-way, strongest first.
    if role == "assistant" and finish == "incomplete":
        return stopped([], "the model's answer was cut off (incomplete)")

    if role == "assistant" and _pending_tool_calls(last):
        return stopped(_open_tool_names(last), "asked for a tool and never got the result back")

    if role == "tool":
        # A tool answered and the model never spoke again: the loop that should
        # have read this result stopped.
        return stopped([str(last.get("tool_name") or "a tool")],
                       "the last thing that happened was a tool result nobody read")

    if role == "user":
        # A prompt with nothing after it. Recent, it is a turn starting; old, with
        # no live turn, it is a turn that never began.
        age = max(0.0, now - float(last.get("timestamp") or 0.0))
        quiet = age >= QUIET_S and session.get("live") is not True

        return {
            "attention": quiet,
            "blocked_on": [],
            "detail": f"your last message has no answer after {int(age // 60)} min" if quiet else "waiting for the first reply",
            "state": "unfinished" if quiet else "pending",
        }

    # An assistant row: healthy only if it SAID something. An empty one is the
    # model returning nothing, which is a stopped turn however it is labelled.
    if role == "assistant":
        text = _text_of(last)
        has_call = bool(last.get("tool_calls"))

        if text and not has_call:
            return {"attention": False, "blocked_on": [], "detail": "the last turn answered", "state": "ended"}

        if not text and not has_call:
            return stopped([], "the model returned an empty answer")

        return stopped(_open_tool_names(last), "the turn stopped after asking for a tool")

    return {"attention": False, "blocked_on": [], "detail": "unrecognised last row", "state": "unknown"}


def _pending_tool_calls(message: dict[str, Any]) -> bool:
    """Whether this row asked for tools its result rows never answered."""
    return bool(message.get("tool_calls")) and message.get("finish_reason") in ("tool_calls", "incomplete", "")


def _open_tool_names(message: dict[str, Any]) -> list[str]:
    """The tool names a row asked for, for the reader to recognise."""
    names = []
    raw = message.get("tool_calls")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = []
    for call in raw or []:
        if isinstance(call, dict):
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = str(fn.get("name") or call.get("name") or "").strip()
            if name:
                names.append(name)
    return names[:4]


# ---------------------------------------------------------------------------
# reading the chat
# ---------------------------------------------------------------------------


# How long a read may wait for the store's writer, and how long between tries.
#
# The node's state.db is written by the gateway, its workers and every cron on the
# box, and its writer mutex is documented to time out under load ("database is
# locked (in-process state.db writer mutex exceeded write patience)"). A summary
# read is one SELECT over rows it does not need to be first for, so a lock blip is
# not an answer: it is a reason to wait a moment and ask again. Without this, one
# busy second surfaced in the pane as "Could not read the summary", which reads as
# a broken plugin rather than a busy store.
_LOCK_RETRY_S = (0.08, 0.2, 0.45, 0.9, 1.6)
_LOCK_MARKS = ("database is locked", "database table is locked", "busy", "mutex")


def _is_lock_error(exc: BaseException) -> bool:
    """Whether a failure is the store being busy rather than the read being wrong."""
    text = f"{type(exc).__name__}: {exc}".lower()
    if "locked" in text or "busy" in text:
        return True
    # SQLite's own codes: 5 = SQLITE_BUSY, 6 = SQLITE_LOCKED.
    for attr in ("sqlite_errorcode", "args"):
        value = getattr(exc, attr, None)
        if attr == "sqlite_errorcode" and value in (5, 6):
            return True
    return any(mark in text for mark in _LOCK_MARKS)


def _with_store(profile: Optional[str], work: Any) -> Any:
    """Run ``work(db)`` against the store, waiting out a busy writer.

    ``work`` must open nothing of its own: it is retried, so a retry has to be the
    same cheap read rather than a second half-finished attempt. A store that is
    genuinely gone (404, a bad profile) is raised at once: waiting cannot help.
    """
    from hermes_cli.web_server_sessions import _open_session_db_for_profile

    last: Optional[BaseException] = None

    for delay in (0.0, *_LOCK_RETRY_S):
        if delay:
            time.sleep(delay)
        db = None
        try:
            db = _open_session_db_for_profile(profile, read_only=True)
            return work(db)
        except Exception as exc:  # noqa: BLE001 - classified just below
            if not _is_lock_error(exc):
                raise
            last = exc
        finally:
            if db is not None:
                try:
                    db.close()
                except Exception:  # noqa: BLE001 - a close must not mask the read
                    pass

    # Every try hit the writer. Say what happened plainly instead of raising the
    # last raw lock error, which reads as a bug in this plugin.
    raise RuntimeError(f"the transcript store was busy: {last}") from last


def _open_db(profile: Optional[str]):
    """The store the app reads for this chat, opened read-only.

    Late import on purpose: this module is imported at dashboard startup, and a
    heavy import here would be paid by every plugin's routes.
    """
    from hermes_cli.web_server_sessions import _open_session_db_for_profile

    return _open_session_db_for_profile(profile, read_only=True)


def _row_field(row: Any, name: str, default: Any = None) -> Any:
    """One column out of a read row, whether it is a dict or an sqlite3.Row.

    ``_read_one`` answers with ``sqlite3.Row`` (no ``.get``), and a test fixture
    answers with a dict. Reading both the same way is cheaper than remembering
    which one a caller is handed.
    """
    if row is None:
        return default
    try:
        value = row[name]
    except (KeyError, IndexError, TypeError):
        return default
    return default if value is None else value


def _text_of(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text") or ""))
        content = " ".join(parts)
    if not isinstance(content, str):
        content = "" if content is None else str(content)
    return content.strip()


def _files_and_commands(message: dict[str, Any]) -> list[str]:
    """The file paths and commands a tool row names, for the reference list.

    Read from the payload rather than from prose, so a link's target is what the
    tool actually touched. Bounded, deduped, and only shapes we can act on.
    """
    raw = _text_of(message)
    if not raw:
        return []
    found: list[str] = []

    for match in re.finditer(r"(?<![\w/])((?:/|~/)[\w./@+-]{3,})", raw):
        found.append(match.group(1).rstrip(".,;:)\"'"))

    name = str(message.get("tool_name") or "")
    if name in ("terminal", "Bash"):
        for match in re.finditer(r'"command"\s*:\s*"((?:[^"\\]|\\.){1,200})"', raw):
            found.append("$ " + match.group(1).encode().decode("unicode_escape"))

    seen: list[str] = []
    for item in found:
        if item not in seen:
            seen.append(item)
    return seen[:24]


def _fingerprint(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """The transcript this summary is about, as facts not flags."""
    return _fingerprint_page(min(len(messages), FINGERPRINT_ROWS), messages)


def _fingerprint_page(count: int, tail: list[dict[str, Any]]) -> dict[str, Any]:
    """The same three facts from a row count and the newest rows alone.

    ``count`` is the display rows a full read would have painted, capped the way
    that read capped them; ``tail`` is a newest-first page in chronological order,
    so its last row is the newest. A poll answers from this and never materialises
    the transcript.
    """
    return {
        "count": int(count),
        "last_row_id": int(tail[-1]["id"]) if tail else 0,
        "last_write": float(tail[-1].get("timestamp") or 0.0) if tail else 0.0,
    }


def _turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold the transcript into human turns, oldest first.

    A turn starts at a user message and runs to the next one. Rows before the
    first prompt (an intro, a replayed system note) are dropped: they cite
    nothing a reader would scroll to.
    """
    turns: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role") or "")
        if role == "user" and not _SYNTHETIC.match(_text_of(message)):
            turns.append({
                "row_id": int(message["id"]),
                "at": float(message.get("timestamp") or 0.0),
                "asked": _text_of(message),
                "said": [],
                "files": [],
            })
            continue
        if not turns:
            continue
        current = turns[-1]
        if role in _TEXT_ROLES:
            text = _text_of(message)
            if text and not _SYNTHETIC.match(text):
                current["said"].append({"row_id": int(message["id"]), "text": text})
        elif role == "tool":
            current["files"].extend(_files_and_commands(message))
    return turns


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "\u2026"


def _budgeted(turns: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Trim to the fold budget, keeping the first and last turns always.

    Returns the kept turns and how many were dropped, so the answer can say what
    it did not read instead of implying it read everything.
    """
    if len(turns) <= MAX_TURNS:
        return turns, 0
    head = MAX_TURNS // 6
    tail = MAX_TURNS - head
    kept = turns[:head] + turns[-tail:]
    return kept, len(turns) - len(kept)


def _turn_prompt(turn: dict[str, Any]) -> str:
    asked = _clip(turn["asked"], PROMPT_CHARS)
    said = ""
    for item in turn["said"]:
        text = _clip(item["text"], RESULT_CHARS)
        if text:
            said = text
            break
    files = ", ".join(turn["files"][:4])
    line = f"[{turn['row_id']}] asked: {asked}"
    if said:
        line += f"\n     answered: {said}"
    if files:
        line += f"\n     touched: {_clip(files, 240)}"
    return line


SYSTEM_PROMPT = (
    "You summarise one work session for the person who ran it, so they can pick it "
    "up again without re-reading it. Answer only from the transcript given.\n"
    "\n"
    "Write JSON with exactly these keys:\n"
    '  "headline": one sentence, at most 120 characters, saying what this session '
    "was about and where it got to. No preamble, no 'This session'.\n"
    '  "bullets": 4 to 8 objects, most important first. Each is '
    '{"text": ..., "refs": [...]}. Text is one sentence, at most 180 characters, '
    "starting with a verb. A bullet is a thing that happened or a thing that was "
    "decided, never a topic label.\n"
    '  "open": 0 to 4 strings, the questions left unanswered or the work left '
    "unfinished, most pressing first. Empty list if nothing is open.\n"
    '  "files": 0 to 10 objects {"path": ..., "note": ...} for files this session '
    "wrote or changed, the note at most 60 characters. Only paths that appear in "
    "the transcript.\n"
    "\n"
    "Refs are how the reader jumps to the proof. Each ref is one of:\n"
    '  {"kind": "message", "id": <the bracketed number of the turn it came from>}\n'
    '  {"kind": "file", "path": "<a path that appears in the transcript>"}\n'
    '  {"kind": "url", "url": "<a URL that appears in the transcript>"}\n'
    '  {"kind": "command", "text": "<a command that appears in the transcript>"}\n'
    "Copy ids and paths exactly as they appear. Never invent one. A bullet with no "
    "ref is fine; a bullet with a wrong ref is worse than none.\n"
    "\n"
    "The person reading this is technical, terse, and reads code. No em dashes. "
    "No cheerleading. Do not say 'the user' when you can say what they wanted."
)


def _prompt_for(turns: list[dict[str, Any]], dropped: int, title: str) -> list[dict[str, str]]:
    lines = []
    if title:
        lines.append(f"Session title: {title}")
    if dropped:
        lines.append(
            f"The transcript has {len(turns) + dropped} turns; the middle {dropped} are "
            "omitted. Summarise the arc, and say in one bullet what the omitted middle "
            "covered only if the kept turns make that clear."
        )
    lines.append("")
    lines.extend(_turn_prompt(turn) for turn in turns)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


# ---------------------------------------------------------------------------
# the model call
# ---------------------------------------------------------------------------


def _llm_json(messages: list[dict[str, str]], provider: str, model: str) -> dict[str, Any]:
    """One structured completion, through the host's own client (no raw keys)."""
    from agent.auxiliary_client import call_llm

    response = call_llm(
        provider=provider or None,
        model=model or None,
        messages=messages,
        max_tokens=SUMMARY_MAX_TOKENS,
        timeout=SUMMARY_TIMEOUT_S,
        extra_body={"response_format": {"type": "json_object"}},
    )
    choice = response.choices[0] if getattr(response, "choices", None) else None
    message = getattr(choice, "message", None)
    text = (getattr(message, "content", "") or "").strip()
    if not text:
        raise ValueError("the model answered with no content")
    return _parse_json_object(text)


def _parse_json_object(text: str) -> dict[str, Any]:
    """Accept the JSON the model sent, fenced or not, and nothing looser."""
    body = text.strip()
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z]*\s*", "", body)
        body = re.sub(r"\s*```$", "", body)
    try:
        parsed = json.loads(body)
    except ValueError:
        start, end = body.find("{"), body.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("the model did not answer with JSON")
        parsed = json.loads(body[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("the model answered with JSON that is not an object")
    return parsed


def _collect_known(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """What a ref may point at, each mapped to the row that proves it.

    A ref is only worth drawing if a click lands somewhere, so every addressable
    thing carries the row id it was read from: a file to the tool row that wrote
    it, a URL to the message that mentioned it. The model supplies the address;
    this side supplies the destination.
    """
    row_ids: set[int] = set()
    paths: dict[str, int] = {}
    urls: dict[str, int] = {}
    for message in messages:
        role = str(message.get("role") or "")
        row = int(message["id"])
        if role in _TEXT_ROLES:
            row_ids.add(row)
        text = _text_of(message)
        if not text:
            continue
        if role == "tool":
            for path in _files_and_commands(message):
                paths.setdefault(path, row)
        for url in re.findall(r"https?://[^\s)\]\"'<>]+", text):
            urls.setdefault(url.rstrip(".,;:"), row)
    return {"row_ids": row_ids, "paths": paths, "urls": urls}


def _clean_refs(raw: Any, known: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep only refs that address something the transcript actually holds.

    A ref is a promise that a click lands somewhere. The model is told to copy
    ids and paths; this is where an invented one is dropped, because a dead link
    in a summary teaches the reader to stop trusting the links.
    """
    row_ids = known["row_ids"]
    paths = known["paths"]
    urls = known["urls"]
    refs: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return refs
    for item in raw[:6]:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        if kind == "message":
            try:
                row_id = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            if row_id in row_ids:
                refs.append({"kind": "message", "id": row_id, "row_id": row_id})
        elif kind == "file":
            path = str(item.get("path") or "").strip()
            row_id = paths.get(path)
            if row_id is None:
                # A model may quote a path with a trailing slash or a shortened
                # tail; accept the suffix a tool actually wrote.
                for existing, existing_row in paths.items():
                    if path and existing.endswith(path):
                        path, row_id = existing, existing_row
                        break
            if row_id is not None:
                refs.append({"kind": "file", "path": path, "row_id": row_id})
        elif kind == "url":
            url = str(item.get("url") or "").strip()
            row_id = urls.get(url)
            if url and row_id is not None:
                refs.append({"kind": "url", "url": url, "row_id": row_id})
        elif kind == "command":
            text = str(item.get("text") or "").strip()
            if text:
                refs.append({"kind": "command", "text": text})
    unique: list[dict[str, Any]] = []
    for ref in refs:
        if ref not in unique:
            unique.append(ref)
    return unique


def _normalise(answer: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Shape the model's answer into the document the pane draws."""
    known = _collect_known(messages)

    headline = _clip(str(answer.get("headline") or ""), 160)
    bullets: list[dict[str, Any]] = []
    for item in (answer.get("bullets") or [])[:8]:
        if isinstance(item, str):
            text, refs = item, []
        elif isinstance(item, dict):
            text, refs = str(item.get("text") or ""), _clean_refs(item.get("refs"), known)
        else:
            continue
        text = _clip(text, 220)
        if text:
            bullets.append({"text": text, "refs": refs})

    open_items = []
    for item in (answer.get("open") or [])[:4]:
        text = _clip(str(item if isinstance(item, str) else (item or {}).get("text") or ""), 200)
        if text:
            open_items.append(text)

    files: list[dict[str, Any]] = []
    for item in (answer.get("files") or [])[:10]:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        if not path:
            continue
        note = _clip(str(item.get("note") or ""), 80)
        row_id = known["paths"].get(path)
        ref = {"kind": "file", "path": path, **({"row_id": row_id} if row_id else {})}
        files.append({"path": path, "note": note, "refs": [ref]})

    return {"headline": headline, "bullets": bullets, "open": open_items, "files": files}


def _extractive(turns: list[dict[str, Any]], dropped: int) -> dict[str, Any]:
    """The answer with no model: the shape of the work, quoted from it.

    This exists so a provider outage, a missing key or a timeout still leaves the
    reader with something true. It is marked ``extractive`` everywhere, and it
    never claims to be prose nobody wrote.
    """
    bullets: list[dict[str, Any]] = []
    for turn in turns[-8:]:
        said = ""
        for item in turn["said"]:
            said = _clip(item["text"], 180)
            if said:
                break
        text = _clip(turn["asked"], 150)
        if said:
            text = f"Asked: {text}. Answered: {said}"
        else:
            text = f"Asked: {text}. No answer recorded yet."
        bullets.append({"text": text, "refs": [{"kind": "message", "id": turn["row_id"]}]})

    first = turns[0]["row_id"] if turns else 0
    headline = (
        f"{len(turns) + dropped} turn{'s' if len(turns) + dropped != 1 else ''}"
        + (f", the first at row {first}" if first else "")
    )
    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for turn in turns:
        for path in turn["files"]:
            if path.startswith("$ ") or path in seen:
                continue
            seen.add(path)
            files.append({"path": path, "note": "touched", "refs": [{"kind": "file", "path": path}]})
            if len(files) >= 10:
                break
        if len(files) >= 10:
            break
    return {
        "headline": headline,
        "bullets": bullets,
        "open": [f"{dropped} turns in the middle are not in this summary"] if dropped else [],
        "files": files,
    }


# ---------------------------------------------------------------------------
# pacing
# ---------------------------------------------------------------------------

# How much new material is worth a model call, and how often. These are the
# numbers that decide whether the pane is useful or a meter running in the
# background: a short chat is never summarised over and over, and a long one is
# kept current while it is being worked in, not per keystroke.
AUTO_MIN_NEW_TURNS = 3
AUTO_QUIET_S = 45.0
AUTO_MIN_GAP_S = 90.0
MAX_PARALLEL = 2
SPACING_S = 8.0


class _State:
    """Everything the pacing decisions read, in one place.

    ``writes`` holds the in-flight future per session so two readers of one chat
    join the same call. ``last_attempt`` is a clock, not a fact about the
    summary, so it lives in memory and dying with the process is correct: a
    restart makes a write due, which is what an owner expects after a restart.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.semaphore = threading.BoundedSemaphore(MAX_PARALLEL)
        self.writes: dict[str, asyncio.Future] = {}
        # In-flight auto-writes. asyncio holds tasks weakly, so this set is what
        # keeps a background write from being collected mid-call.
        self.tasks: set[asyncio.Task] = set()
        self.last_attempt: dict[str, float] = {}
        self.last_finish: float = 0.0

    def note_finish(self) -> None:
        with self.lock:
            self.last_finish = time.time()


STATE = _State()


def _new_turns(stored: Optional[dict[str, Any]], fingerprint: dict[str, Any]) -> int:
    if not stored:
        return int(fingerprint["count"])
    before = int((stored.get("fingerprint") or {}).get("count") or 0)
    return max(0, int(fingerprint["count"]) - before)


def _is_due(session_id: str, fingerprint: dict[str, Any], stored: Optional[dict[str, Any]],
            now: float) -> tuple[bool, str]:
    """Whether an automatic write is worth its compute right now, and why."""
    if not stored:
        return True, "first summary"
    before = stored.get("fingerprint") or {}
    if int(before.get("last_row_id") or 0) == int(fingerprint["last_row_id"]) and \
            int(before.get("count") or 0) == int(fingerprint["count"]):
        return False, "up to date"
    with STATE.lock:
        since = now - STATE.last_attempt.get(session_id, 0.0)
    if since < AUTO_MIN_GAP_S:
        return False, f"waiting {int(AUTO_MIN_GAP_S - since)}s between writes"
    new = _new_turns(stored, fingerprint)
    idle = max(0.0, now - float(fingerprint["last_write"]))
    if new >= AUTO_MIN_NEW_TURNS:
        return True, f"{new} new turns"
    if idle >= AUTO_QUIET_S and new > 0:
        return True, f"{int(idle)}s quiet with {new} new turns"
    return False, "too little new since the last one"


# ---------------------------------------------------------------------------
# building one summary
# ---------------------------------------------------------------------------


def _build(session_id: str, profile: Optional[str], provider: str, model: str,
           allow_model: bool) -> dict[str, Any]:
    """Read the chat, ask, store, and return the document. Runs off the loop."""
    def read(db: Any) -> tuple[Any, list[dict[str, Any]], int]:
        row = db._read_one("SELECT title FROM sessions WHERE id = ?", (session_id,))
        return (row, db.get_messages(session_id, latest=True, limit=4000, include_compacted=True),
                _display_row_count(db, session_id))

    # Waiting out a busy writer is this read's business: the store is shared with
    # every worker and cron on the box, and a lock blip is not a missing chat.
    title_row, messages, row_count = _with_store(profile, read)

    # The same basis the poll uses (the capped index count plus the newest row), so a
    # stored summary and a later poll cannot disagree about how big the chat is.
    fingerprint = _fingerprint_page(row_count, messages[-TAIL_ROWS:])
    turns = _turns(messages)
    kept, dropped = _budgeted(turns)
    title = str(_row_field(title_row, "title", ""))

    answer: Optional[dict[str, Any]] = None
    failure = ""
    if allow_model and kept:
        try:
            raw = _llm_json(_prompt_for(kept, dropped, title), provider, model)
            answer = _normalise(raw, messages)
        except Exception as exc:  # a provider outage must not cost the summary
            failure = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("session-summary: model call failed for %s: %s", session_id, failure)

    source = "model"
    if answer is None:
        answer = _extractive(kept, dropped)
        source = "extractive"

    document = {
        "schema": 1,
        "session_id": session_id,
        "title": title,
        "written_at": time.time(),
        "model": {"provider": provider, "name": model} if source == "model" else {"provider": "", "name": ""},
        "source": source,
        "failure": failure,
        "fingerprint": fingerprint,
        "turns": {"total": len(turns), "kept": len(kept), "dropped": dropped},
        **answer,
    }
    _write_stored(session_id, document)
    return document


async def _run_write(session_id: str, profile: Optional[str], provider: str, model: str,
                     allow_model: bool) -> dict[str, Any]:
    """One write per session: a second caller joins the first one's answer."""
    loop = asyncio.get_running_loop()
    with STATE.lock:
        existing = STATE.writes.get(session_id)
        if existing is not None:
            return await asyncio.shield(existing)
        future: asyncio.Future = loop.create_future()
        STATE.writes[session_id] = future
        STATE.last_attempt[session_id] = time.time()

    try:
        await asyncio.to_thread(STATE.semaphore.acquire)
        try:
            # Spacing: two chats opened at once start their calls a few seconds
            # apart rather than together, so a burst of windows reads as steady
            # work on the provider and not as a spike.
            with STATE.lock:
                wait = STATE.last_finish + SPACING_S - time.time()
            if wait > 0:
                await asyncio.sleep(min(wait, SPACING_S))
            document = await asyncio.to_thread(
                _build, session_id, profile, provider, model, allow_model)
        finally:
            STATE.semaphore.release()
            STATE.note_finish()
        future.set_result(document)
        return document
    except Exception as exc:
        future.set_exception(exc)
        raise
    finally:
        with STATE.lock:
            STATE.writes.pop(session_id, None)


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------


class WriteRequest(BaseModel):
    """A write asked for by the pane. ``reason`` is for the log, not the answer."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    profile: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    reason: Optional[str] = None


def _freshness(stored: Optional[dict[str, Any]], fingerprint: dict[str, Any]) -> dict[str, Any]:
    """What the pane says about the summary it is drawing. Computed, never stored."""
    if not stored:
        return {"state": "none", "new_turns": int(fingerprint["count"]), "behind": True}
    before = stored.get("fingerprint") or {}
    behind = (int(before.get("last_row_id") or 0) != int(fingerprint["last_row_id"]) or
              int(before.get("count") or 0) != int(fingerprint["count"]))
    return {
        "state": "behind" if behind else "current",
        "new_turns": _new_turns(stored, fingerprint),
        "behind": behind,
    }


async def _tail_for(session_id: str, profile: Optional[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The last few rows and the session's facts, for a health-only read.

    A hover asks one question: did the last turn end? Answering it needs the tail,
    not the transcript, and `latest=True` pages back from the newest row, so this
    is a bounded keyset read instead of a 4000-message scan.
    """
    def read() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        def work(db: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            row = db._read_one(
                "SELECT title, ended_at, end_reason FROM sessions WHERE id = ?", (session_id,))
            if row is None:
                raise HTTPException(status_code=404, detail="No such session")
            tail = db.get_messages(session_id, latest=True, limit=TAIL_ROWS, include_compacted=True)
            facts = {
                "end_reason": _row_field(row, "end_reason", "") or "",
                "ended_at": _row_field(row, "ended_at", None),
                "title": str(_row_field(row, "title", "")),
            }
            return tail, facts

        return _with_store(profile, work)

    return await asyncio.to_thread(read)


async def _fingerprint_for(session_id: str, profile: Optional[str]) -> tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, Any]]:
    # The fingerprint is three facts about the display set, so a poll answers from a
    # capped index count plus the bounded tail the health check needs anyway - never a
    # transcript. Because the pane polls, the answer is leased for a moment and at most
    # POLL_READERS read at once: a reconnect burst used to put ~60 threads into this
    # read of a 30 GB store and starve the dashboard's own /api/status probe.
    key = (session_id, profile)

    def leased() -> Any:
        hit = _POLL_LEASE.get(key)
        return hit[1] if hit is not None and time.monotonic() - hit[0] < POLL_LEASE_S else None

    def read() -> Any:
        with _POLL_LOCK:
            hit = leased()
        if hit is not None:
            return hit
        with _POLL_READERS_GATE:
            def work(db: Any) -> Any:
                row = db._read_one(
                    "SELECT title, ended_at, end_reason FROM sessions WHERE id = ?", (session_id,))
                if row is None:
                    raise HTTPException(status_code=404, detail="No such session")
                tail = db.get_messages(session_id, latest=True, limit=TAIL_ROWS, include_compacted=True)
                count = _display_row_count(db, session_id)
                facts = {
                    "end_reason": _row_field(row, "end_reason", "") or "",
                    "ended_at": _row_field(row, "ended_at", None),
                    "title": str(_row_field(row, "title", "")),
                }
                return _fingerprint_page(count, tail), facts["title"], tail, facts
            value = _with_store(profile, work)
        with _POLL_LOCK:
            _POLL_LEASE[key] = (time.monotonic(), value)
            while len(_POLL_LEASE) > 512:
                _POLL_LEASE.pop(next(iter(_POLL_LEASE)), None)
        return value

    return await asyncio.to_thread(read)


_FINGERPRINT_COUNT_SQL = ("SELECT COUNT(*) FROM (SELECT display_order FROM messages "
                       "WHERE session_id = ? AND (active = 1 OR compacted = 1){visible}{tool_copy} "
                       "GROUP BY display_order LIMIT ?)")


def _display_row_count(db: Any, session_id: str) -> int:
    # Rows a display read of this chat paints, capped at what a fingerprint records:
    # the same definition SessionDB.display_message_count uses (one row per
    # display_order group of the display projection), bounded by the cap, so a poll
    # of a 25,000-row chat stops at the cap instead of walking its whole index.
    visible = tool_copy = ""
    try:
        from hermes_state_messages import DISPLAY_VISIBLE_SQL, not_a_later_tool_copy_sql
        visible = DISPLAY_VISIBLE_SQL
        tool_copy = not_a_later_tool_copy_sql("messages")
    except Exception:
        pass
    sql = _FINGERPRINT_COUNT_SQL.format(visible=visible, tool_copy=tool_copy)
    row = db._read_one(sql, (session_id, FINGERPRINT_ROWS))
    try:
        return min(int(row[0]), FINGERPRINT_ROWS)
    except (TypeError, IndexError, KeyError):
        return 0


def _settings(provider: Optional[str], model: Optional[str]) -> tuple[str, str]:
    """What to ask. Empty means "this install's own default", which is None to the client."""
    return (provider or DEFAULT_PROVIDER).strip(), (model or DEFAULT_MODEL).strip()


@router.get("/health")
async def health() -> dict[str, Any]:
    return {"ok": True, "plugin": "session-summary", "version": 1,
            "default": {"provider": DEFAULT_PROVIDER, "model": DEFAULT_MODEL}}


@router.get("/summary")
async def get_summary(
    session_id: str = Query(..., min_length=1),
    profile: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    auto: int = Query(0, ge=0, le=1),
    light: int = Query(0, ge=0, le=1),
) -> dict[str, Any]:
    """The stored summary and how it stands against the chat right now.

    ``auto=1`` also decides whether a write is worth it and, when it is, starts
    one without waiting for it: the pane polls, so the call it makes must stay
    cheap. A first summary is not auto-started (``auto=1`` does start one): a
    pane opened on a chat with no summary should fill in by itself.
    """
    provider_name, model_name = _settings(provider, model)

    # `light=1` is the HOVER read: the caller wants one fact (did the turn end) and
    # not the summary, so it costs a bounded tail read instead of the transcript.
    # Everything expensive below is skipped, and `due`/`writing` are reported false
    # because this caller does not ask for a write.
    if light:
        tail, facts = await _tail_for(session_id, profile)
        # The card needs the headline and the open items, and those are already on
        # disk: one file read, not the transcript scan this path exists to avoid.
        # Reporting `summary: None` here meant every hover was silent, because the
        # card draws nothing without a headline.
        stored = await asyncio.to_thread(_read_stored, session_id)

        return {
            "session_id": session_id,
            "title": facts["title"],
            "summary": stored,
            "freshness": {},
            "health": _turn_health(tail, facts, time.time()),
            "due": False,
            "reason": "light",
            "writing": False,
            "now": time.time(),
            "default": {"provider": DEFAULT_PROVIDER, "model": DEFAULT_MODEL},
        }

    fingerprint, title, tail, facts = await _fingerprint_for(session_id, profile)
    stored = await asyncio.to_thread(_read_stored, session_id)
    now = time.time()
    due, reason = _is_due(session_id, fingerprint, stored, now)
    # Whether the last turn ended. Read from the rows already in hand, so this
    # costs nothing beyond one comparison, and it is answered even when the chat
    # has no summary at all: a chat that died before it was ever summarised is
    # exactly the one a reader needs told.
    health = _turn_health(tail, facts, now)

    writing = False
    if auto and due:
        with STATE.lock:
            writing = session_id in STATE.writes
        if not writing:
            task = asyncio.create_task(
                _run_write(session_id, profile, provider_name, model_name, True))
            # Hold the task: asyncio keeps only a weak reference, so a write with
            # no caller waiting on it can be collected while it is still running.
            STATE.tasks.add(task)
            task.add_done_callback(STATE.tasks.discard)
            writing = True

    return {
        "session_id": session_id,
        "title": title,
        "summary": stored,
        "freshness": _freshness(stored, fingerprint),
        # A summary is only as trustworthy as the turn it describes: the pane
        # says so, and the hover card turns it into one line.
        "health": health,
        "fingerprint": fingerprint,
        "due": due,
        "reason": reason,
        "writing": writing,
        "now": now,
        "default": {"provider": DEFAULT_PROVIDER, "model": DEFAULT_MODEL},
    }


@router.post("/summary")
async def write_summary(body: WriteRequest) -> dict[str, Any]:
    """Write a summary now, and wait for it. This is the Rebuild button.

    ``provider``/``model`` arrive from the pane's own setting, so a rebuild uses
    the model the reader chose. An empty pair means the house default.
    """
    provider_name, model_name = _settings(body.provider, body.model)
    fingerprint, title, _messages, _facts = await _fingerprint_for(body.session_id, body.profile)
    document = await _run_write(body.session_id, body.profile, provider_name, model_name, True)
    return {
        "session_id": body.session_id,
        "title": title,
        "summary": document,
        "freshness": _freshness(document, fingerprint),
        "fingerprint": fingerprint,
        "due": False,
        "reason": body.reason or "asked for",
        "writing": False,
        "now": time.time(),
        "default": {"provider": DEFAULT_PROVIDER, "model": DEFAULT_MODEL},
    }
