# Session Summary

A summary of the chat you are in, in a pane beside the file tree.

Open a chat and the pane fills in: a headline, what happened as numbered bullets,
what is still open, and the files the session touched. Every bullet can carry
references, and a reference is a button that scrolls the transcript to the message
it came from.

```
┌ SUMMARY ───────────────────── Default model ▾  Rebuild ┐
│ Built and verified the summary pane.   written 3 min ago │
│                                                        │
│ WHAT HAPPENED                                          │
│ 1. Read the deploy unit before editing it.  the turn    │
│ 2. Added the unit and its restart policy.   the turn · summary.nix │
│ 3. Checked the pane survives a reload.                  │
│                                                        │
│ STILL OPEN                                             │
│   Confirm the pane follows a tab switch.                │
│                                                        │
│ FILES TOUCHED                                          │
│   nixos/summary.nix                                    │
│   new unit                                             │
│                                                        │
│ Read 48 of 60 turns. The rest is in the chat.           │
└────────────────────────────────────────────────────────┘
```

## Where it lives in the app

A `panes` contribution: it registers in the app's right-hand pane area and stacks
as a **SUMMARY tab in the strip beside FILES**, so `Cmd+J` shows the strip and one
click swaps between the files and the summary. The pane tree remembers where you
drag it, so it stays there.

`Cmd+Alt+S` or "Show the chat summary" in the command palette reveals it.

## What makes it cheap

The backend decides when a summary is worth a model call; the pane never asks for
one. On open, on a chat change, when a turn finishes, and on a 12 second poll
while the chat is on screen, the pane reads `/summary?auto=1`, and the route
answers whether a write is due:

- the first summary of a chat is written straight away;
- after that, at least 3 new turns and at least 90 seconds since the last write;
- or 45 seconds of quiet with any new material at all;
- a chat that has not moved costs one small read and no compute.

Two windows on one chat join the same in-flight call (the route keeps one future
per session), two different chats run in parallel up to a cap of two, and calls
start at least 8 seconds apart so a burst of windows reads as steady work. A
failed model call still answers, from the transcript, marked `extractive`.

## Choosing the model

The header chip names the model and opens a picker. The default is the house
model: whatever this install is configured to use, and a pick is stored in
this plugin's own storage, not in the app's config. **Rebuild** writes a summary
now with that model and waits for it.

## The pieces

| File | What it is |
|---|---|
| `plugins/session-summary/plugin.yaml` | the agent-half manifest |
| `plugins/session-summary/dashboard/plugin_api.py` | the whole backend: reads `state.db`, folds turns, calls the model, stores the answer, paces the writes |
| `plugins/session-summary/tests/test_plugin_api.py` | 15 pytest cases, including one that folds a real transcript out of the node's own store |
| `desktop-plugins/session-summary/plugin.js` | the pane (plain ESM, no build) |
| `desktop-plugins/session-summary/tests/plugin.test.mjs` | 15 source assertions (keys, imports, no em dashes, the reveal event) |
| `desktop-plugins/session-summary/tests/harness/` | a browser harness: 17 measured checks against the real component |
| `desktop-plugins/session-summary/tests/live-webapp.mjs` | the same pane, driven in the real app against the live node |

## Storage

One JSON document per chat at `$HERMES_HOME/session-summary/<sha256>.json`, holding
the model's words, the fold boundaries, and the transcript fingerprint
(`count`, `last_row_id`, `last_write`) they were written from. Nothing computed is
stored: "is this stale" and "how many new turns" are answered on read, so a stored
summary cannot claim to be current when it is not.

## Running the tests

```sh
# backend, on the node (or with HERMES_HOME pointed at a store)
HERMES_HOME=/tmp/summary-home /var/lib/hermes/venv/bin/python -m pytest \
    python -m pytest tests -q

# the pane, source rules
node --test desktop-plugins/session-summary/tests/plugin.test.mjs

# the pane, in a browser
node desktop-plugins/session-summary/tests/harness/run.mjs

# the pane, in the real app
node desktop-plugins/session-summary/tests/live-webapp.mjs --shot /tmp/pane.png
```

`PLUGIN_JS=<path>` runs either pane test against another build, which is how the
key test is shown to fail on a broken one rather than merely pass on a good one.

## Notes for the next hand

- The reveal door is `hermes:timeline-reveal`, dispatched on
  `[data-slot="aui_thread-viewport"]` with `{id, rowId, signal, complete}`. It pages
  in the window that holds the row before it lands, so a bullet citing turn 2 of a
  1,000-row chat pages backwards correctly. Do not set `scrollTop`: the transcript's
  top-edge auto-page eats it.
- The dock is `{pane: 'files', pos: 'center'}`. An edge dock (`pos: 'top'`) drew a
  zero-height zone in the live app; center stacking makes it a tab in the strip.
- `relativeTime` takes milliseconds. The backend stamps POSIX seconds, so the pane
  multiplies by 1000 before formatting.
- `_read_one` answers with `sqlite3.Row`, which has no `.get`. Read columns through
  `_row_field`.

## Installing on the Mac app

## Install

```sh
hermes plugins install <owner>/session-summary
hermes plugins enable session-summary
```

The summary half is a dashboard plugin: its route lands when the dashboard next
starts. The pane half ships **off** by default; switch it on in the app's plugin
inventory, then open it with `Cmd-J` (the right-hand strip) or the palette command
**Show the chat summary**.

## Requirements

Nothing beyond a working Hermes install. The summary is written by whatever model
that install is configured to use, so it needs a provider that answers when the
first summary is written; without one the pane still fills in, with a
deterministic summary built from the transcript itself.

## Contents

| Path | What it is |
| --- | --- |
| `plugin.yaml` | the plugin manifest |
| `__init__.py` | the package marker |
| `dashboard/plugin_api.py` | the routes: `GET /summary`, `POST /summary`, `GET /health` |
| `dashboard/manifest.json` | the dashboard half's manifest |
| `desktop/plugin.js` | the pane and the session-list hover card |
| `tests/test_plugin_api.py` | the backend suite |

## Licence

MIT.
