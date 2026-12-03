# Session Summary

> **Archived on 2 December 2026.** This plugin is now maintained in a private repository, and this copy no longer changes.

A summary of the chat you are in, in a pane beside the file tree, plus a card when
you hover a session in the sidebar.

![The SUMMARY pane beside FILES](docs/summary-pane.png)

![The hover card over the session list](docs/hover-card.png)

## What it does

The pane answers one question: **where did this chat get to, and what is still
open?** It reads the chat's own transcript and draws:

- a **headline** in one sentence,
- **what happened** as numbered bullets,
- **what is still open**, as questions the chat has not answered yet,
- the **files** the chat touched,
- and a **clickable reference on every bullet** that jumps the transcript to the
  message it came from.

Hovering a session in the sidebar shows the headline and up to three open items, so
a sweep of the list tells you which chats need you without opening any of them.

## Install

Two halves: a backend route that reads the transcript store and calls a model, and
a desktop pane that draws the result.

```sh
# 1. The backend half, into your Hermes data directory.
mkdir -p ~/.hermes/plugins
git clone <this-repo> ~/.hermes/plugins/session-summary

# 2. Enable it, and start Hermes so the route registers.
hermes plugins enable session-summary

# 3. The desktop half: copy plugin.js where the app looks for it.
mkdir -p ~/.hermes/desktop-plugins/session-summary
cp ~/.hermes/plugins/session-summary/desktop/plugin.js \
   ~/.hermes/desktop-plugins/session-summary/plugin.js
```

Then open a chat, press **Cmd+J** to show the right-hand pane strip, and pick the
**SUMMARY** tab beside FILES. The hover card is on by default; it can be switched
off from the plugin's settings.

The pane appears on the next dashboard start; the page half appears on a reload.

## The model

There is no hardcoded model. The pane calls your install's own configured default,
so it works on a machine with nothing set up, and a pick in the pane's own picker
overrides it. That pick is stored in the plugin's own storage, never in your app
config.

Pacing is deliberate: a summary is rewritten when enough new material has arrived,
not on every tick, so a long chat is kept current without spending a model call per
message. Short chats need the Rebuild button, because they are not worth a call.

## What counts as a finished turn

Every summary travels with a small health verdict, drawn from the last row of the
transcript: did the turn end, or did it stop mid-way. A chat that asked for a tool
and never got the result says so on its hover card, which is usually the fastest way
to spot a chat that quietly died.

## Tests

```sh
# The backend: fixtures, plus one test against a live store.
HERMES_HOME=/tmp/summary-home python -m pytest tests -q

# The pane: source rules, checked without a browser.
node --test tests/plugin.test.mjs
```

## Layout

```
plugin.yaml               the package manifest
dashboard/plugin_api.py   the route: transcript -> turns -> model -> stored summary
dashboard/manifest.json   the dashboard half's manifest
desktop/plugin.js         the pane and the hover card
tests/                    both suites
```

## Notes

- A summary is stored beside the chat's fingerprint, so the pane can say how current
  it is without a second route, and a stale one is never presented as fresh.
- The pane draws its own header rather than the app's panel header, because the
  app's reserves space for a close button the pane does not have.
- The hover card is a decoration on the session row slot: it must cost the row no
  width, so its wrapper generates no box at all.

## Licence

MIT.
