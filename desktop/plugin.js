/**
 * Session Summary: the chat you are in, summarised, in a pane beside the files.
 *
 * What it does
 *   - A SUMMARY pane in the app's right-hand pane area, stacked with FILES. It
 *     docks above the file tree on first registration and stays wherever the
 *     owner drags it, because the pane tree remembers.
 *   - Opening a chat fills the pane in: a headline, what happened as numbered
 *     bullets, what is still open, the files the session touched. Nothing to
 *     click first.
 *   - Every bullet can carry references. A reference is a button that scrolls
 *     the transcript to the message it came from: the plugin dispatches the
 *     app's own `hermes:timeline-reveal` event on the thread viewport with the
 *     row id, which is the door the app's timeline navigator uses. Nothing here
 *     touches scrollTop, so nothing fights the transcript's own auto-paging.
 *   - Rebuild runs a summary now and waits for it. A model picker sits in the
 *     pane header: with no pick the backend uses this install's own default
 *     model, and a pick is written to this plugin's own storage, not to the
 *     app's config, because it is one pane's setting.
 *
 * How it paces itself, and why the server decides
 *   - The pane asks on open, on chat change, when a turn finishes, and on a slow
 *     poll while the chat is in front of the reader. It never asks for a write:
 *     `auto=1` lets the backend decide whether new material is worth a call, so
 *     a chat that has not moved costs one cheap read and a chat that has moved
 *     three turns costs one summary. The pacing constants, the in-flight join
 *     and the per-session gap all live on the server, so two windows on one
 *     chat cannot spend twice.
 *
 * What this file may not do
 *   - No import but the SDK and react, no JSX syntax, no top-level await.
 *   - Layout in inline styles: the app ships a prebuilt Tailwind bundle, so a
 *     utility only this plugin uses is never generated and collapses silently.
 *   - No em dashes in any copy.
 *   - `jsx(type, props, key)`: children live in props, the third argument is the
 *     key. Children passed third are dropped without a word.
 */

import {
  atom,
  Button,
  Codicon,
  host,
  icons,
  KEYBINDS_AREA,
  PALETTE_AREA,
  PANES_AREA,
  PanelEmpty,
  PanelSectionLabel,
  relativeTime,
  SESSION_ROW_AREAS,
  StatusDot,
  Tip,
  useQuery,
  useValue
} from '@hermes/plugin-sdk'
import { Component, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'session-summary'
const PANE_ID = 'summary'
const REVEAL_EVENT = 'hermes:timeline-reveal'
const OPEN_ACTION = 'sessionSummary.open'
const OPEN_COMBO = 'mod+alt+s'
const POLL_MS = 12000

// The hover card's reveal. A plugin may not invent Tailwind utilities (the app
// ships a prebuilt bundle, so a class only this plugin uses is never generated),
// and an inline style cannot express a hover, so this is one small stylesheet the
// plugin injects. The row carries the app's own `group` class, so a descendant
// selector on the row is enough.
const HOVER_CSS = `
.summary-hover-card { display: none; }

@media (hover: hover) {
  .group:hover > .summary-hover-card,
  .group:hover .summary-hover-card,
  .summary-hover-card:hover { display: flex; }

  /* The card is drawn inside its own row. Rows BELOW it are later siblings with no
     z-index of their own, so they paint after it and their titles and timestamps
     show through the card: measured 105 of their elements intersecting the card's
     box. The pinned rows look correct only because they sit at the top of the list,
     where nothing follows them.

     Lifting the hovered row is not enough (a sibling with no z-index still paints
     later), so the rows that follow it are pushed down as well. Both lists are
     targeted because pins and sessions are separate containers. */
  /* Raising the row alone does not work: rows after it are siblings with no
     z-index, and a later sibling paints over an earlier one whatever its z-index.
     The row is therefore taken out of that comparison: \`position: relative\` plus a
     z-index on the row's own PARENT would move the whole list, so instead the card
     gets its own stacking context that the list cannot paint into. */
  [data-summary-hover-row]:hover { z-index: 30 !important; }
  [data-summary-hover-row]:hover .summary-hover-card { z-index: 41 !important; }
}
`

// The transcript's viewport. The app marks it, and the reveal listener is bound
// to it, so the jump needs no other handle.
const VIEWPORT_SELECTOR = '[data-slot="aui_thread-viewport"]'

// The app's own tokens. A plugin may not invent utilities, but inline styles may
// read these, and then both themes follow with no second stylesheet.
const T = {
  accent: 'var(--ui-accent)',
  body: 'var(--ui-text-secondary)',
  border: 'var(--ui-stroke-tertiary, rgba(128,128,128,0.22))',
  bubble: 'var(--ui-chat-bubble-background, transparent)',
  quiet: 'var(--ui-text-tertiary)',
  text: 'var(--ui-text-primary)'
}

const ROW = {
  background: 'none',
  border: 0,
  color: 'inherit',
  cursor: 'pointer',
  display: 'block',
  font: 'inherit',
  padding: 0,
  textAlign: 'left',
  width: '100%'
}

// ---- state -----------------------------------------------------------------

// Which session the pane is about. Written from the plugin's own effect on the
// app's focused chat, never read out of a DOM node.
const $session = atom('')
const $profile = atom('')

// The picked model, kept in the plugin's own storage so a choice survives a
// reload and stays out of the app's config.
const $model = atom({ provider: '', name: '' })

// The sidebar hover card. ON by default: it is the feature, not an extra. A reader
// who would rather not have it turns it off in the pane, and the choice persists.
const $hoverCards = atom(true)

// The plugin's own route handle, kept for the sidebar decoration. A row's `render`
// props carry only a session id, no ctx, and a per-render handle is not the same
// object the pane uses, so this is set once in `register()`.
let REST = null

// What the sidebar card has already fetched, keyed by session id. A row's own ctx
// is not the pane's: its rest handle answers nothing, so the fetch happens
// through the plugin's handle and the answer is parked here for the row to draw.
const HOVER_CACHE = new Map()
const HOVER_LISTENERS = new Set()

// Rows ask for their card as they mount, in list order. The stagger keeps a long
// sidebar from opening every request at once, and the cap keeps a huge list from
// spending minutes on rows nobody is looking at.
const PREFETCH_STAGGER_MS = 45
const PREFETCH_LIMIT = 24
const PREFETCH_QUEUE = new Set()

function hoverState(sessionId) {
  return HOVER_CACHE.get(sessionId) || null
}

function askHover(sessionId) {
  if (!sessionId || HOVER_CACHE.has(sessionId) || !REST) {
    return
  }

  // Marked before the call so two rows for one chat cannot both ask.
  HOVER_CACHE.set(sessionId, { headline: '', open: [], state: 'loading' })

  for (const notify of HOVER_LISTENERS) {
    notify()
  }

  // `light=1` is the bounded tail read: a hover asks whether the turn ended, not
  // for the summary, so it costs a keyset read instead of a transcript scan. No
  // `auto`, so it never spends a model call either.
  const url = `/api/plugins/${ID}/summary?light=1&session_id=${encodeURIComponent(sessionId)}`
  const bridge = (typeof window !== 'undefined' && window.hermesDesktop && window.hermesDesktop.api)
    ? window.hermesDesktop.api({ path: url, timeoutMs: READ_TIMEOUT_MS })
    : REST(`/summary?light=1&session_id=${encodeURIComponent(sessionId)}`, { timeoutMs: READ_TIMEOUT_MS })

  Promise.resolve(bridge)
    .then((answer) => {
      const summary = answer && answer.summary ? answer.summary : null
      const health = answer && answer.health ? answer.health : null

      HOVER_CACHE.set(sessionId, {
        headline: summary ? String(summary.headline || '').trim() : '',
        open: summary && Array.isArray(summary.open) ? summary.open.slice(0, 3) : [],
        state: 'done',
        // A chat that stopped mid-turn is the single most useful thing a hover can
        // say, so it travels with the card rather than only in the pane.
        stopped: Boolean(health && health.attention),
        stoppedDetail: health && health.attention ? String(health.detail || '') : ''
      })
    })
    .catch(() => HOVER_CACHE.set(sessionId, { headline: '', open: [], state: 'failed' }))
    .then(() => {
      for (const notify of HOVER_LISTENERS) {
        notify()
      }
    })
}

function readChoice(storage) {
  const raw = storage.get('model', null)

  if (!raw || typeof raw !== 'object') {
    return { provider: '', name: '' }
  }

  return { provider: String(raw.provider || ''), name: String(raw.name || '') }
}

// ---- the model list --------------------------------------------------------

// With no pick, the pane asks for nothing in particular and the backend uses this
// install's own default model. That is the only default that works on a machine
// this plugin has never seen; the catalog menu behind the pill lists the real
// models and a pick overrides this.
const NO_CHOICE = { label: '', name: '', provider: '' }

// ---- the jump --------------------------------------------------------------

/**
 * Scroll the transcript to one message.
 *
 * The app's own reveal door, not a DOM scroll: the timeline listens for
 * `hermes:timeline-reveal` on the thread viewport, pages in the window holding
 * the row, and lands it with the top-edge auto-page held. A plugin that set
 * scrollTop itself would be paged straight back over.
 *
 * The detail carries the row id always and the message id when there is one: a
 * transcript that has not loaded the row yet resolves `row:<n>`, and one that
 * has matches the id.
 */
function revealMessage(rowId, messageId) {
  if (typeof document === 'undefined') {
    return false
  }

  const viewport = document.querySelector(VIEWPORT_SELECTOR)

  if (!viewport) {
    return false
  }

  let answered = false
  const detail = {
    complete: (ok) => {
      answered = ok === true
    },
    id: messageId ? String(messageId) : `row:${rowId}`,
    rowId: Number(rowId),
    signal: { aborted: false, addEventListener: () => undefined, removeEventListener: () => undefined }
  }

  viewport.dispatchEvent(new CustomEvent(REVEAL_EVENT, { detail }))

  return answered
}

/**
 * Jump to a reference, opening its chat first when that chat is not on screen.
 *
 * A reference always carries a row id, and a message id when the row is a text
 * row. The reveal falls back to `row:<n>`, which the timeline resolves from the
 * row id already in its history window.
 */
function jumpTo(sessionId, reference) {
  const target = String(sessionId || '')

  if (!target || !reference) {
    return
  }

  if (revealMessage(reference.row_id, reference.id)) {
    return
  }

  Promise.resolve(host.openSession(target, { intent: 'in-place' }))
    .then(() => new Promise((resolve) => setTimeout(resolve, 700)))
    .then(() => {
      if (!revealMessage(reference.row_id, reference.id)) {
        host.notify('That message is not in the loaded part of this chat yet.')
      }
    })
    .catch((error) => host.notifyError(error, 'Could not open the chat'))
}

// ---- the routes ------------------------------------------------------------

// The bridge's own budget is a fetch default, not a model budget: a call that
// reads a chat and asks a model to summarise it takes twenty seconds or more, so
// both routes carry a budget of their own. Without it the write succeeds on the
// server, the pane reports a timeout, and the whole pane reads as broken.
//
// The poll needs one as well as the rebuild: ``auto=1`` starts a write server-side
// on the same request, and the route returns without waiting for it, but a chat
// whose store is large still spends real time folding turns before it can answer.
const READ_TIMEOUT_MS = 60000
const REBUILD_TIMEOUT_MS = 240000

function fetchSummary(ctx, sessionId, provider, name) {
  const params = new URLSearchParams({ auto: '1', session_id: sessionId })

  if (provider) {
    params.set('provider', provider)
  }

  if (name) {
    params.set('model', name)
  }

  return ctx.rest(`/summary?${params.toString()}`, { timeoutMs: READ_TIMEOUT_MS })
}

function rebuildSummary(ctx, sessionId, provider, name, profile) {
  return ctx.rest('/summary', {
    body: {
      model: name || undefined,
      profile: profile || undefined,
      provider: provider || undefined,
      reason: 'rebuild',
      session_id: sessionId
    },
    method: 'POST',
    timeoutMs: REBUILD_TIMEOUT_MS
  })
}

// ---- pieces ----------------------------------------------------------------

function RefChip(props) {
  const reference = props.ref
  const labels = {
    command: ['the command', 'terminal'],
    file: ['the file', 'file'],
    message: ['the turn', 'comment-discussion'],
    url: ['the link', 'link']
  }
  const pair = labels[reference.kind] || ['the source', 'link']
  // A bullet with two of the same kind would otherwise draw the same words
  // twice ("the turn" and "the turn"), which spends a row and says nothing. The
  // ordinal is what tells the reader which turn is which, and the article is
  // dropped because "turn 1" reads as a label where "the turn 1" reads as a typo.
  const ordinal = props.repeat ? ` ${props.ordinal}` : ''
  const name = props.repeat ? pair[0].replace(/^the /, '') : pair[0]

  return jsxs('button', {
    'data-ref-kind': reference.kind,
    onClick: () => props.onJump(reference),
    style: {
      ...ROW,
      alignItems: 'center',
      color: T.quiet,
      display: 'inline-flex',
      fontSize: '0.625rem',
      gap: '0.2rem',
      marginTop: '0.125rem',
      maxWidth: '100%',
      width: 'auto'
    },
    title: reference.kind === 'file' ? reference.path : `Jump to ${name}${ordinal}`,
    type: 'button',
    children: [
      jsx(Codicon, { 'aria-hidden': true, name: pair[1], size: '0.65rem' }, 'icon'),
      jsx('span', {
        children: reference.kind === 'file'
          ? String(reference.path).split('/').filter(Boolean).slice(-2).join('/')
          : name + ordinal,
        style: { overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }
      }, 'label')
    ]
  }, `ref-${reference.kind}-${reference.row_id || reference.path || reference.text}`)
}

function Bullet(props) {
  const item = props.item
  const refs = Array.isArray(item.refs) ? item.refs : []

  return jsxs('li', {
    style: { display: 'flex', gap: '0.4rem', listStyle: 'none', margin: 0, padding: 0 },
    children: [
      jsx('span', {
        children: `${props.index + 1}.`,
        style: {
          color: T.quiet,
          flex: 'none',
          fontVariantNumeric: 'tabular-nums',
          fontSize: '0.6875rem',
          paddingTop: '0.0625rem'
        }
      }, 'number'),
      jsxs('div', {
        style: { display: 'flex', flexDirection: 'column', gap: '0.0625rem', minWidth: 0 },
        children: [
          jsx('span', {
            children: item.text,
            style: { color: T.body, fontSize: '0.75rem', lineHeight: 1.45, textWrap: 'pretty' }
          }, 'text'),
          refs.length === 0
            ? null
            : jsx('div', {
              children: refs.map((reference, at) => jsx(RefChip, {
                onJump: props.onJump,
                ordinal: refs.filter((other) => other.kind === reference.kind).indexOf(reference) + 1,
                ref: reference,
                repeat: refs.filter((other) => other.kind === reference.kind).length > 1
              }, `chip-${at}`)),
              style: { display: 'flex', flexWrap: 'wrap', gap: '0.25rem 0.5rem' }
            }, 'refs')
        ]
      }, 'body')
    ]
  })
}

function Section(props) {
  return jsxs('div', {
    'data-summary-section': props.title,
    style: { display: 'flex', flexDirection: 'column', gap: '0.375rem' },
    children: [
      jsx(PanelSectionLabel, { children: props.title }, 'section-label'),
      props.children
    ]
  })
}

/**
 * The pane header.
 *
 * The app's `PanelHeader` is built for an overlay card: `pr-8` reserves room for
 * a close button a pane does not have, its actions cannot shrink, and its `mb-3`
 * is dead space. In a 20rem column those three cost 44px and push the controls
 * past the pane's edge. This draws the same three things at the pane's own size.
 */
/**
 * The pane header: controls only.
 *
 * There is no title here because the pane's own TAB says it, one line above, in
 * the strip's label: "SUMMARY". A note icon and the word "Summary" restated what
 * the reader had just clicked, and cost a line of a 20rem column to do it. The
 * status line below already carries the running dot and the words that go with
 * it, so nothing is lost by dropping the heading.
 *
 * Drawn here rather than through the app's `PanelHeader`, whose markup is built
 * for an overlay card: `pr-8` reserves room for a close button a pane does not
 * have, its actions cannot shrink, and its `mb-3` is dead space above the
 * headline.
 */
function Head(props) {
  // Hoisted: a `jsxs` inside another call's props is where a source check for
  // argument shape loses the plot.
  const controls = jsxs('div', {
    style: {
      alignItems: 'center',
      display: 'flex',
      flex: '1 1 auto',
      gap: '0.25rem',
      justifyContent: 'flex-end',
      minWidth: 0
    },
    children: [
      jsx(ModelPicker, {
        busy: props.busy,
        onToggle: props.onToggleModels,
        open: props.modelsOpen,
        picked: props.picked
      }, 'model'),
      jsx(Button, {
        disabled: props.busy,
        onClick: props.onRebuild,
        size: 'xs',
        style: { flex: 'none' },
        variant: 'ghost',
        children: 'Rebuild'
      }, 'rebuild')
    ]
  }, 'actions')

  // The menu is a POPOVER, not a block in the flow.
  //
  // Drawn inside the body it pushed the headline down every time it opened, so
  // opening the model list moved the summary out from under the reader's cursor.
  // Anchored here, absolutely, it covers the summary instead, which is what a
  // picker does everywhere else in the app.
  return jsxs('div', {
    'data-panel': 'header',
    'data-summary-header': '1',
    style: {
      alignItems: 'center',
      display: 'flex',
      flex: 'none',
      gap: '0.25rem',
      justifyContent: 'flex-end',
      minWidth: 0,
      // The body's own left inset so the controls line up with the text below,
      // and a top inset so the pill is not jammed against the tab strip.
      padding: '0.375rem 0.125rem 0.25rem 0.625rem',
      position: 'relative'
    },
    children: [
      controls,
      props.modelsOpen
        ? jsx('div', {
          style: {
            left: '0.625rem',
            position: 'absolute',
            right: '0.125rem',
            top: 'calc(100% + 0.125rem)',
            zIndex: 20
          },
          children: jsx(ModelMenu, {
            onClose: props.onToggleModels,
            onPick: props.onPick,
            picked: props.picked
          })
        }, 'model-popover')
        : null
    ]
  }, 'header-wrap')
}

/**
 * The model list, drawn INSIDE the pane.
 *
 * Two reasons it is not a floating panel over the header:
 *
 *   - A 17rem panel anchored to a 7rem trigger in a 20rem pane cannot fit. In the
 *     live app it spilled 94px past the pane's left edge and covered the headline,
 *     which reads as the pane overlapping itself.
 *   - The pane is a column in a strip, not a page. A list that expands the pane's
 *     own flow pushes nothing else around and cannot land outside it.
 *
 * The catalog is the app's own: `model.options` over the gateway RPC, the same
 * read the composer's menu makes. It is fetched when the pane mounts, not when
 * the menu opens, because provider discovery takes seconds on a busy gateway and
 * a menu that says "reading the catalog" for ten seconds reads as broken.
 */
function ModelMenu(props) {
  const [search, setSearch] = useState('')
  const picked = props.picked

  const catalog = useQuery({
    queryFn: () => host.request('model.options', {}, 120000),
    queryKey: ['session-summary-models'],
    retry: false,
    staleTime: 300000
  })

  const groups = useMemo(() => {
    const rows = (catalog.data && Array.isArray(catalog.data.providers)) ? catalog.data.providers : []
    const needle = search.trim().toLowerCase()
    const out = []

    for (const provider of rows) {
      const slug = String(provider.slug || provider.provider || '')
      const models = (Array.isArray(provider.models) ? provider.models : [])
        .map((item) => (typeof item === 'string' ? item : (item.model || item.name || item.id || '')))
        .filter((name) => name && (!needle || String(name).toLowerCase().includes(needle)))

      if (slug && models.length > 0) {
        out.push({ models, slug })
      }
    }

    return out
  }, [catalog.data, search])

  // Hoisted out of the render below: a `jsxs` inside a `.map` inside a `jsx`
  // argument list is where a reader loses the shape of the call, and where a
  // source check for keys cannot follow it.
  const rows = []

  for (const group of groups) {
    const models = []

    for (const name of group.models) {
      const chosen = name === picked.name && group.slug === picked.provider

      models.push(jsx('button', {
        'data-model-row': `${group.slug}:${name}`,
        onClick: () => {
          props.onPick({ model: name, provider: group.slug })
          props.onClose()
        },
        style: {
          ...ROW,
          background: chosen ? 'var(--ui-row-active-background, rgba(128,128,128,0.12))' : 'transparent',
          borderRadius: '0.25rem',
          color: chosen ? T.text : T.body,
          fontSize: '0.6875rem',
          fontWeight: chosen ? 600 : 400,
          overflow: 'hidden',
          padding: '0.2rem 0.3rem',
          textOverflow: 'ellipsis',
          whiteSpace: 'nowrap'
        },
        title: name,
        type: 'button',
        children: name
      }, `${group.slug}-${name}`))
    }

    rows.push(jsxs('div', {
      style: { display: 'flex', flexDirection: 'column', gap: '0.0625rem' },
      children: [
        jsx('span', {
          children: group.slug,
          style: { color: T.quiet, fontSize: '0.5625rem', padding: '0.125rem 0.3rem', textTransform: 'uppercase' }
        }, 'label'),
        models
      ]
    }, group.slug))
  }

  const note = (text, colour) => jsx('span', {
    children: text,
    style: { color: colour || T.quiet, fontSize: '0.625rem', padding: '0.2rem 0.3rem' }
  })

  return jsxs('div', {
    'data-model-menu': '1',
    style: {
      // Opaque: this is a popover over the summary, not a panel beside it.
      background: 'var(--ui-bg-elevated, var(--background))',
      border: `1px solid ${T.border}`,
      borderRadius: '0.375rem',
      boxShadow: '0 8px 24px rgba(0,0,0,0.16)',
      display: 'flex',
      flexDirection: 'column',
      gap: '0.125rem',
      maxHeight: '18rem',
      overflowY: 'auto',
      padding: '0.25rem'
    },
    children: [
      jsx('input', {
        'aria-label': 'Search models',
        autoFocus: true,
        onChange: (event) => setSearch(event.target.value),
        placeholder: 'Search models',
        style: {
          background: 'transparent',
          border: `1px solid ${T.border}`,
          borderRadius: '0.25rem',
          color: T.text,
          font: 'inherit',
          fontSize: '0.6875rem',
          padding: '0.2rem 0.3rem',
          width: '100%'
        },
        value: search
      }, 'search'),
      catalog.isLoading ? note('Reading the catalog') : null,
      catalog.error ? note('Could not read the model catalog.', 'var(--destructive)') : null,
      rows.length === 0 && !catalog.isLoading && !catalog.error ? note('No models match.') : null,
      rows
    ]
  })
}

/**
 * A model name in a 7rem trigger.
 *
 * Long model names often differ at the END (`vendor-model-a-uncensored` against
 * `vendor-model-a`), and every row shares the leading family, so the
 * label keeps the trailing segments that tell them apart.
 */
function shortName(name) {
  const text = String(name || '').trim()

  if (text.length <= 18) {
    return text
  }

  // Long names differ at the END (`vendor-model-a-uncensored`
  // against `...-flash`), and the leading family is shared by every row. So the
  // label keeps the trailing segments that distinguish them, not the head that
  // repeats: `uncensored` says which model this is, `vendor-model...` does
  // not.
  const parts = text.split(/[-/]/)
  let tail = parts[parts.length - 1]

  for (let at = parts.length - 2; at >= 0; at -= 1) {
    const grown = `${parts[at]}-${tail}`

    if (grown.length > 18) {
      break
    }

    tail = grown
  }

  return tail
}

/**
 * The model picker.
 *
 * The CATALOG is the app's own: `model.options` over the gateway RPC is the read
 * the composer's menu makes, so this pane cannot offer a model the app does not
 * have. The PANEL around it is drawn here, because the app's menu is a Radix
 * dropdown that portals to the document body, and this pane polls: the portal is
 * torn down between the press and the release, and a menu that never stays open
 * cannot be used or tested.
 *
 * The choice means "this pane's summary model": nothing is written to the
 * session, so the chat keeps its own model.
 */
/**
 * The model trigger. The MENU is not drawn here: it belongs in the pane's own
 * flow (see `ModelMenu`), because a floating panel anchored to a 7rem button in
 * a 20rem pane spills over the headline and off the left edge.
 */
function ModelPicker(props) {
  const picked = props.picked

  return jsx('button', {
    'aria-expanded': props.open ? 'true' : 'false',
    'aria-haspopup': 'menu',
    'data-model-trigger': '1',
    disabled: props.busy,
    onClick: props.onToggle,
    style: {
      ...ROW,
      alignItems: 'center',
      border: `1px solid ${T.border}`,
      borderRadius: '0.375rem',
      color: props.open ? T.text : T.body,
      display: 'inline-flex',
      // HUGS ITS LABEL. A pill sized to the row leaves a wide empty border either
      // side of a short name, which reads as a text field with nothing in it. It
      // still shrinks when the pane narrows, so Rebuild keeps its space.
      flex: '0 1 auto',
      fontSize: '0.6875rem',
      gap: '0.25rem',
      maxWidth: '100%',
      minWidth: 0,
      padding: '0.125rem 0.3rem',
      width: 'auto'
    },
    title: picked.name || 'This install\'s default model',
    type: 'button',
    children: [
      jsx('span', {
        children: picked.name ? shortName(picked.name) : 'Default model',
        // `minWidth: 0` is what lets this shrink: a flex child's default floor is
        // its content, so a nowrap label would make the pill wider than the pane.
        style: { minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }
      }, 'label'),
      jsx(Codicon, { 'aria-hidden': true, name: props.open ? 'chevron-up' : 'chevron-down', size: '0.7rem' }, 'caret')
    ]
  })
}

/**
 * A boundary for the model menu alone.
 *
 * The menu fetches its own catalog, and a rejected fetch is re-thrown while it
 * renders. Under the pane's own boundary that would blank the entire summary
 * because the catalog was cold: the pill should degrade on its own, so the
 * reader still gets the headline, the bullets and the files.
 */
class MenuBoundary extends Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }

  static getDerivedStateFromError(error) {
    return { error }
  }

  render() {
    if (this.state.error === null) {
      return this.props.children
    }

    return jsx('button', {
      children: 'Could not list models. Try again.',
      onClick: () => this.setState({ error: null }),
      style: {
        ...ROW,
        color: T.quiet,
        fontSize: '0.625rem',
        padding: '0.5rem 0.625rem',
        width: 'auto'
      },
      type: 'button'
    })
  }
}

/**
 * One status line, one dot.
 *
 * The pane used to say "working" in the header and "writing now" in the status
 * line, which is one fact told twice in two vocabularies. There is now one dot,
 * painted with the app's own `StatusDot` in the same tones its session rows use,
 * and a handful of words. A dot the reader already knows from the sidebar needs
 * no legend.
 *
 *   working  good                a model call is running right now
 *   current  good                the summary matches the chat
 *   behind   warn                the chat has moved since it was written
 *   none     muted               nothing written yet
 *   failed   bad                 the read itself failed
 */
function statusOf(props) {
  if (props.error) {
    return { tone: 'bad', words: 'Could not read the summary' }
  }

  const data = props.data

  if (!data) {
    return { tone: 'muted', words: props.loading ? 'Reading the chat' : '' }
  }

  if (data.writing) {
    return { tone: 'good', words: 'Writing a summary', working: true }
  }

  // HEALTH OUTRANKS EVERYTHING about the summary's own freshness.
  //
  // "This turn stopped" is a fact about the CHAT, and a chat that died is worth
  // more of the reader's attention than a summary that is a few turns out of
  // date. It comes before the summary checks so it is answered even for a chat
  // with no summary at all: the turn that died before it was ever summarised is
  // exactly the one nobody would otherwise notice.
  const health = data.health || null

  if (health && health.attention) {
    const what = health.blocked_on && health.blocked_on.length
      ? ` on ${health.blocked_on.join(', ')}`
      : ''

    return {
      detail: health.detail,
      tone: 'warn',
      words: `Stopped${what}`,
      when: ''
    }
  }

  const summary = data.summary
  const freshness = data.freshness || {}

  if (!summary) {
    return { tone: 'muted', words: 'Not written yet' }
  }

  const when = summary.written_at ? relativeTime(Number(summary.written_at) * 1000) : ''
  const behind = freshness.state === 'behind' && freshness.new_turns
  const quoted = summary.source === 'extractive'

  if (behind) {
    return { behind: true, tone: 'warn', when, words: `${freshness.new_turns} new turn${freshness.new_turns === 1 ? '' : 's'}` }
  }

  return { quoted, tone: 'good', when, words: quoted ? 'From the chat itself' : '' }
}

function StatusLine(props) {
  const status = statusOf(props)

  if (!status.words && !status.when) {
    return null
  }

  return jsxs('span', {
    // A failed read is an alert, not a status: it is the one line in this pane
    // that asks to be heard rather than merely glanced at.
    role: props.error ? 'alert' : 'status',
    style: { alignItems: 'center', display: 'inline-flex', flexWrap: 'wrap', gap: '0.3rem', minWidth: 0 },
    children: [
      jsx(StatusDot, { style: { flex: 'none' }, tone: status.tone }, 'dot'),
      jsx('span', {
        children: status.words,
        style: { color: status.tone === 'bad' ? 'var(--destructive)' : T.body, fontSize: '0.6875rem' }
      }, 'words'),
      status.when && !status.behind
        ? jsx('span', {
          // The separator joins two facts; with no words above it there is
          // nothing to join, and a leading middle dot reads as a typo.
          children: status.words ? `\u00b7 ${status.when}` : status.when,
          style: { color: T.quiet, fontSize: '0.6875rem' }
        }, 'when')
        : null,
      props.error
        ? jsx('button', {
          children: 'Retry',
          onClick: props.onRetry,
          style: { ...ROW, color: T.body, textDecoration: 'underline', width: 'auto' },
          type: 'button'
        }, 'retry')
        : null,
      // What actually happened, so "Stopped" is a diagnosis and not a mood.
      status.detail
        ? jsx('span', {
          'data-summary-health': '1',
          children: status.detail,
          style: { color: T.quiet, fontSize: '0.625rem', width: '100%' }
        }, 'detail')
        : null
    ]
  })
}

// ---- the pane --------------------------------------------------------------

function SummaryPane(props) {
  const ctx = props.ctx
  const sessionId = useValue($session)
  const profile = useValue($profile)
  const picked = useValue($model)
  const [busy, setBusy] = useState(false)
  // The model menu expands the pane's own flow rather than floating over it.
  const [models, setModels] = useState(false)
  const hoverCards = useValue($hoverCards)
  // Folded until asked. Remembered per session so a reader who opens it once
  // does not have to open it again on the next poll.
  const [shown, setShown] = useState(false)

  // The trigger's own words. The app's menu fetches the real catalog and marks
  // the current row, so this only has to name what is in use; an empty pick is
  // the house default, which is a real model with a real name.
  const pickedRow = useMemo(() => {
    if (!picked.provider && !picked.name) {
      return NO_CHOICE
    }

    return { label: picked.name, name: picked.name, provider: picked.provider }
  }, [picked.name, picked.provider])

  const enabled = Boolean(sessionId)
  const query = useQuery({
    enabled,
    queryFn: () => fetchSummary(ctx, sessionId, picked.provider, picked.name),
    queryKey: ['session-summary', sessionId, picked.provider, picked.name],
    // The store this reads is shared with every worker and cron on the node, and
    // its writer refuses for a moment under load. Two quick retries turn that
    // blip into a slightly late answer instead of "Could not read the summary".
    // The pane also keeps the last good summary on screen meanwhile (below), so a
    // single failure never blanks a summary the reader was just reading.
    retry: 2,
    retryDelay: (attempt) => Math.min(400 * (attempt + 1), 2000),
    staleTime: POLL_MS
  })

  // A slow poll while the chat is on screen: the pane follows the chat with no
  // socket, and the backend decides whether the answer needs a write.
  const refetch = query.refetch
  useEffect(() => {
    if (!enabled) {
      return undefined
    }

    const timer = setInterval(() => {
      void refetch()
    }, POLL_MS)

    return () => clearInterval(timer)
  }, [enabled, refetch])

  const rebuild = useCallback(() => {
    if (!enabled) {
      return
    }

    setBusy(true)
    rebuildSummary(ctx, sessionId, picked.provider, picked.name, profile)
      .then(() => refetch())
      .catch((error) => host.notifyError(error, 'The summary could not be written'))
      .then(() => setBusy(false))
  }, [ctx, enabled, picked.name, picked.provider, profile, refetch, sessionId])

  // What a choice in the app's own model menu means here: this pane's model.
  // Nothing is written to the session, so the chat keeps its own.
  const pick = useCallback((row) => {
    const choice = { name: row.model, provider: row.provider }

    $model.set(choice)
    ctx.storage.set('model', choice)
  }, [ctx])

  const onJump = useCallback((reference) => {
    jumpTo(sessionId, reference)
  }, [sessionId])

  // The last answer that arrived. A failed poll keeps it on screen: the pane's
  // job is to show what it last knew, and a red line is enough to say the latest
  // read did not land.
  const lastGood = useRef(null)

  if (query.data) {
    lastGood.current = query.data
  }

  const data = query.data || lastGood.current || null

  const summary = data && data.summary ? data.summary : null
  const failing = Boolean(query.error) && !query.data
  const body = []

  if (!enabled) {
    body.push(jsx(PanelEmpty, {
      children: 'Open a chat and its summary appears here.'
    }, 'empty'))
  } else {
    body.push(jsxs('div', {
      style: { display: 'flex', flexDirection: 'column', gap: '0.25rem' },
      children: [
        jsx('p', {
          children: summary
            ? (summary.headline || '')
            : (data && data.writing ? 'Writing the first summary of this chat.' : 'No summary of this chat yet.'),
          style: {
            // Primary tone at 0.9375rem bold against body text at secondary tone
            // and 0.75rem: two independent signals, so the headline reads as a
            // title rather than the first paragraph.
            color: summary ? T.text : T.quiet,
            fontSize: summary ? '0.9375rem' : '0.75rem',
            fontWeight: summary ? 600 : 400,
            lineHeight: 1.35,
            margin: 0,
            textWrap: 'pretty'
          }
        }, 'headline'),
        jsx(StatusLine, {
          data,
          error: failing ? query.error : null,
          loading: query.isLoading,
          onRetry: () => refetch()
        }, 'status')
      ]
    }, 'head'))

    if (summary && summary.bullets && summary.bullets.length) {
      const count = summary.bullets.length
      // Hoisted out of the element below: a `.map()` with commas inside a `jsx`
      // argument list is where a reader loses the shape of the call.
      const rows = summary.bullets.map((item, at) => jsx(Bullet, { index: at, item, onJump }, `bullet-${at}`))

      // Collapsed by default. A summary is for scanning: the headline and the
      // open items are what a reader comes back for, and eight referenced
      // bullets are the detail behind them, opened when wanted.
      body.push(jsxs('div', {
        'data-summary-section': 'What happened',
        style: { display: 'flex', flexDirection: 'column', gap: '0.375rem' },
        children: [
          jsx('button', {
            'aria-expanded': shown ? 'true' : 'false',
            onClick: () => setShown((was) => !was),
            style: {
              ...ROW,
              alignItems: 'center',
              color: T.quiet,
              display: 'flex',
              gap: '0.25rem',
              width: 'auto'
            },
            type: 'button',
            children: [
              jsx(Codicon, {
                'aria-hidden': true,
                name: shown ? 'chevron-down' : 'chevron-right',
                size: '0.7rem'
              }, 'caret'),
              jsx(PanelSectionLabel, { children: 'What happened' }, 'label'),
              jsx('span', {
                children: String(count),
                style: { color: T.quiet, fontSize: '0.625rem', fontVariantNumeric: 'tabular-nums' }
              }, 'count')
            ]
          }, 'toggle'),
          shown
            // The gap clears one line of the list's own text (17px), so a bullet
            // binds to the reference chips above it rather than to the bullet
            // below it, and the list reads downwards in blocks.
            ? jsx('ol', {
              children: rows,
              style: { display: 'flex', flexDirection: 'column', gap: '1.125rem', margin: 0, padding: 0 }
            }, 'list')
            : null
        ]
      }, 'bullets'))
    }

    if (summary && summary.open && summary.open.length) {
      body.push(jsx(Section, {
        children: jsx('ul', {
          children: summary.open.map((text, at) => jsx('li', {
            children: text,
            style: { color: T.body, fontSize: '0.75rem', lineHeight: 1.45, textWrap: 'pretty' }
          }, `open-${at}`)),
          style: {
            display: 'flex',
            flexDirection: 'column',
            gap: '0.3125rem',
            listStyle: 'disc',
            margin: 0,
            paddingLeft: '1rem'
          }
        }, 'list'),
        title: 'Open'
      }, 'open'))
    }

    if (summary && summary.files && summary.files.length) {
      body.push(jsx(Section, {
        children: jsx('div', {
          children: summary.files.map((item, at) => jsxs('button', {
            'data-summary-file': item.path,
            onClick: () => {
              if (item.refs && item.refs[0]) {
                onJump(item.refs[0])
              }
            },
            style: {
              ...ROW,
              borderBottom: `1px solid ${T.border}`,
              color: T.body,
              display: 'flex',
              flexDirection: 'column',
              gap: '0.0625rem',
              padding: '0.25rem 0'
            },
            title: item.path,
            type: 'button',
            children: [
              jsx('span', {
                children: String(item.path).split('/').filter(Boolean).slice(-2).join('/'),
                style: {
                  fontFamily: 'var(--font-mono, ui-monospace, monospace)',
                  fontSize: '0.6875rem',
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap'
                }
              }, 'path'),
              item.note
                ? jsx('span', { children: item.note, style: { color: T.quiet, fontSize: '0.625rem' } }, 'note')
                : null
            ]
          }, `file-${at}`)),
          style: { display: 'flex', flexDirection: 'column' }
        }, 'rows'),
        title: 'Files'
      }, 'files'))
    }

    if (summary && summary.turns && summary.turns.dropped) {
      body.push(jsx('span', {
        children: `Read ${summary.turns.kept} of ${summary.turns.total} turns. The rest is in the chat.`,
        style: { color: T.quiet, fontSize: '0.625rem' }
      }, 'fold'))
    }

    // The hover card's switch, at the foot where a setting belongs: it changes
    // the SIDEBAR, not this pane, so it lives under the content rather than at
    // the top where every reader would meet it before the summary itself.
    body.push(jsxs('div', {
      style: { alignItems: 'center', display: 'flex', gap: '0.375rem', paddingTop: '0.125rem' },
      children: [
        jsx('button', {
          'aria-checked': hoverCards ? 'true' : 'false',
          'data-hover-toggle': '1',
          onClick: () => {
            const next = !hoverCards
            $hoverCards.set(next)
            ctx.storage.set('hoverCards', next)
          },
          role: 'switch',
          style: {
            ...ROW,
            alignItems: 'center',
            background: hoverCards ? 'var(--ui-accent)' : 'var(--ui-stroke-tertiary, rgba(128,128,128,0.3))',
            borderRadius: '999px',
            display: 'inline-flex',
            flex: 'none',
            height: '0.75rem',
            padding: '0.09375rem',
            transition: 'background 120ms',
            width: '1.375rem'
          },
          title: hoverCards ? 'Hide the hover card in the session list' : 'Show a summary when a session row is hovered',
          type: 'button',
          children: jsx('span', {
            style: {
              background: 'var(--ui-bg-elevated, #fff)',
              borderRadius: '999px',
              display: 'block',
              height: '0.5625rem',
              marginLeft: hoverCards ? '0.625rem' : 0,
              transition: 'margin 120ms',
              width: '0.5625rem'
            }
          }, 'knob')
        }, 'switch'),
        jsx('span', {
          children: 'Summary on hover in the session list',
          style: { color: T.quiet, fontSize: '0.625rem' }
        }, 'label')
      ]
    }, 'hover-setting'))
  }

  return jsxs('div', {
    'data-session-summary': summary ? (summary.source || 'none') : 'none',
    style: {
      display: 'flex',
      flexDirection: 'column',
      height: '100%',
      minHeight: 0,
      overflow: 'hidden',
      width: '100%'
    },
    children: [
      jsx(Head, {
        busy,
        modelsOpen: models,
        onPick: pick,
        onRebuild: rebuild,
        onToggleModels: () => setModels((was) => !was),
        picked: pickedRow,
        profile,
        sessionId
      }, 'head'),
      jsx('div', {
        children: body,
        style: {
          display: 'flex',
          flexDirection: 'column',
          // Sections bind downwards: the gap is a line of the pane's own text, so
          // a section reads as belonging to what is above it. The bottom pad is
          // one line, not two, because the last section is the end of the pane.
          gap: '0.625rem',
          minHeight: 0,
          overflowY: 'auto',
          padding: '0.5rem 0.625rem 0.625rem'
        }
      }, 'body')
    ]
  })
}


// ---- the sidebar hover card ------------------------------------------------

/**
 * A summary on hover, in the session list.
 *
 * What a reader wants while scanning the sidebar is the ONE line that says what a
 * chat came to, and what is still open in it. Not the bullets: those are the pane's
 * job, and eight of them in a hover card is a wall.
 *
 * It is a decoration on the row, not a replacement for it: the app's own
 * `sessionRow.trailing` slot renders inside the row, which carries `relative`, and
 * a card that is absolutely positioned cannot move the row's layout. Hover is CSS
 * (`group-hover` on the row's own class) with a small delay, so sweeping the list
 * does not strobe a card under the cursor.
 *
 * The data is the same stored summary the pane reads, so this costs one cheap GET
 * over an answer that already exists. A chat with no summary yet shows nothing at
 * all rather than a card saying it has none: on hover, silence is the honest state.
 */
function HoverCard(props) {
  const sessionId = props.sessionId
  const [, bump] = useState(0)
  const state = hoverState(sessionId)

  // Which row is under the pointer. The card is drawn INSIDE its own row, so a
  // CSS rule on the row can reveal it, and nothing about opening it can move the
  // list.
  useEffect(() => {
    const notify = () => bump((was) => was + 1)
    HOVER_LISTENERS.add(notify)

    return () => {
      HOVER_LISTENERS.delete(notify)
    }
  }, [])

  const ask = useCallback(() => {
    askHover(sessionId)
  }, [sessionId])

  // PREFETCH. A hover used to pay the whole read: the card appeared at once but its
  // text arrived a beat later, so a quick sweep of the list read as broken. Rows
  // fetch as soon as they mount, in list order, one at a time with a short stagger
  // so a long list does not open thirty requests at once.
  useEffect(() => {
    if (!sessionId || HOVER_CACHE.has(sessionId)) {
      return undefined
    }

    const delay = Math.min(PREFETCH_LIMIT, PREFETCH_QUEUE.size) * PREFETCH_STAGGER_MS
    const timer = setTimeout(() => {
      PREFETCH_QUEUE.delete(sessionId)
      askHover(sessionId)
    }, delay)
    PREFETCH_QUEUE.add(sessionId)

    return () => {
      clearTimeout(timer)
      PREFETCH_QUEUE.delete(sessionId)
    }
  }, [sessionId])

  // The row's own text is wrapped in a marquee span the app stacks above any
  // sibling overlay, so a hit layer inside the row is buried and the pointer never
  // reaches it. Bind to the ROW instead: it is the element the pointer is actually
  // over, and leave a hit layer only as a fallback for rows the seam mounts into
  // separately.
  const anchor = useRef(null)
  useEffect(() => {
    const node = anchor.current
    if (!node) {
      return undefined
    }

    // Bind to the ROW, and find it by geometry rather than by a class name: the row
    // carries no `.group` and no `data-session-row`, it is a bare `div` holding a
    // full-width button (verified by walking the live DOM). `mouseenter` does not
    // bubble, so listening on the tiny wrapper the slot mounts into never fired for
    // a pointer over the title. `mouseover` bubbles, so one listener on the row
    // sees the pointer wherever it is inside it.
    let row = node.parentElement
    while (row && row.getBoundingClientRect().width < 80) {
      row = row.parentElement
    }
    if (!row) {
      return undefined
    }

    // The stylesheet needs to name this row, and the app gives it no stable class.
    row.setAttribute('data-summary-hover-row', '1')
    row.addEventListener('mouseover', ask)
    row.addEventListener('focusin', ask)

    return () => {
      row.removeEventListener('mouseover', ask)
      row.removeEventListener('focusin', ask)
      row.removeAttribute('data-summary-hover-row')
    }
  }, [ask])

  if (!state) {
    // The hover target, and it must cost the row NOTHING.
    //
    // This used to be `flex: 1 1 0`, which made the probe a flex ITEM competing
    // with the row's own title for the free space, so titles truncated with an
    // ellipsis while the row still had room. A decoration may not take a pixel.
    //
    // The wrapper is `display: contents`: it generates no box at all, so it is not
    // a flex item, costs no `gap`, and cannot widen or shrink the row. The hit
    // layer inside it IS a box, absolutely positioned against the row, so the
    // pointer has something to land on.
    return jsx('span', {
      'aria-hidden': true,
      'data-summary-hover': 'probe',
      ref: anchor,
      // `display: contents` generates no element for the ref to hold, so this is a
      // zero-size box whose own gap is cancelled: the ref resolves and the row's
      // title still loses nothing.
      style: { flex: '0 0 auto', height: 0, marginLeft: '-0.5rem', width: 0 }
    })
  }

  // While the answer is in flight the card still appears, with a quiet line, so a
  // hover answers the pointer immediately. A card that materialised a second late
  // read as a broken hover.
  const loading = state.state === 'loading'

  if (!loading && !state.headline && !state.stopped) {
    return null
  }

  const rows = []

  for (const [at, text] of (state.open || []).entries()) {
    rows.push(jsx('div', {
      style: {
        color: T.body,
        display: '-webkit-box',
        fontSize: '0.6875rem',
        lineHeight: 1.35,
        overflow: 'hidden',
        paddingLeft: '0.75rem',
        position: 'relative',
        textWrap: 'pretty',
        WebkitBoxOrient: 'vertical',
        WebkitLineClamp: 2
      },
      children: [
        jsx('span', {
          'aria-hidden': true,
          children: '\u2022',
          style: { color: T.quiet, left: 0, position: 'absolute', top: 0 }
        }, 'dot'),
        text
      ]
    }, `open-${at}`))
  }

  return jsx('span', {
    'data-summary-hover': 'card',
    // `display: contents` again: no box, so the row's flex line is untouched and
    // the absolutely positioned card below resolves against the ROW.
    style: { display: 'contents' },
    children: jsxs('div', {
      'data-summary-hover-card': '1',
      className: 'summary-hover-card',
      style: {
        // Anchored to the ROW's box: the card's top edge sits on the row's bottom
        // edge and its width follows the row, so it reads as belonging to that row.
        background: 'var(--ui-bg-elevated, var(--background))',
        border: '1px solid var(--ui-stroke-secondary, rgba(128,128,128,0.34))',
        borderRadius: '0.5rem',
        // A card over a list needs a shadow that separates it from the rows it
        // covers. A soft one read as a pasted-on white block.
        boxShadow: '0 6px 20px rgba(0,0,0,0.16), 0 1px 3px rgba(0,0,0,0.10)',
        boxSizing: 'border-box',
        flexDirection: 'column',
        gap: '0.375rem',
        // Sized to the ROW, not to the slot's wrapper. The wrapper is `div.pl-2`
        // (204px) while the row is 232px, so percentage widths and `left/right`
        // resolve against the wrong box. The row's own inset from the sidebar edge
        // is 10px and the card keeps 4px inside it: 224px on a 232px row.
        left: '0.25rem',
        padding: '0.4375rem 0.5rem',
        pointerEvents: 'none',
        position: 'absolute',
        // Measured against the row, not the wrapper. The slot's wrapper is
        // `div.pl-2` at 204px while the row is 232px, and a percentage here
        // resolves against a box that is neither (a calc on 100% measured 252px),
        // so the card is sized in the same units the row is: the sidebar's row is
        // 232px wide and the card keeps 4px inside each edge.
        width: '14rem',
        maxWidth: 'calc(100vw - 3rem)',
        // `top: 100%` is the row's own height, so the card's top edge lands on the
        // row's bottom edge whatever the row measures. A magic offset (0.8125rem)
        // put it 13px ABOVE that edge and sliced the row's own label.
        top: '100%',
        // The card is exactly the row's width with equal insets, at any sidebar
        // size: a fixed 15.25rem overflowed a narrow sidebar (244px of card over a
        // 204px row) and left a 4px gap on one side.
        // `z-index: 40` does not win on its own: the card is inside the row's own
        // `div.relative z=2`, which creates a stacking context, so a LATER sibling
        // row (also z=2) paints over it and that row's title and timestamp showed
        // through the card. The row itself is lifted while hovered, which is where
        // the stacking has to happen.
        zIndex: 40
      },
      children: [
        state.stopped
          ? jsxs('div', {
            style: { alignItems: 'center', display: 'flex', gap: '0.3125rem' },
            children: [
              jsx('span', {
                'aria-hidden': true,
                style: {
                  background: '#f59e0b',
                  borderRadius: '999px',
                  flex: 'none',
                  height: '0.3125rem',
                  width: '0.3125rem'
                }
              }, 'mark'),
              jsx('span', {
                children: 'Stopped mid-turn',
                style: {
                  color: T.text,
                  fontSize: '0.5625rem',
                  fontWeight: 600,
                  letterSpacing: '0.04em',
                  textTransform: 'uppercase'
                }
              }, 'word')
            ]
          }, 'stopped')
          : null,
        loading
          ? jsx('span', {
            children: 'Reading the chat',
            style: { color: T.quiet, fontSize: '0.625rem' }
          }, 'loading')
          : null,
        state.headline
          ? jsx('span', {
            children: state.headline,
            style: {
              color: T.text,
              fontSize: '0.75rem',
              fontWeight: 600,
              lineHeight: 1.3,
              textWrap: 'pretty'
            }
          }, 'headline')
          : null,
        state.stopped && state.stoppedDetail
          ? jsx('span', {
            children: state.stoppedDetail,
            style: { color: T.body, fontSize: '0.625rem', lineHeight: 1.35, textWrap: 'pretty' }
          }, 'detail')
          : null,
        // The open items, with a mark that says what they are without a heading
        // row: a label above two bullets cost a whole line of a small card.
        rows.length === 0
          ? null
          : jsx('div', {
            style: {
              borderTop: `1px solid ${T.border}`,
              display: 'flex',
              flexDirection: 'column',
              gap: '0.3125rem',
              paddingTop: '0.3125rem'
            },
            children: rows
          }, 'open')
      ]
    })
  })
}

// ---- the boundary ----------------------------------------------------------

/**
 * The pane's own error boundary: a bug here must not read as a broken app, and
 * must say which pane failed and with what. Plain elements only, because an SDK
 * name this build lacks is one of the faults it is for.
 */
class Boundary extends Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }

  static getDerivedStateFromError(error) {
    return { error }
  }

  render() {
    if (this.state.error === null) {
      return this.props.children
    }

    return jsxs('div', {
      role: 'alert',
      style: { display: 'flex', flexDirection: 'column', gap: '0.375rem', padding: '0.75rem' },
      children: [
        jsx('span', {
          children: 'The summary pane could not draw.',
          style: { color: 'var(--destructive)', fontSize: '0.75rem' }
        }, 'words'),
        jsx('span', {
          children: String((this.state.error && this.state.error.message) || this.state.error),
          style: { color: T.quiet, fontSize: '0.625rem' }
        }, 'detail'),
        jsx('button', {
          children: 'Try again',
          onClick: () => this.setState({ error: null }),
          style: { ...ROW, color: T.accent, fontSize: '0.6875rem', textDecoration: 'underline', width: 'auto' },
          type: 'button'
        }, 'retry')
      ]
    })
  }
}

// ---- plugin ----------------------------------------------------------------

// What the shipped behaviour is pinned on: the reveal event, the viewport, the
// poll, and the chord. A source test reads these, so a silent default change
// has to touch the test too.
export const CONTRACT = { OPEN_COMBO, POLL_MS, REVEAL_EVENT, VIEWPORT_SELECTOR }

// The hover card, exported so a harness can render it on its own and measure it,
// with a switch that makes it ask for its summary without a cursor to hover.
export { HoverCard }
export const CONTRACT_HOVER = { HOVER_CSS, seedHover: (sessionId, state) => HOVER_CACHE.set(sessionId, state) }

export default {
  id: ID,
  name: 'Session Summary',
  description: 'A summary of the chat you are in, beside the files, with a link on every bullet that jumps to the message it came from.',
  register(ctx) {
    const stored = readChoice(ctx.storage)

    $model.set(stored)
    REST = ctx.rest
    // ON unless the reader has turned it off. `!== false` reads a missing key as
    // the default instead of as an opt-out.
    $hoverCards.set(ctx.storage.get('hoverCards', true) !== false)

    // One stylesheet for the hover reveal. Injected here rather than in a render
    // so it exists once, however many rows mount.
    if (typeof document !== 'undefined' && !document.getElementById('session-summary-css')) {
      const style = document.createElement('style')
      style.id = 'session-summary-css'
      style.textContent = HOVER_CSS
      document.head.appendChild(style)
      ctx.onDispose(() => style.remove())
    }

    // The chat the pane is about: the app's own focused session, followed in one
    // effect so a tab switch or a new chat moves the pane with no reload.
    // `focusedStoredSessionId` is the durable id, the one the routes take.
    const follow = () => {
      const id = host.state.focusedStoredSessionId ? host.state.focusedStoredSessionId.get() : ''
      const owner = host.state.focusedSessionProfile ? host.state.focusedSessionProfile.get() : ''

      $session.set(id ? String(id) : '')
      $profile.set(owner ? String(owner) : '')
    }

    follow()

    const unbind = []

    for (const key of ['focusedStoredSessionId', 'focusedSessionProfile']) {
      const store = host.state[key]

      if (store && typeof store.listen === 'function') {
        unbind.push(store.listen(follow))
      }
    }

    // A finished turn is the moment new material exists, so the pane asks then
    // rather than only on the slow poll. Busy flips false after the stream.
    const busyStore = host.state.busy

    if (busyStore && typeof busyStore.listen === 'function') {
      let was = Boolean(busyStore.get())

      unbind.push(busyStore.listen(() => {
        const now = Boolean(busyStore.get())

        if (was && !now) {
          follow()
        }

        was = now
      }))
    }

    ctx.onDispose(() => {
      for (const stop of unbind) {
        try {
          stop()
        } catch {
          // A disposed store is not an error worth reporting.
        }
      }

      $session.set('')
    })

    const show = () => {
      if (typeof host.revealPane === 'function') {
        host.revealPane(PANE_ID)
      }
    }

    ctx.registerMany([
      {
        area: PANES_AREA,
        data: {
          // Stack as a TAB in the file tree's strip (a center dock), not a
          // split. An edge dock here created a zero-height zone in the live app.
          dock: { pane: 'files', pos: 'center' },
          minWidth: '16rem',
          placement: 'right',
          tabTitle: () => 'Summary',
          tabTitleText: () => 'Summary',
          width: '20rem'
        },
        id: PANE_ID,
        render: () => jsx(Boundary, {
          children: jsx(SummaryPane, { ctx }, 'pane'),
          part: 'pane'
        }),
        title: 'Summary'
      },
      {
        area: KEYBINDS_AREA,
        data: {
          category: 'navigation',
          defaults: [OPEN_COMBO],
          id: OPEN_ACTION,
          label: 'Show the chat summary',
          run: show
        },
        id: 'keybind-open'
      },
      {
        area: PALETTE_AREA,
        data: {
          action: OPEN_ACTION,
          icon: icons.Info,
          id: OPEN_ACTION,
          keywords: ['summary', 'summarise', 'summarize', 'recap', 'chat', 'brief', 'pane'],
          label: 'Show the chat summary',
          run: show
        },
        id: 'palette-open'
      },
      {
        // On by default, and OFF is remembered: a reader who does not want cards
        // appearing as they sweep the sidebar should not have to say so twice.
        area: SESSION_ROW_AREAS.trailing,
        data: {
          render: (props) => ($hoverCards.get()
            ? jsx(HoverCard, { ctx, sessionId: props.sessionId }, `hover-${props.sessionId}`)
            : null)
        },
        id: 'session-row-hover'
      }
    ])
  }
}
