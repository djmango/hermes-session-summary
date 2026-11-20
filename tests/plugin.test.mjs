/**
 * The rules a compiler cannot see, pinned against the shipped source.
 *
 * Run:  node --test desktop-plugins/session-summary/tests/plugin.test.mjs
 *
 * Every assertion here is one line of a lesson that cost a session to learn:
 * the key argument of `jsx`, the imports the loader allows, em dashes, the
 * reveal event's shape. A comment in the plugin is not a guard; this file is.
 */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'

/** The `jsx(...)` a `.map()` callback returns, which is a list element too. */
/**
 * Source with its comments removed.
 *
 * The scanners below walk brackets while skipping strings, and a prose comment
 * ("the app's own ...") carries an apostrophe that opens a string no closing
 * quote ever ends: every bracket after it is then ignored and a scan runs to the
 * end of the file. Strip the comments first and the scanners see only code.
 */
function withoutComments(text) {
  let out = ''
  let inString = null

  for (let at = 0; at < text.length; at += 1) {
    const char = text[at]
    const next = text[at + 1]

    if (inString) {
      out += char

      if (char === '\\') {
        out += next ?? ''
        at += 1
      } else if (char === inString) {
        inString = null
      }

      continue
    }

    if (char === "'" || char === '"' || char === '`') {
      inString = char
      out += char
    } else if (char === '/' && next === '/') {
      while (at < text.length && text[at] !== '\n') {
        at += 1
      }
      out += '\n'
    } else if (char === '/' && next === '*') {
      at += 2
      while (at < text.length && !(text[at] === '*' && text[at + 1] === '/')) {
        at += 1
      }
      at += 1
      out += ' '
    } else {
      out += char
    }
  }

  return out
}

/**
 * Source with every template literal collapsed to a single short string.
 *
 * These scanners walk brackets and strings, and `${...}` inside a backtick is
 * neither: it nests brackets and can hold quotes. What they check is argument
 * STRUCTURE, never a literal's contents, so collapsing the literal is both
 * simpler and more honest than teaching each scanner a template grammar.
 */
function withoutTemplates(text) {
  let out = ''
  let at = 0

  while (at < text.length) {
    if (text[at] !== '`') {
      out += text[at]
      at += 1
      continue
    }

    at += 1

    while (at < text.length && text[at] !== '`') {
      at += text[at] === '\\' ? 2 : 1
    }

    at += 1
    out += "'`x`'"
  }

  return out
}

function mappedCalls(text) {
  const calls = []
  const opener = /\.map\([\s\S]{0,80}?\)\s*=>\s*(jsxs?\()/g
  let found

  while ((found = opener.exec(text)) !== null) {
    const start = found.index + found[0].length - found[1].length
    let depth = 0
    let at = start + found[1].length - 1
    let inString = null

    for (; at < text.length; at += 1) {
      const char = text[at]

      if (inString) {
        if (char === '\\') {
          at += 1
        } else if (char === inString) {
          inString = null
        }
        continue
      }

      if (char === "'" || char === '"' || char === '`') {
        inString = char
      } else if (char === '(') {
        depth += 1
      } else if (char === ')') {
        depth -= 1
        if (depth === 0) {
          break
        }
      }
    }

    calls.push(text.slice(start, at + 1))
  }

  return calls
}

/** Every `children: [...]` literal in a piece of source, brackets balanced. */
function childrenLiterals(text) {
  const literals = []
  const opener = /children: \[/g
  let found

  while ((found = opener.exec(text)) !== null) {
    let depth = 0
    let at = found.index + found[0].length - 1
    let inString = null

    for (; at < text.length; at += 1) {
      const char = text[at]

      if (inString) {
        if (char === '\\') {
          at += 1
        } else if (char === inString) {
          inString = null
        }
        continue
      }

      if (char === "'" || char === '"' || char === '`') {
        inString = char
      } else if (char === '[') {
        depth += 1
      } else if (char === ']') {
        depth -= 1
        if (depth === 0) {
          break
        }
      }
    }

    literals.push(text.slice(found.index, at + 1))
  }

  return literals
}

/** Every complete `jsx(...)` / `jsxs(...)` call in a piece of source. */
function callsIn(text) {
  const calls = []
  const pattern = /\bjsxs?\(/g
  let found

  while ((found = pattern.exec(text)) !== null) {
    const open = found.index + found[0].length - 1
    let depth = 0
    let at = open
    let inString = null

    for (; at < text.length; at += 1) {
      const char = text[at]

      if (inString) {
        if (char === '\\') {
          at += 1
        } else if (char === inString) {
          inString = null
        }
        continue
      }

      if (char === "'" || char === '"' || char === '`') {
        inString = char
      } else if (char === '(') {
        depth += 1
      } else if (char === ')') {
        depth -= 1
        if (depth === 0) {
          break
        }
      }
    }

    // The offset matters: a repeated call shape has several identical
    // substrings, and looking one up by indexOf lands on the first of them.
    calls.push({ at: found.index, text: text.slice(open, at + 1) })
  }

  return calls
}

/** Split the arguments of one `jsx(...)`/`jsxs(...)` call at its top-level commas. */
function argumentsOf(call) {
  const open = call.indexOf('(')
  const parts = []
  let depth = 0
  let start = open + 1
  let inString = null

  for (let at = open; at < call.length; at += 1) {
    const char = call[at]

    if (inString) {
      if (char === '\\') {
        at += 1
      } else if (char === inString) {
        inString = null
      }
      continue
    }

    if (char === "'" || char === '"' || char === '`') {
      inString = char
    } else if (char === '(' || char === '[' || char === '{') {
      depth += 1
    } else if (char === ')' || char === ']' || char === '}') {
      depth -= 1
      if (depth === 0) {
        parts.push(call.slice(start, at).trim())
        break
      }
    } else if (char === ',' && depth === 1) {
      parts.push(call.slice(start, at).trim())
      start = at + 1
    }
  }

  return parts
}

const here = dirname(fileURLToPath(import.meta.url))
// PLUGIN_JS lets the same assertions run against an older or a deliberately
// broken bundle, which is how a rule is shown to actually catch something: the
// test must fail on the bad file, not merely pass on the good one.
// The pane is at ../plugin.js while developing inside a mono-repo and at
// ../desktop/plugin.js in the packaged layout a catalog install produces. Find
// either rather than teaching the suite one shape.
function findPlugin() {
  if (process.env.PLUGIN_JS) return process.env.PLUGIN_JS
  for (const candidate of [join(here, '..', 'plugin.js'), join(here, '..', 'desktop', 'plugin.js')]) {
    try { readFileSync(candidate); return candidate } catch {}
  }
  throw new Error('no plugin.js beside the tests or under desktop/')
}

const source = readFileSync(findPlugin(), 'utf8')
// Same idea for the backend half: ../dashboard/plugin_api.py in the packaged
// layout, or the mono-repo's plugins/<id>/dashboard/ path while developing.
function findBackend() {
  if (process.env.PLUGIN_API_PY) return process.env.PLUGIN_API_PY
  const candidates = [
    join(here, '..', 'dashboard', 'plugin_api.py'),
    join(here, '..', '..', '..', 'plugins', 'session-summary', 'dashboard', 'plugin_api.py'),
  ]
  for (const candidate of candidates) {
    try { readFileSync(candidate); return candidate } catch {}
  }
  throw new Error('no dashboard/plugin_api.py beside the tests or in the mono-repo layout')
}

const backend = readFileSync(findBackend(), 'utf8')

test('the only imports are the SDK, react and the jsx runtime', () => {
  const specifiers = [...source.matchAll(/from '([^']+)'/g)].map((match) => match[1])

  assert.deepEqual([...new Set(specifiers)].sort(), ['@hermes/plugin-sdk', 'react', 'react/jsx-runtime'])
})

test('no shipped copy carries an em dash', () => {
  for (const [name, text] of [['plugin.js', source], ['plugin_api.py', backend]]) {
    assert.equal(text.includes('\u2014'), false, `${name} has an em dash`)
  }
})

test('no JSX syntax: the loader runs plain ESM', () => {
  assert.equal(/<[A-Z][A-Za-z]*[\s/>]/.test(source), false, 'the file contains JSX')
})

test('a jsx or jsxs call never passes children as the third argument', () => {
  // `jsx(type, props, key)` is the automatic runtime's signature. An array or an
  // element passed there is dropped without a word, so the panel draws empty and
  // every test that does not render stays green.
  // Comment-free: a prose apostrophe opens a string this scanner never closes,
  // and every argument after it is then mis-split.
  const code = withoutTemplates(withoutComments(source))
  const calls = []
  const pattern = /\bjsxs?\(/g
  let found

  while ((found = pattern.exec(code)) !== null) {
    const open = found.index + found[0].length - 1
    let depth = 0
    let at = open
    const children = []
    let inString = null

    while (at < code.length) {
      const char = code[at]

      if (inString) {
        if (char === '\\') {
          // Skip the escaped character. `continue` without advancing the loop's
          // own `at += 1` would stall on `\n`, so it steps by two and the loop
          // takes over from there.
          at += 1
        } else if (char === inString) {
          inString = null
        }
      } else if (char === "'" || char === '"' || char === '`') {
        inString = char
      } else if (char === '(') {
        depth += 1
      } else if (char === ')') {
        depth -= 1
        if (depth === 0) {
          break
        }
      } else if (char === ',' && depth === 1) {
        children.push(at)
      }
      at += 1
    }

    // The split must use the comma offsets this scan just found. Re-splitting the
    // slice with a regex afterwards loses nested braces, and a style object with
    // several properties then reads as several arguments.
    const inner = code.slice(open + 1, at)
    const parts = []
    let from = open + 1

    for (const comma of children) {
      parts.push(code.slice(from, comma))
      from = comma + 1
    }

    parts.push(code.slice(from, at))
    calls.push(parts)
  }

  assert.ok(calls.length > 10, `expected many jsx calls, found ${calls.length}`)

  for (const parts of calls) {
    if (parts.length >= 3) {
      const argument = parts[2].trim()

      assert.ok(argument.length > 0, 'a jsx call has an empty third argument')
      assert.equal(argument.startsWith('['), false, `children passed as the third argument: ${argument.slice(0, 80)}`)
      assert.equal(argument.startsWith('jsx'), false, `an element passed as the third argument: ${argument.slice(0, 80)}`)
    }
  }
})

test('every element in a children array carries a key', () => {
  // Two shapes make a list: a literal array in `children`, and the return value
  // of a `.map()`. Both need a key on each element, and the app turns a missing
  // one into a console warning while the page still draws, so only a source test
  // catches it.
  const members = []

  // Every scanner runs on comment-free source: see withoutComments.
  const code = withoutComments(source)

  for (const literal of childrenLiterals(code)) {
    const depthAt = []
    let depth = 0
    let inString = null

    for (let at = 0; at < literal.length; at += 1) {
      const char = literal[at]

      depthAt.push(depth)

      if (inString) {
        if (char === '\\') {
          at += 1
          depthAt.push(depth)
        } else if (char === inString) {
          inString = null
        }
      } else if (char === "'" || char === '"' || char === '`') {
        inString = char
      } else if (char === '(' || char === '[' || char === '{') {
        depth += 1
      } else if (char === ')' || char === ']' || char === '}') {
        depth -= 1
      }
    }

    for (const call of callsIn(literal)) {
      // A member of THIS array: its own bracket sits one level inside it.
      if (depthAt[call.at] === 1) {
        members.push(call.text)
      }
    }
  }

  for (const call of mappedCalls(code)) {
    members.push(call)
  }

  assert.ok(members.length > 5, `expected several array members, found ${members.length}`)

  const report = []

  for (const call of members) {
    const parts = argumentsOf(call)

    if (parts.length < 3 || !/^['`][^'`]+['`]$/.test(parts[2])) {
      report.push(call.replace(/\s+/g, ' ').slice(0, 100))
    }
  }

  assert.deepEqual(report, [], 'these array members carry no key')
})

test('the jump uses the app event, not scrollTop', () => {
  // A doc comment may say the word; only executable code must not set it.
  const code = source
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .split('\n')
    .filter((line) => !line.trim().startsWith('*') && !line.trim().startsWith('//'))
    .join('\n')

  assert.match(code, /hermes:timeline-reveal/)
  assert.match(code, /data-slot="aui_thread-viewport"/)
  assert.equal(code.includes('scrollTop'), false, 'the plugin scrolls the transcript itself')
  assert.match(code, /rowId: Number\(rowId\)/)
})

test('the reveal falls back to a row address, so a deep message still lands', () => {
  assert.match(source, /`row:\$\{rowId\}`/)
})

test('the pane is a panes contribution titled Summary', () => {
  assert.match(source, /area: PANES_AREA/)
  assert.match(source, /id: PANE_ID/)
  assert.match(source, /title: 'Summary'/)
  assert.match(source, /placement: 'right'/)
})

test('the dock names the file tree, so the pane lands beside it', () => {
  // A center dock is a TAB in the file tree's strip. An edge dock splits the
  // zone instead and drew a zero-height pane in the live app.
  assert.match(source, /dock: \{ pane: 'files', pos: 'center' \}/)
})

test('the pane asks for a write only through the route, never on a keystroke', () => {
  assert.match(source, /auto=1/)
  assert.equal((source.match(/method: 'POST'/g) || []).length, 1, 'more than one write path')
})

test('the default model is the install\'s own, not a hardcoded provider', () => {
  // A plugin that names one provider works on the machine it was written on and
  // fails on every other. Empty means "this install's default"; the pane's picker
  // still overrides it per reader.
  assert.match(backend, /DEFAULT_PROVIDER = ""/)
  assert.match(backend, /DEFAULT_MODEL = ""/)
  assert.match(source, /const NO_CHOICE = \{ label: '', name: '', provider: '' \}/)
  // The pill still says something when nothing is picked.
  assert.match(source, /'Default model'/)
})

test('the backend never stores a computed freshness flag', () => {
  // A summary stores its inputs and the fingerprint it was written from; what
  // "fresh" means is computed on read. A stored flag is a flag that goes stale.
  assert.match(backend, /def _freshness\(/)
  assert.equal(/document\["freshness"\]/.test(backend), false, 'the written document carries a freshness field')
})

test('the backend paces with a join, a gap and a concurrency cap', () => {
  assert.match(backend, /AUTO_MIN_NEW_TURNS/)
  assert.match(backend, /AUTO_MIN_GAP_S/)
  assert.match(backend, /MAX_PARALLEL/)
  assert.match(backend, /STATE\.writes\.get\(session_id\)/)
})

test('a model failure still answers, and says it was extractive', () => {
  assert.match(backend, /source = "extractive"/)
  assert.match(backend, /except Exception as exc/)
})

test('a repeated reference is numbered, so two chips never read alike', () => {
  assert.match(source, /props\.repeat \? ` \$\{props\.ordinal\}` : ''/)
  assert.match(source, /refs\.filter\(\(other\) => other\.kind === reference\.kind\)\.length > 1/)
})

test('the model picker reads the app\'s own catalog', () => {
  // The catalog is `model.options`, the read the composer's menu makes, so the
  // pane cannot offer a model the app does not have. The PANEL is drawn here
  // because the app's menu portals out of a polling pane and never stays open.
  assert.match(source, /host\.request\('model\.options'/)
  assert.match(source, /data-model-row/)
  // A choice is this pane's model, never the session's.
  assert.doesNotMatch(source, /host\.setModel|\.model\s*=\s*row/)
})

test('an over-long model name keeps the segments that tell it apart', () => {
  // Every name in this family begins `vendor-model`; two differ only in the
  // trailing segment. A head-truncated label cannot name which one is chosen, so
  // the label keeps the tail instead.
  assert.match(source, /function shortName\(/)
  assert.match(source, /const parts = text\.split\(\/\[-\/\]\/\)/)
  assert.match(source, /return tail/)
  assert.doesNotMatch(source, /text\.slice\(0, 6\)/, 'the label is head-truncated')
})

test('the hover card reads a stored summary and never spends a model call', () => {
  // A hover is not a reason to spend compute: the card reads what is already
  // stored. `auto=1` lets the route START a write, which on a cold chat is a
  // model call that took over a minute in the live app.
  assert.match(source, /function askHover\(/)
  // The hover uses the BOUNDED tail read: `light=1` asks for the health only, so a
  // hover costs a keyset read and never a 4000-message transcript scan.
  assert.match(source, /\/summary\?light=1&session_id=/)
  assert.doesNotMatch(source, /\/summary\?auto=1&session_id=\$\{encodeURIComponent\(sessionId\)\}`\s*, \{ timeoutMs: READ_TIMEOUT_MS \}\)\s*\n\s*[.).]*then\(.*hoverState/)
  // It shows the headline and what is open, and nothing else.
  assert.match(source, /HOVER_CACHE/)
  assert.match(source, /\(state\.open \|\| \[\]\)\.entries\(\)/)
  assert.match(source, /WebkitLineClamp: 2/)
})

test('the hover card is a row decoration that cannot move the row', () => {
  // It rides the app's own sessionRow.trailing seam and is absolutely positioned,
  // so a card appearing cannot reflow the list.
  assert.match(source, /SESSION_ROW_AREAS\.trailing/)
  assert.match(source, /position: 'absolute'/)
  // On by default, and off is remembered.
  assert.match(source, /const \$hoverCards = atom\(true\)/)
  assert.match(source, /storage\.get\('hoverCards', true\) !== false/)
})

test('a stopped turn outranks the summary in the status line', () => {
  // A chat that died is a fact about the CHAT; a summary a few turns out of date
  // is a fact about the summary. The reader needs the first one, and needs it even
  // when there is no summary at all.
  assert.match(source, /const health = data\.health \|\| null/)
  assert.match(source, /if \(health && health\.attention\)/)
  // It must come BEFORE the summary is inspected.
  assert.ok(
    source.indexOf('if (health && health.attention)') < source.indexOf("if (!summary) {"),
    'health is checked after the summary'
  )
  assert.match(source, /'data-summary-health': '1'/)
})

test('the hover card says a chat stopped, even with no summary to quote', () => {
  // The sidebar is where a dead chat is most useful to see, so the fact travels
  // with the card and not only in the pane.
  assert.match(source, /stopped: Boolean\(health && health\.attention\)/)
  assert.match(source, /if \(!loading && !state\.headline && !state\.stopped\)/)
  assert.match(source, /Stopped mid-turn/)
})

test('the hover card never spends a model call and never guesses', () => {
  // It reads what is stored. A chat with nothing stored and nothing wrong shows
  // no card at all: silence beats a card saying "nothing here".
  assert.doesNotMatch(source, /auto=1&session_id=\$/,
    'the hover card asks for a write')
})

test('every token the pane uses is one the app actually defines', () => {
  // `--ui-surface-primary` and `--ui-fill-secondary` do not exist. A `var()` with a
  // fallback and a missing variable fails SILENTLY: the card's background fell back
  // to a transparent layer, so the session rows showed straight through it and the
  // card read as text drawn over text. The list is pinned here and checked against
  // the app's stylesheet by tests/check-tokens.mjs.
  const used = [...source.matchAll(/var\((--ui-[a-z0-9-]+)/g)].map((m) => m[1])
  const unique = [...new Set(used)]

  assert.ok(unique.length > 4, `expected several tokens, found ${unique.length}`)
  assert.equal(unique.includes('--ui-surface-primary'), false, 'a token that does not exist')
  assert.equal(unique.includes('--ui-fill-secondary'), false, 'a token that does not exist')
  // The card's own surface must be the app's elevated background: a var() with no
  // such variable is not a background at all.
  assert.match(source, /background: 'var\(--ui-bg-elevated/)
})

test('the headline, the body and the section label are three separate tiers', () => {
  // A headline one pixel and one weight step above its own body reads as the
  // first paragraph. It gets a bigger size, a bolder weight AND the stronger
  // tone; body copy sits on secondary, the label on tertiary.
  assert.match(source, /color: summary \? T\.text : T\.quiet/)
  assert.match(source, /fontSize: summary \? '0\.9375rem' : '0\.75rem'/)
  assert.match(source, /body: 'var\(--ui-text-secondary\)'/)
  assert.match(source, /color: T\.body, fontSize: '0\.75rem'/)
})

test('the pane draws its own error boundary', () => {
  assert.match(source, /class Boundary extends Component/)
  assert.match(source, /getDerivedStateFromError/)
})
