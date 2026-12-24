# The UI

The window is a Leptos client-side app compiled to WebAssembly by `trunk` and
served by the same axum server as the API. There is no JavaScript framework and
no separate frontend build chain: `ui/` is its own Cargo workspace (`jynuu-ui`)
so its wasm target and release profile do not disturb the server workspace.

![The Jynuu window](images/window.png)

## Stack and files

| Path | What it is |
|---|---|
| `ui/src/main.rs` | Mounts the root component |
| `ui/src/store.rs` | The reducer and the `Store` of signals. One `ServerEvent` in, UI state out. Also the REST helpers that seed state |
| `ui/src/api.rs` | Thin `gloo-net` HTTP client for `/api/*` |
| `ui/src/markdown.rs` | Markdown rendering via `pulldown-cmark`: replies (`to_html`) and thoughts (`thought_to_html`), labelled code panels, file chips |
| `ui/src/components/` | Every component (below) |
| `ui/style.css` | The single stylesheet: design tokens, layout, every component style, dark scheme, responsive rules |
| `ui/index.html` | Trunk entry: stylesheet, rust app, copied assets, favicon |
| `ui/assets/` | Brand and background images copied into `dist/` by trunk |
| `ui/Trunk.toml` | Build target `index.html`, dist `dist`, dev server on `5174` |

Dependencies are deliberately small: `leptos` 0.8 (csr), `gloo-net`,
`gloo-timers`, `futures`, `serde`/`serde_json`, `pulldown-cmark`, `web-sys` and
`jynuu-protocol` (the shared wire contract).

## State

`Store` is a struct of `RwSignal`s created once at the root and shared through
context. It holds the conversation (`messages`, `live`), the model
(`model`, `models`, `download`, `resources`), the tool surface (`tools`,
`active_tools`, `forced_tools`, `presets`, `preset`), thinking (`thinking_levels`,
`thinking`), mode and workspace (`mode`, `workspace`, `sessions`, `session_id`,
`resumable`), the window (`show_panel`, `show_sidebar`, `settings_open`,
`settings_tab`, `panel_tab`, `feedback_open`, `workspace_picker`), the document
pane (`document`, `files`), tasks, context (`context_usage`, `memory`,
`last_compaction`, `context_note`), approval and status (`approval`,
`full_access`, `error`, `connected`).

The reducer (`Store::apply` in `store.rs`) encodes a few non-stylistic rules:

- `progress_announce` is a live wait status, never a transcript row.
- `progress_note` (the model narrating a step) and `progress_notice` (the
  process describing itself) render differently because they are different
  speakers.
- A note belongs to its step, not to the newest row: the wire delivers it before
  that step's own result row.
- `message_complete` folds the run into a finished message, plan and all.

`api.rs` is used for state reads and commands (sessions, workspace, models,
tools, presets, thinking levels, context) rather than for live events; those
arrive only on `/ws`. Both the REST base (`origin()`) and the socket URL
(`websocket_url()`) are derived from `window.location`, so the UI always talks
to the server that served the page. In the shipped app that is `jynuu-server`
serving `ui/dist` on one port; `trunk serve` on `:5174` serves the UI alone and
has no API behind it unless a proxy is configured.

## Layout

```
.shell (flex row, full viewport)
├── .sidebar (236px navy rail; overlay when ≤900px)
│     .rail-wave, .rail-brand (toggle, mark, name), .new-chat, .rail-search,
│     session list, .sidebar-foot (feedback, settings)
└── .main-col (flex column, gradient background)
      ├── .waves (decorative SVG ribbons, aria-hidden)
      ├── .topbar (transparent, 58px)
      │     .rail-reopen (hamburger + brand, shown when rail closed / narrow),
      │     ModelMenu, workspace chip, reconnect status, error chip,
      │     .panel-toggle pill, feedback + settings icon buttons
      └── .body
            ├── .chat-col
            │     ├── .chat-panel → .transcript (hero + starters, or messages)
            │     └── .composer-dock
            │           ├── .context-drawer (tucked strip + .context-body)
            │           └── .composer (textarea, send/stop, mode, thinking, tools)
            └── .side-panel (Files / Live tabs, tasks, document pane)
```

Modals (`settings.rs`, `feedback.rs`, `workspace.rs`, `approval.rs`) are
rendered by `app.rs` over the shell.

## The blue Jynuu design

The window was redesigned around one idea: a deep navy conversation rail beside
a light, silk-wave workspace, with one primary blue for accent, focus and the
send button.

### Tokens

All colours are custom properties on `:root` in `ui/style.css`. The dark scheme
is a second `:root` block under `@media (prefers-color-scheme: dark)` that
**restates the tokens** rather than overriding rules, so any component that
uses a token follows the setting for free. A literal hex in a component rule is
a bug waiting for dark mode; the redesign removed the literals it found.

| Group | Tokens |
|---|---|
| Base | `--bg`, `--bg-raised`, `--bg-sunken`, `--bg-hover`, `--line`, `--line-soft` |
| Text | `--text`, `--text-dim`, `--text-faint` |
| Accent | `--accent`, `--accent-dim`, `--accent-ink`, `--accent-wash`, `--accent-line`, `--focus` |
| Status | `--warn*`, `--danger*`, `--info*`, `--ok` |
| Rail | `--rail-top`, `--rail-mid`, `--rail-bottom` (navy gradient), `--rail-ink`, `--rail-dim`, `--rail-field`, `--rail-line`, `--rail-hover`, `--rail-active`, `--rail-blue`, `--rail-gold` |
| Workspace | `--wave-a/b/c`, `--hero-ink`, `--hero-sub`, `--main-top`, `--main-bottom`, `--fade-strong`, `--glow-a`, `--glow-b`, `--wave-opacity` |
| Glass | `--card-bg`, `--card-border`, `--dock-bg`, `--dock-border`, `--send-from`, `--send-to` |
| Surfaces | `--surface-soft`, `--surface-step`, `--surface-added`, `--surface-code`, `--surface-card`, `--track`, `--scrollbar*`, `--dash`, `--line-strong`, `--line-hover`, `--quote`, `--mark`, `--send-off`, `--send-off-ink` |
| Elevation | `--shadow-xs` … `--shadow-xl`, `--scrim` |

The light palette is `#eef4fe` background, `#0b1f4d` text, `#1f6ff0` accent
(white on accent is 4.6:1; body text tokens keep at least 4.5:1 on `--bg` and
`--bg-raised`). In dark mode `--wave-opacity` becomes `0` so the light ribbons
do not turn into bright bands, and the workspace gradient, fade and glows use
dark values.

### Surfaces

- **Rail.** `.sidebar` is a full-height navy gradient with its own
  `waves-rail.svg` layer at the top, a brand row (hamburger toggle, round mark,
  `Jynuu`), a gradient pill "New conversation", a glass search field, light-on-
  navy session rows, and footer icon buttons. It scrolls independently.
- **Header.** `.topbar` is transparent over the waves. Controls are glass pills
  36px high (`.chip`, `.panel-toggle`, `.model-trigger`). The brand and
  hamburger sit in an always-rendered `.rail-reopen` container that CSS shows
  only when the rail is closed or the window is narrow, so the way back is never
  missing.
- **Waves.** `.waves` is one absolutely positioned layer inside `.main-col`
  with `waves.svg`; it is `aria-hidden` and sits behind the transcript.
- **Empty state.** `.hero` shows `jynuu-hero.png` with three small sparkle
  SVGs, an `h1` ("What would you like to do?"), a short paragraph, and four
  `.starter` glass cards in a 2×2 grid (max 640px), each with a 34px gradient
  icon tile and a label.
- **Composer dock.** `.composer-dock` is 780px wide and holds the context strip
  and the composer. The context strip tucks behind the composer
  (`margin: 0 8px -10px`) and opens to a white card; its chevron is drawn in
  CSS. The composer is an 18px-radius glass card with a 15px textarea and a 44px
  gradient circular send button (square stop while running). Mode, thinking and
  tools are 32px pill buttons below the textarea. The "Jump to latest" pill is
  rendered inside `.composer-wrap` and anchored above the dock
  (`bottom: calc(100% + 10px)`), so it follows the input box as the textarea or
  context drawer grows instead of floating over the transcript.

### Thinking and code

The tool loop's call phase is `working` on the wire, but the disclosure title
reads **Thinking**: a reader waiting on the model is watching it think.
`phase_label` in `thinking.rs` maps every call phase (`planning`, `working`,
`drafting`, `repairing`, `replanning`, `answering`) and falls back to
"Thinking"; `process.rs` uses the same word when a thought has no plan step.
The live wait status reads "Thinking…".

A thought body is not raw text. Both `LiveThought` and `StoredThought` render
through the same `Disclosure`, whose `.reasoning.md` body is produced by
`markdown::thought_to_html`. That is the reply renderer with `Breaks::Hard`, so
a thought keeps its line breaks, and with two additions:

- **Code panels.** Every fenced block becomes
  `.code-panel > .code-head > .code-lang` + `<pre><code>`. The language label
  comes from the fence info (`rs`/`rust` → Rust, `ts` → TypeScript, `sh` → Shell,
  …; unknown languages are capitalised, an empty fence is "Code"), so a thought
  that quotes code shows it in a framed, labelled panel between its paragraphs.
- **File chips.** An inline code span that names a file (`src/main.rs`,
  `AGENTS.md`, `state.rs`) becomes `<code class="file-ref">` with a small
  document icon, so paths read as references rather than prose.

`.md` is shared by replies (`.reply.md`) and thoughts (`.reasoning.md`), so both
get the same headings, lists, tables, blockquotes, inline-code chips and
`.code-panel` frame. Raw HTML in model output is escaped to text, never
executed. A collapsed thought shows only the title, level chip, token count and
clock; the body is built only when opened.

### Paused turns

A turn that stops at a limit (model calls, time or context) is not a failure
and not finished. It ends `message_complete` with `paused: true`; the turn
header then shows an amber `paused` tag beside "Assistant"
(`chat.rs::turn_tag`), and the stored reply keeps the flag, so a reloaded
conversation draws the same tag. When the server reports the run is resumable,
the resume bar above the composer offers "Resume". A turn the reader stopped
keeps its red `stopped` tag.

### One gotcha worth knowing

**Do not put `backdrop-filter` on `.composer`.** A filtered element becomes the
containing block for `position: fixed` descendants, and the mode and thinking
menus use a fixed `.menu-backdrop`. The menus stopped closing on an outside
click until the filter was removed; the dock's opacity was raised instead
(`--dock-bg` at 0.93).

## Components

| File | Role |
|---|---|
| `app.rs` | The shell: rail, main column, waves, header, chat column, side panel, modals; wires the WebSocket and boot calls |
| `sidebar.rs` | Rail brand, new conversation, search, session list, footer buttons |
| `header.rs` | Top bar: reopen controls, model menu, workspace chip, status chips, panel toggle, icon buttons |
| `chat.rs` | Transcript: empty state with hero and starter cards, or the message list |
| `composer.rs` | Composer dock: context strip, textarea, send/stop, mode, thinking, tools, `full_access` |
| `context.rs` | Context usage strip and expanded body: layers, memory entries, compact / pin / unpin / forget, notes |
| `mode_menu.rs` | Preset picker |
| `thinking_menu.rs`, `thinking.rs` | Thinking-level picker and the thinking/reasoning display |
| `model_menu.rs` | Model chip, catalogue rows, load / unload / download (with Cancel / Resume), models folder picker and download destination |
| `plan.rs`, `timeline.rs`, `process.rs`, `todo.rs` | The turn's steps, activity rows, process notices, todo list |
| `approval.rs` | The approval card with diff preview |
| `tasks.rs` | Durable task list and controls |
| `files.rs`, `workspace.rs` | Workspace file browser, document pane, folder picker |
| `settings.rs` | Settings modal: general, tools, about |
| `feedback.rs` | Feedback modal |
| `resources.rs` | CPU / RAM / GPU readout |

## Responsive behaviour and accessibility

- **≤1180px**: tighter dock and panel widths.
- **≤900px**: the rail becomes a `position: fixed` overlay (250px, `z-index:
  60`) and the header's reopen controls are always shown. `store::rail_fits()`
  reads `window.inner_width() > 900.0` (on wasm) for the initial
  `show_sidebar`, so a narrow window starts with the rail closed instead of
  covering the transcript.
- **≤700px**: the starter grid drops to one column.
- **≤520px** and **short windows (`max-height: 720px`)**: compacted spacing;
  the hero shrinks.
- **`prefers-reduced-motion`**: transitions and animations are turned off.
- Controls carry `aria-label`s where the icon is the only label (send, stop,
  hide conversations, panel toggle), the wave layers are `aria-hidden`, and
  focus uses `--focus`.

## Assets

`ui/index.html` copies each file into `dist/` with `data-trunk rel="copy-file"`.
The server then serves them from `/`.

| File | Size | Use |
|---|---|---|
| `assets/jynuu-mark.png` | 128×128 | Round mark in the rail brand row |
| `assets/jynuu-hero.png` | 720×503, transparent | Empty-state art (full logo, cropped to its bounding box) |
| `assets/waves.svg` | 1600×1000 | Light silk ribbons behind the workspace |
| `assets/waves-rail.svg` | 400×400 | Navy ribbons at the top of the rail |
| `assets/jynuu-icon.png` | — | Favicon |
| `assets/jynuu-logo.png` | — | Full logo for the README and About |
| `assets/jynuu-icon-256.png` | 256×256 | Large icon |

Source brand files live in `assets/brand/` at the repository root (logo, icon,
`.ico`).

## Building and testing

```bash
cd ui
cargo test                                # native tests: reducer and markdown rules
cargo check --target wasm32-unknown-unknown
trunk build --release                     # writes ui/dist, served by jynuu-server
trunk serve                               # UI dev server on :5174 (no API behind it)
```

`scripts/dev.ps1 -Watch` starts trunk on 5174 beside a backend on 8731 for
working on styles and markup; to exercise the app end to end, build the UI and
open the server's own port (`scripts/dev.ps1`). The release profile is
`opt-level = "s"` with LTO, since the bundle is downloaded or embedded, not
hot-looped.

The UI tests run natively because the reducer and markdown rules are plain
functions: `cargo test` in `ui/` needs no browser and no wasm runtime. Visual
checks were done against a live mock server (`JYNUU_MOCK_MODEL=1`) at 1440×940
and 900×700 in light and dark schemes; `docs/images/window.png` is the 1440×940
light capture.

## Changing the UI safely

1. Read the token block in `ui/style.css` first. If a colour you need does not
   exist, add a token in both schemes rather than a literal in a rule.
2. Keep the shell structure (`shell → sidebar + main-col → topbar + body`) so
   the responsive rules keep applying.
3. Run `cargo test` in `ui/` (reducer rules) and `cargo check --target
   wasm32-unknown-unknown` before building.
4. Build with `trunk build --release` and look at the window at 1440×940, in
   dark mode, and at ≤900px with the rail closed and open.
5. If you touch a control with a menu, verify that clicking outside it closes
   it — see the `backdrop-filter` note above.
