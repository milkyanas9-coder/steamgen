# Changelog

All notable changes to this project. Format loosely follows Keep a Changelog;
the package is not yet tagged.

## [Unreleased] - 2026-12-19

### Added

- Riot web-SSO login path and dedicated persistent Chrome profile.  The runner
  now starts at `auth.riotgames.com/authorize` with a fresh PKCE
  `code_verifier`/S256 `code_challenge` and `state` per run (the old
  hand-built `authenticate.riotgames.com/login?client_id=riot-client` URL with
  a static challenge was rejected as `auth_failure`).  It lets Riot redirect
  to the correctly encoded sign-in form, keeps a per-user profile under
  `%LOCALAPPDATA%\steamgen\riot-profile` (never the user's browser profile) so
  trusted-device cookies survive, detects invisible-hCaptcha passes, and
  refuses to type credentials into Riot's "Oops! Something went wrong" page.
  New `--profile-dir` / `--fresh-profile` options and realistic headless UA.
- `scripts/live/riot_client_alias.py`: no-browser/no-OTP fallback that reads
  the Riot ID of the account already signed into Riot Client from its local
  loopback API (lockfile password and tokens stay in memory; only
  `game_name#tag_line` is printed).  On this machine Riot Client was signed
  into a different login/account than the browser-login account, so the Riot
  ID it returned must not be attributed to the browser account without
  operator confirmation.
- Riot runner tests for PKCE generation, web-SSO URL shape, persistent-profile
  configuration, exact `/api/v1/login` matching, multifactor detection,
  callback-code PKCE exchange and login exit codes (`auth_failure` → `7`,
  email verification → `8`, success → `0`).
- Riot hCaptcha `electricity` canvas family (`FAMILY_ELECTRICITY`,
  `classify_board` prompt regex + large-canvas check, `build_plan` with
  `solver="icons"`, `analyze_electricity_board` bridge to
  `icons.analyze_icons`, registered in `DEFAULT_ANALYZERS`, multi-page
  `--submit` loop mirroring `animal_scene` via `wait_board_change`).
  `icons._select_electricity` now treats prototype matches at
  `proto_sim>=0.86` as decisive (new `controller` target prototype captured
  from the live page-1 board) and otherwise selects unseen electric stickers
  by CLIP positive-minus-decoy margin, with union-mask tightening; the live
  capture fixture `tests/fixtures/electricity/r6_canvas.png` pins the game
  controller click `(335, 544)` against the eraser's spurious iron match.
  Household prompts (`Select the item or pet commonly found at home`,
  `Click the item or pet you'd usually see at home`) classify into the same
  `electricity` family / `icons` solver using `category="home"`; a new
  zero-shot CLIP wild-animal veto (`HOME_WILD_LABELS`, margin 0.02) rejects
  tiger/lion/penguin/crocodile stickers even when the multi-class head calls
  them pets, with sticker-edge and area-prior fallbacks.  Live capture
  `tests/fixtures/electricity/home_lamp.png` pins one click in the lamp box
  `(238, 365, 149, 162)` in `tests/test_icons_home.py`.
- Riot hCaptcha `identify_grid` family (`FAMILY_IDENTIFY_GRID`,
  `classify_board` prompt+grid check, `build_plan` with
  `solver="identify_grid"`/`.task` clicks, `analyze_identify_board` lazy
  bridge, registered in `DEFAULT_ANALYZERS`, runner grid-click path):
  `steamgen.solvers.identify_grid` builds raw+Gaussian/median blur variants to
  strip the live ring/swirl overlay, runs YOLO11x COCO detection
  (`artifacts/models/yolo11x.pt`, git-ignored, injectable for tests), derives
  reference classes at ≥0.45 and selects tiles matching any reference class at
  ≥0.45.  Offline live capture (`live_web_sso`) selects `[1, 6, 8]` (three
  birds); tests in `tests/test_identify_grid.py` + runner mocks.
- Riot hCaptcha `towers` family (`FAMILY_TOWERS`,
  `Click on the TWO shortest towers` / tallest variants, `classify_board`,
  `build_plan` with `solver="towers"` and multi-page canvas flow,
  `analyze_towers_board` lazy bridge, `DEFAULT_ANALYZERS`):
  `steamgen.solvers.towers` SAM-segments tower stacks in the standard ROI,
  filters by size/fill/10 px border and mean Sobel edge ≥45 (rejecting
  patterned-background SAM patches), collapses duplicate masks, ranks by
  bbox height and clicks the mask's largest inscribed circle.  Offline page-2
  capture selects the true shortest 78-px single-block tower and 115-px stack
  and rejects taller/patterned candidates; `tests/test_towers.py` + runner
  mocks cover prompt parsing, filtering, selection and bridge.
- GitHub Actions setup for heavy CPU work (public repo
  `milkyanas9-coder/steamgen`; private-repo Actions on this account are
  blocked by a billing warning): `.github/workflows/ci.yml` runs `pytest -q`
  on pushes/PRs with CPU PyTorch and the captured odd-row boards enabled;
  `.github/workflows/heavy.yml` (`workflow_dispatch`) runs offloaded jobs on
  `ubuntu-latest` — `oddrow-stress` (synthetic board generator + stress
  harness `scripts/research/oddrow_stress.py`), `oddrow-boards`,
  `train-probe` / `train-probe-v2` (downloads the `data-v1` release asset
  `clip-vitb32-embeddings.zip`, trains, uploads `artifacts/models`),
  `pytest`, and `custom` — with artifacts retained 14 days.
  `docs/CI.md` documents triggers, inputs and limits; odd-row B1/B2 captures
  copied to `tests/fixtures/odd_row/` so CI can exercise them.
- `steamgen.solvers.odd_row` (Riot "Click the object that is different from
  its row"): pure OpenCV/NumPy solver — 5+5 grid-line detection with
  convexity/span fail-closed checks, whole-board homography to an 800x800
  rectified board, per-cell Lab high-pass + gradient maps, coarse-to-fine
  masked-NCC rigid alignment over all 120 cell pairs, column-pair baseline
  normalisation, global uniqueness + leave-one-out row cohesion oddity
  consensus with thresholds (`global_gap>=0.08`, `oddity_margin>=0.08`,
  `top_oddity>=0.12`, `top_global_uniq<=0.65`), edge-energy centroid click
  point mapped through the inverse homography, optional debug overlay.
  `tests/test_odd_row.py` covers contract/fail-closed cases, a synthetic
  4x4 board, debug output and the captured B1/B2 boards (gated by
  `STEAMGEN_RUN_ODD_ROW=1`).
- Riot Games sign-in hCaptcha runner (`steamgen.riot` +
  `scripts/live/riot_solve.py`): logs in with the operator-supplied account
  (`RIOT_USER` / `RIOT_PASS` from env, never stored) through the installed
  system Chrome (headless Playwright, `--enable-automation` dropped), detects
  the challenge family (`size_grid` / `animal_scene`), runs the matching
  solver and writes `artifacts/runs/riot_solve/<stamp>/` (`board.json`,
  `analysis.json`, `plan.json`, `result.json`, `summary.json`, screenshots).
  **Capture-only by default** — no tiles, canvas points or Verify/Next/Skip
  are clicked.  `--submit` (explicit operator approval only, one challenge
  attempt per run) clicks the planned tiles/points + Verify/Next, never
  Skip, and polls for a real `h-captcha-response` token (length >= 100),
  reporting only the `/api/v1/login` status/redirect.  30 mocked tests in
  `tests/test_riot_runner.py`; capture-only live smoke on 2026-12-19 detected
  `size_grid` with 9 tiles + reference and made 0 clicks.
- Riot hCaptcha `odd_row` family ("Click the object that is different from its
  row") in `steamgen.riot`: `FAMILY_ODD_ROW` classification for a large
  canvas with the odd-row prompt (checked before the `animal_scene` fallback),
  `build_plan` branch with `solver="odd_row"`, one `kind="canvas"` action per
  solver point mapped to page coordinates, Verify/Next/Submit button
  expectations (never Skip) and 2-page notes; lazy
  `analyze_odd_row_board` bridge to
  `steamgen.solvers.odd_row.analyze_odd_row(image_bgr, prompt, debug_path=None)`
  returning normalised `{family, points, rows, detail}` and registered in
  `DEFAULT_ANALYZERS`; multi-page `--submit` handling that clicks each page's
  canvas points, presses at most one primary button if present, otherwise
  waits for the board to advance (page indicator / prompt / canvas bitmap via
  `board_advanced`) and re-solves up to `pages`, failing closed without extra
  clicks if the board stalls or the next page is another family.  Capture-only
  default (no clicks, plan/capture only) unchanged.  Mocked coverage in
  `tests/test_riot_runner.py`; live page-advance mechanics unconfirmed.
- `steamgen.solvers.animal_scene` — Riot canvas animal sticker solver
  ("Click the animal with paws"): SAM proposals on the 1000x940 canvas ROI +
  sticker boundary filter, CLIP ViT-B/32 mask+bbox embeddings, masked-sticker
  prototype bank `artifacts/riot_prototypes/` (Siamese cat needs it; text
  alone reads it as rabbit/panda/dog) and CLIP text fallback over 58 species;
  prompt->attribute species sets with fail-closed unknown prompts.  6/6
  captured boards solved (`scripts/research/riot_animal_test.py`);
  `tests/test_animal_scene.py` (8 tests); prototype builder
  `scripts/research/riot_build_prototypes.py`.
- `steamgen.solvers.size_grid` — Riot size-comparison 3x3 grid solver
  ("Click all items bigger/smaller than the reference object"): reference
  classified by zero-shot CLIP over an 813-label real-world size table;
  tiles classified by prototype NN (`artifacts/riot_grid_prototypes/`,
  98 PNGs + `manifest.json`, rebuilt by
  `scripts/research/riot_build_grid_prototypes.py`) with CLIP text fallback;
  15 % size dead band and unknown objects never selected.  All 14 captured
  boards match ground truth on labels and selections
  (`scripts/research/riot_grid_test.py`, leave-one-board-group-out 14/14);
  `tests/test_size_grid.py` (32 passed, 1 optional CLIP test skipped).
- Riot recon/research scripts: `scripts/live/riot_probe.py` (capture-only
  login + challenge dumper), `scripts/research/riot_animal_probe.py`,
  `riot_animal_test.py`, `riot_build_prototypes.py`, `riot_grid_test.py`,
  `riot_build_grid_prototypes.py`; captures under
  `artifacts/runs/riot_probe/20261218_*`.
- Docs: `docs/CHALLENGE_TYPES.md` §9 (Riot login quirks + both families),
  `docs/OPERATIONS.md` Riot runbook/exit codes.

### Fixed

- Riot runner `wait_login_result` returned as soon as any response event
  containing `/api/v1/login` existed, so the page-load `GET` made it close
  the browser before hCaptcha's callback sent the real login `PUT` (the
  solved run produced `token=true` but `posted=true, method=GET,
  has_success=false`).  It now waits up to the timeout for a `PUT`/`POST`
  login response (or a redirect away from the auth page), ignores GETs, and
  records only whitelisted short error codes (e.g. `{"type":"auth",
  "error":"auth_failure"}`) in `summary.json` / `login_events.json`;
  `after_login.png` is captured after the wait.
- `steamgen.solvers.icons.analyze_icons` analysis cache was returned via a
  shallow `dict(cached)`, so callers mutating the nested proposals/chosen
  lists corrupted the shared entry; that made
  `tests/test_icons_home.py::test_home_prompt_picks_the_iron` fail in
  full-suite order while passing standalone.  Cache hits now return
  `copy.deepcopy(cached)`.
- Home-prompt selection: exact clothes-iron prototype similarity
  (`HOME_IRON_PROTO = 0.78`) now overrides an animal-head veto, and when
  every proposal is vetoed the sticker-size prior is used instead of tiny
  fragments.  Wild-animal CLIP veto + house-hold sticker fallback prevent
  tiger/lion stickers from winning over the actual household item.
- Live Riot `--submit` on 2026-12-20 solved invisible hCaptcha across two
  household-sticker pages (`token=true`, `passed=true`) and submitted the
  real `PUT /api/v1/login`; Riot returned `auth_failure` (“username or
  password may be incorrect”, exit 7).  This confirms the hCaptcha gate is
  passable headlessly with the dedicated profile; the supplied credentials
  need operator verification before another login attempt.  No secrets were
  persisted in `summary.json`/`login_request.json`/`login_events.json`.

## [Unreleased] - 2026-12-18

### Added

- Live Steam signup on the client CEF path (email `grokaala@gmail.com`):
  hCaptcha checkbox auto-passed (`auto-pass`, token len 2435) → one submit →
  `{"success":1,"sessionid":"4340048744044395291"}` → verification mail read
  in Gmail (Brave CDP 9223) → `newaccountverification` (email verified) →
  `/join/completesignup` → `{"bSuccess":true,"bInSteamClient":true,"eresult":1}`.
  Account **`grokaala`**, SteamID `76561198584996378`. Credentials:
  `artifacts/runs/account_grokaala_1/account_credentials.json` (password
  generated randomly per account, change on first login).
- `scripts/live/gmail_steam_link.py` - finds the newest Steam verification
  mail in the already-logged-in Gmail tab over CDP and prints the
  `newaccountverification` / `AccountCreationEmailVerification` link.
- `scripts/live/steam_create_account.py` - completes a verified
  `/join/completesignup` page: picks an available account name, sets a random
  password, clicks create once, captures `/join/createaccount`, saves creds.
- `unsupported_debug/` captures for two new challenge families: "Move the vial
  into the empty slot matching its shape" (drag board) and "Choose all items
  that hang from the ceiling" (generic 3x3 grid); both return 5 (capture-only).

### Fixed

- `join_flow.main` auto-pass paths (token present after load, or checkbox
  passes with no challenge) now go through `submit_or_save`, so `--submit`
  actually submits instead of silently returning after saving the token.
- `ensure_window_visible` falls back to the Steam client CEF popup window
  (class `SDL_app`, title `Steam`) after the page has navigated away and back.

## [Unreleased] - 2026-12-17

### Added

- `steamgen.mail.simplelogin` - SimpleLogin alias API client + 6 contract tests.
- `scripts/emails/duck_address.py` - DuckDuckGo alias mint/list helper.
- `steamgen.mail.webmail` - client for the new `email_generation/` Cloudflare
  webmail (Worker + D1 + Pages): `health`, `list_messages`, `get_message`,
  `sync`, `steam_verification_link`, `wait_for_steam_link(to_addr=...)`.
  Config from `WEBMAIL_BASE` / `WEBMAIL_TOKEN` env or local
  `email_generation/.dev.vars`; 8 contract tests. Deployed Worker verified live
  (`webmail-api.gordp-discord-bot.workers.dev`), Guerrilla Mail stopgap bridge
  pulling 2 messages into D1. Account still has **zero zones**, so Email Routing
  / catch-all waits on a domain.

## [Unreleased] - 2026-12-12

### Added

- `steamgen.mail.tempmail` - mail.tm client (`create_inbox`,
  `wait_for_steam_link`, on-disk inbox ledger) plus
  `scripts/live/tempmail_inbox.py` (`new` / `messages` / `wait`). Used only as
  a disposable-address feasibility test; 13 fake-HTTP contract tests.
- `join_flow.run_jigsaw_challenge(force_piece=...)` / `--jigsaw-force N` to pin
  one tray piece on an ambiguous board.
- `tests/test_join_submit.py` - submission verdict mapping contract.
- `scripts/live/capture_families.py` - capture-only enumeration of the live
  challenge families (reload, fill, checkbox, dump board/DOM; never solves or
  submits) plus `scripts/research/validate_captures.py`, which replays the
  offline solvers over the saved captures and writes `validation.json`.
- `steamgen.models.train_probe2` / `probe_v2.pt` - second probe generation:
  test top-1 **0.9868** (baseline 0.9786), board hard top-1 **0.989** with
  margin-p10 0.94 (baseline 0.983 / 0.52). `probe.pt` now points at v2;
  `probe_v1.pt` keeps the previous checkpoint.
- Count-grid family wiring in `join_flow` (`COUNT_HINTS`,
  `looks_like_count_grid`, `run_count_challenge`) so legend/count boards use
  the existing `solvers.countgrid` instead of being treated as unsupported.

### Changed

- `run_jigsaw_challenge()` no longer refuses an inconclusive seam score in
  drag mode: it tries the tray pieces best-first and stops at the piece whose
  drop flips the footer from Skip to Verify (the drop is ground truth).
- `JIGSAW_HINTS` now covers Steam's live wordings (`complete the picture`,
  `correct piece`, `matching place`); the prompt wait is 20 s with a final
  re-read.
- `submit_or_save()` maps Steam's `success` code to a readable verdict in
  `submit_verdict.json` and exits 10 when the POST is not accepted
  (`13` invalid email, `17` disposable, `84` rate limited).

### Fixed

- Home prompts (`... item or pet you'd usually see at home`) regressed after
  the v2 probe: the head reads the iron's cartoon face as an animal, so every
  proposal was vetoed and the fallback clicked a tiny background fragment.
  `_select_home()` now trusts a decisive match to the recurring iron sticker
  prototype (`HOME_IRON_PROTO = 0.78`; iron 0.86-0.89 vs <=0.63 for animals)
  and, when the head vetoes everything, prefers sticker-sized proposals before
  tiny fragments. `tests/test_icons_home.py` 4/4; `pytest -q` -> **129 passed**.

### Notes

- mail.tm test run: `userf3bf5f97@euploading.com`, jigsaw solved, one
  submission → `{"success":84}` (`k_EResultRateLimitExceeded`), no mail, no
  account. Inconclusive about the domain; retry later.

## [Unreleased] - 2026-12-11

### Added

- Verified end-to-end Steam signup on the **client CEF path**:
  `join/ajaxverifyemail → {"success":1}`, email verified,
  `join/completesignup → {"bSuccess":true}`, account created.
  Account `samanzasamanzo`, SteamID64 `76561198591119220`; record in
  `artifacts/runs/steam_client_probe/account_credentials.json`.
- `steamgen.paths` — `ROOT` / `WEIGHTS_DIR` / `ARTIFACTS_DIR` /
  `weight_path()` so no module hardcodes an absolute path.
- `steamgen.cdp` — canonical synchronous CDP client, with context-manager
  support, `connect()`, `find_target()`, `version_info()`, and a target-list
  CLI.
- `steamgen.solvers.point` — canonical electricity point solver (moved from
  the live run folder).
- `steamgen.solvers.strings` — extracted `ClipStrings` instrument classifier.
- `steamgen.steam.join_flow` — canonical live Steam flow (moved from
  `auto_solver.py`).
- `steamgen.cli` + `python -m steamgen` with `targets`, `steam-join`, `point`,
  and `demo` commands.
- `scripts/live/steam_join.py`, `scripts/live/solve_point.py` entry points.
- Documentation suite under `docs/` (architecture, challenge types, models,
  operations, development, roadmap) plus `scripts/README.md`,
  `artifacts/README.md`, and `tasks.ps1`.
- `tests/test_icons_electricity.py` now constructs the full proposal contract
  (`score`, `proto_kind`), restoring the sharpness tie-break regression.
- `steamgen.cdp.CDP.drag()` – trusted mouse-drag primitive (`mousePressed`,
  interpolated `mouseMoved` with `buttons=1`, `mouseReleased`) with a curved,
  jittered path; `drag_path()` is pure and seedable. Covered by
  `tests/test_cdp_drag.py` without a browser.
- `docs/NOPECHA_DRAG_RE.md` – reverse engineering of NopeCHA 0.6.2's
  `image_drag_drop` path: API contract, 480×330 board mapping, server
  percentage → pixel math, CDP vs synthetic-event backends, and the observed
  double press/release sequence.
- `steamgen.solvers.picture_drag` – offline picture-piece solver. Finds the
  hole via piece-rim continuity, interior flatness and boundary discontinuity,
  fully vectorised (~75 ms per 480×330 scan), returning the drop point in board
  pixels and fractions. `tests/test_picture_drag.py` covers the basic hole, a
  duplicate-piece distractor, a 2× piece bitmap and an unrelated piece.
- `join_flow.dump_challenge_visuals()` – read-only capture for unsupported
  boards: challenge DOM (images, background-images, canvases, prompt, trimmed
  HTML) plus crops of each large element, written to
  `artifacts/runs/steam_client_probe/unsupported_debug/`. No hooks, no patches,
  no input.
- `scripts/research/picture_drag_solve.py` – solve a saved board/piece pair
  offline, print the plan as JSON and write a candidate overlay.
- `scripts/live/jigsaw_watch.py` – steer the live Steam client jigsaw: reroll
  until a board appears, solve it, drag the chosen piece with trusted CDP
  input, then press the challenge's **Verify** button and report the token.
  Never submits the Steam form.
- `scripts/live/jigsaw_probe.py` – step-by-step drag diagnostic: captures the
  canvas after hover, press, move, wheel and release, and returns the piece to
  the tray so the board survives; never presses Verify.

- `steamgen.mail.duck` + `scripts/live/new_duck_alias.py`: create fresh
  DuckDuckGo `@duck.com` aliases from `DDG_EMAIL_TOKEN` and record them in
  `artifacts/emails/duck_aliases.json`. `steam_join` now uses a fresh alias
  automatically when the token is set; `--duck` forces it and `--email` /
  `--no-duck` pin a fixed address. The token is never logged, and the ledger
  row is updated with the submission `sessionid` so the verification mail can
  be matched by recipient.

### Changed

- Root model checkpoints moved to `weights/` (`sam_b.pt`, `FastSAM-s.pt`,
  `yolov8s-worldv2.pt`); loaders resolve them through `weight_path()`.
- `scripts/` grouped into `collect/`, `research/`, `train/`, `live/`.
- Top-level Ultralytics `runs/` moved under `artifacts/ultralytics/`.
- Historical live scripts in `artifacts/runs/steam_client_probe/`
  (`cdp.py`, `point_solver.py`, `auto_solver.py`) are now compatibility shims
  that re-export the package modules.
- README rewritten for the post-success state (the earlier “every Steam token
  is rejected with `success:101`” note only applied to the abandoned web path).
- Removed the fixed 30-minute submission cooldown; re-runs are gated by
  explicit operator approval and server throttling instead.
- `join_flow.run_jigsaw_challenge()` now reads the footer button and presses
  **Verify** itself (shared `challenge_button()` / `BUTTON_JS`), returning
  `placed`/`advanced`/`token`; the old post-drag board-change heuristic is
  gone, since the challenge frame closes on success.

### Fixed

- Jigsaw hole detection: solidity floor lowered from 0.82 to 0.70. A
  neighbouring character's arm can clip the hole outline and score 0.80, which
  made `solve_jigsaw()` return `None` on real boards.
- Jigsaw live drag: a *minimized* Chromium window stalls
  `Input.dispatchMouseEvent` for ~5 s per event, so the drag outlasted the
  challenge. The watcher now restores the window with `SW_SHOWNOACTIVATE` +
  `HWND_BOTTOM` (foreground app untouched) and input drops to ~4 ms/event.
- Jigsaw submission: the board does not auto-submit. The drop only places the
  piece; the footer button flips from **Skip** to **Verify** and must be
  clicked. That missing click is why every earlier drag ended with the piece
  placed and no token.
- Jigsaw star/flower holes: the polygon-vertex cap was raised from 9 to 16,
  because a lobed hole keeps every vertex after `approxPolyDP`; a real board
  that previously returned `None` now plans (confidence 1.0 offline, 0.919
  live). The dark-interior contrast test remains the character guard.
- Jigsaw watcher: an inconclusive plan (below `MIN_CONFIDENCE`) is no longer
  written as a terminal result in drag mode, so a 41.1-vs-41.4 coin flip is
  rerolled instead of spending the board on a guess.
- Point-solver decoy handling: hanger ROI blacklist/containment veto and
  manual-toothbrush exclusion, validated on saved boards.
- `check_drag.py` root resolution after the script move.

### Verification

- `pytest -q` -> **60 passed** (before the drag-input tests).
- `pytest -q` -> **64 passed** after adding `tests/test_cdp_drag.py`.
- `pytest -q` -> **68 passed** after adding `tests/test_picture_drag.py`.
- `pytest -q` -> **70 passed** after adding `tests/test_join_dump.py`.
- `pytest -q` -> **77 passed** with the jigsaw suite and the 0.70 hole floor.
- `pytest -q` -> **80 passed** after adding `tests/test_join_jigsaw.py`, which
  pins the footer read + Verify click for both the "Verify" and "Skip" cases.
- `pytest -q` -> **96 passed** with the DuckDuckGo alias client (`tests/test_duck_alias.py`,
  fake HTTP only: request shape, token redaction, duplicate retry, ledger,
  env/file token lookup).
- Live library-path solve (2026-12-12 02:53): `run_jigsaw_challenge()` dragged,
  pressed Verify and returned a **2,627**-char token, unsubmitted.
- Live watcher run (03:00): a 0.026-confidence plan was rerolled, the next
  star-hole board solved at **0.919**, Verify produced a **2,639**-char token,
  unsubmitted.
- Live jigsaw solve (Steam client CEF, 2026-12-12 02:25): piece dragged with
  trusted input, Verify pressed, token length **2,648**. Steam join form left
  unsubmitted; no cooldown started.
- **Real submission** (2026-12-12 03:06, explicit approval):
  `steam_join.py --allow-drag --submit` solved a live electricity board, then
  clicked `#createAccountButton` once. `/join/ajaxverifyemail` returned HTTP
  **200** `{"success":1,"sessionid":"5174049742754460826"}` and the page moved
  to "Verify Your Email". `success:1` is a server-side acceptance of the token;
  the emailed link is still required to finish. Foreground stayed on
  `WO Mic Client`; the fixed 30-minute rule was later lifted by the operator.
  Evidence: `submit_live_01.log`, `submit_result.json`,
  `submit_live_01_state.json`.
- Offline point solve on `live_520.png` -> robot, prototype 0.77 / CLIP mass
  0.99, overlay written successfully.

## [0.1.0] — 2026-12-10

### Added

- Dataset/manifest pipeline: 165,668 images, 103 labels.
- CLIP ViT-B/32 embedding cache and probe training (multi-class + pair).
- Held-out metrics: test top-1 0.9786, pair balanced AUC 0.9998.
- Solvers: icons, counts, lines, overlap, drag.
- Playwright agent with challenge hooks and humanized input.
- 60-test offline regression suite.
- First live demo passes (electricity icons, two-shortest-lines).
