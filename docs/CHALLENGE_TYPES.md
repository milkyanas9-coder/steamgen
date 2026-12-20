# Challenge types

Every family observed on the demo keys and on Steam's join widget, with the
prompt text, layout cues, solver, and current live status.

Status legend: **✅ verified pass**, **🟡 built / offline-tested**, **❌ not
automated**.

---

## 1. Electricity point board ✅

**Prompts**

- “Select the item that uses electricity to work”
- “Click the item that needs electricity”
- “Find all the items powered by electricity”
- “Select every item that uses electricity”
- “Select all items that use electricity to work”

**Layout.** `request_type=image_label_area_select`, `shape_type=point`.
Widget 520×570: teal prompt bar, white gap, photo collage at
`(20,145,480,320)`, footer with Next/Verify. The collage is letterboxed 2×
into the 1000×940 solver canvas.

**Solver.** `steamgen.solvers.point.analyze_point_board()`:

1. `icons.analyze_icons()` proposes sticker masks on the canvas.
2. Score each proposal two ways:
   - **prototype cosine** against captured irons, robots, batteries, vacuums
     (`artifacts/icon_prototypes/`), floor `0.86`, strong `0.90`;
   - **CLIP electric mass** over 21 electricity classes, floor `0.70`.
3. Veto decoys:
   - hanger prototype (`hanger_client.png`, `hanger_live.png`) ≥ 0.80 vetoes
     the ROI and any sub-proposal centred inside it;
   - manual toothbrush is a semantic decoy (CLIP calls it “electric” from
     shape); its class is excluded from the electric set.
4. Selection:
   - singular prompts → best strong prototype, else best CLIP mass;
   - “every/all/each” → union of near-exact prototype matches (deduped by
     IoU/containment), e.g. three identical irons.
5. Never return an empty board (`min_shapes_per_image == 1`): fall back to the
   single most electricity-looking proposal.

**Two-page flow.** Click picks → `Next` → solve page 2 → `Verify` → poll
`h-captcha-response`. A token of ~2.6 k chars is success.

**Observed quirks.**

- Tokens are single-use and short-lived; refresh the token/gid immediately
  before submitting.
- A wrong first page yields no token; reload a fresh challenge.
- The expected target may be a toy robot, flashlight, iron, kettle, vacuum,
  lamp, battery, hair dryer, microwave, fan, radio, clock, camera, phone.
- A clothes hanger and a manual toothbrush are recurring **non-electric**
  decoys.

**Status.** ✅ The final live run used this family: 2 pages, first 2 irons,
then 3 irons; token 2,643 chars; Steam accepted the signup.

---

## 2. Instrument grid (“instruments that have strings”) 🟡

**Prompt.** “Select all images with musical instruments that have strings” /
“instruments that have strings”.

**Layout.** 3×3 tile grid; tiles exposed as
`[aria-label^="Challenge Image"]`; ~9 tiles. Footer `Verify Answers`.

**Solver.** `steamgen.solvers.strings.ClipStrings`:

- CLIP text ensembles for 18 instrument classes (piano, violin, guitar, cello,
  harp, banjo, mandolin, ukulele, …).
- `scores = string_mass − 1.5·accordion − 1.0·xylophone − 0.8·(drum kit+cymbal)`.
- Selection: 3 by default; 4/5 only with strong evidence; 2 only when the
  third tile has none.

**Status.** 🟡 Built, self-test runs on 9 saved tiles, but no accepted live
submission yet. hCaptcha served this family once and it was already in a
“Please try again” state, so it was not attempted.

**Next.** Capture a clean live board, log per-tile scores/selection, and run
one operator-approved submission.

---

## 3. Count grid 🟡

**Prompt.** “Click on the images that appear in the legend” / count-style
animal grids.

**Layout.** Legend strip above a photo grid; legend pairs like
`1× [red panda]`, `1× [tiger]`; several copies of each animal in the grid.

**Solver.** `steamgen.solvers.countgrid.solve_count_grid()`:

1. Detect bright rounded tiles in the lower canvas.
2. Detect saturated legend blobs in the strip.
3. Embed legend icons and tile interiors with CLIP.
4. Select every tile close to a legend icon's best match.

**Status.** 🟡 Offline tests cover grids; live Steam runs have served the
family (including a white chicken target) but the accepted-submission sample
is small.

---

## 4. Two shorter lines ✅ (demo)

**Prompt.** “Please click on the TWO lines that are shorter”.

**Solver.** `steamgen.solvers.lines.solve_short_lines()`:

- SAM masks → stroke proposals;
- skeleton longest-path length ranking;
- deterministic shape/flat-paint cues reject photo ridges;
- pick the two shortest accepted strokes.

**Status.** ✅ Verified passes on the public demo in earlier runs. Not the
Steam client path.

**Known limitation.** SAM misses unusual strokes; CPU SAM is disabled unless
`STEAMGEN_ALLOW_CPU_SAM=1`.

---

## 5. Overlap lattice ✅ (demo)

**Prompt.** “Click on all cells where two lines overlap”.

**Solver.** `steamgen.solvers.overlap_grid.solve_overlap()`:

- Fixed 8×8 lattice over the task ROI.
- Sample 9×9 HSV patches 26 px along the four arms of each lattice point.
- A cell is a crossing when arm hues differ by ≥ 22°.
- Supports translation-only lattice refinement.

**Status.** ✅ Offline regression + demo runs. Not the Steam client path.

---

## 6. Drag puzzles ❌

Two different families are both called “drag”. They share input plumbing but
not a solver.

### 6a. Canvas match-3

**Prompt.** “Drag the tile where it will line up three matching shapes”.

**Layout.** 4×5 sparse match-3 board plus a spare tile in a right-hand tray;
glyph tokens; a “Move” hint pill.

**Solver.** `steamgen.solvers.drag.solve_drag()`:

- pure OpenCV/numpy grid + badge + glyph classification;
- rank empty cells by the line length the spare tile would complete;
- optional CPU CLIP fallback for unmatched glyphs.

**Status.** 🟡 Solver exists and is offline-tested, but the live flow does not
yet perform the pointer drag. When this task appears, the run is abandoned and
a fresh challenge is requested.

### 6b. Hexagon jigsaw (Steam client, canvas)

**Prompt.** ?Drag the matching puzzle piece into the gap to fix the image?.

**Layout.** One 500?470 CSS canvas (2? backing store) inside the 520?570
widget. A cartoon picture occupies the right side; a single hexagonal hole is
cut out of it. On the left is a tray of two hexagonal pieces, each with a
?+ Move? pill above it: one is the exact crop cut from the hole, the other is a
decoy. Nothing is exposed in the DOM ? the whole board is painted on the
canvas, so detection is pixel-only. Captured example:
`artifacts/runs/steam_client_probe/drag_capture/canvase_00.png`, fixture
`tests/fixtures/jigsaw_steam_01.png`.

**Solver.** `steamgen.solvers.puzzle_drag.solve_jigsaw()`:

1. Canny contours (`RETR_LIST`) split the board into candidate polygons.
2. **Hole**: the only closed, near-convex (solidity >= 0.70) polygon in the
   picture region whose interior is markedly darker than the ring outside it.
   The floor has to stay low: a neighbouring character's arm can clip the hole
   outline and drop a clean board to 0.80, which an earlier 0.82 cut rejected.
   Holes are not always hexagonal: star/flower shapes keep every lobe after
   `approxPolyDP`, so the vertex cap is 16 (was 9) and the dark-interior
   contrast stays the real guard against characters.
3. **Pieces**: closed square-ish contours in the tray after the two "+ Move"
   pills are painted out.
4. **Match by seam continuity**: sample the picture just *outside* the hole
   (+4 px) and each piece just *inside* its rim (+5 px, past the drawn
   outline), in angular order; rotate the piece through the full circle
   (-180..175 in 5 degree steps) and keep the rotation with the lowest
   median + mean per-channel difference. The 5 px inset matters: at 3 px the
   piece outline contaminates every sample.
5. The winner is the piece with the lower score; confidence is derived from the
   margin between first and second (single-piece boards use an absolute
   threshold). Exact piece/hole centres are returned in bitmap pixels, plus
   `scale` so callers can convert back to CSS pixels.

Verified on the captured board: correct piece 23.5 vs decoy 34.4 (margin 0.32
? confidence 1.0), and pasting the chosen piece into the hole is seamless
while the decoy is visibly wrong. Full solve ? 170 ms at 1?.

**Input.** `steamgen.cdp.CDP.drag()` emits a trusted
`mousePressed -> mouseMoved(buttons=1) -> mouseReleased` path in page-space
coordinates (challenge iframe offset + canvas rect + canvas pixels / backing
scale). One piece per drag.

The board **does not auto-submit**. After the drop the piece sits under a
rounded selection frame with its "+ Move" pill, and the challenge footer
button switches from **Skip** to **Verify**; the answer is only evaluated when
Verify is clicked. That button is both the placement detector and the submit
step, so a drag-only run ends with the piece placed and no token. The footer
button is DOM (not canvas), so it is read and clicked through the same iframe
session. Verified live on 2026-12-12: drag + Verify produced a 2.6 kchar
`P1_...` token with the form left unsubmitted.

Notes from the live runs:

- a *minimized* Steam window stalls `Input.dispatchMouseEvent` for ~5 s per
  event; restoring it with `SW_SHOWNOACTIVATE` + `HWND_BOTTOM` keeps the
  foreground app untouched and drops input to ~4 ms per event;
- the challenge canvas is 500x470 CSS inside the 520x570 frame at 2x backing,
  so coordinates are `iframe_rect + canvas_rect + canvas_px / scale`;
- "Please try again" is painted under the canvas on every board in this flow
  and is **not** a dead-challenge signal; the board still accepts an answer;
- `join_flow.run_jigsaw_challenge()` performs the same footer read + Verify
  click as the watcher (shared `challenge_button()`), so the library path no
  longer relies on a post-drag board comparison;
- the seam score is not always decisive: a two-piece tray can score within
  ~0.5 of each other (confidence 0.017 on the 2026-12-12 "Complete the
  picture..." board). In that case the library path treats the **footer** as
  ground truth and tries the tray pieces best-first, stopping at the piece
  whose drop flips Skip to Verify; `--jigsaw-force N` pins one 0-based piece
  instead. The capture-only default still refuses a low-confidence board.
- a plan below `MIN_CONFIDENCE` (0.55) is not acted on in capture-only mode:
  `jigsaw_watch.py` rerolls instead of spending the board on a coin-flip
  piece.

**Status.** Done. Solver + regression tests + capture-only wiring + live
trusted drag; a live board was solved end-to-end (drag, Verify, token) without
submitting the Steam form.

### 6c. Picture piece (`image_drag_drop`, not seen on Steam yet)

**Prompt.** ?Complete the picture by dragging the correct piece into place?.

**Layout.** A board image with one or more draggable pieces. The challenge JSON
carries `tasklist[].entities[]` with `entity_id`, `entity_uri`, `coords`
(centre, board pixels) and `size`; the board space is 480?330. This is the
family NopeCHA's reference client handles; the Steam client has not served it
so far.

**Solver.** `steamgen.solvers.picture_drag.solve_piece_drag()` locates the hole
the piece was cut from. It scores every candidate rectangle with three cues:

- **continuity** ? the piece rim vs. the board pixels just outside the hole
  (the strongest cue: the piece is a photographic crop);
- **flatness** ? low gradient energy inside hCaptcha's mask;
- **boundary discontinuity** ? a visible rim at the hole edge.

All maps are computed with integral images and four `matchTemplate` edge
strips; a full 480?330 scan is ~75 ms. `target_center` is in board pixels and
`target_fraction` converts to hCaptcha's 0-1 board coordinates. Offline tests
cover the basic hole, a duplicate-piece distractor, a 2? piece bitmap scaled to
the entity size, and an unrelated piece (rejected below the confidence floor).
Offline overlay CLI: `scripts/research/picture_drag_solve.py`.

---

## 7. Passive / auto token ✅

Sometimes hCaptcha issues a token without a visible challenge (trusted
session/profile). The flow reads `h-captcha-response` after the checkbox and
saves it immediately; no solving is required.

---

## 8. Unsupported / unknown

Anything not matching the above (e.g. a new prompt or a rotated layout) is
logged with a screenshot (`unsupported_challenge.png`) and the run exits
without submitting. Add a new family in `agent/dispatch.py` and a solver
module, then a regression test on a captured scene.

---

## 9. Riot Games sign-in — hCaptcha 🟡

`authenticate.riotgames.com` embeds hCaptcha in **invisible mode**
(`#frame=checkbox-invisible`).  Logging in with the operator-supplied account
(`RIOT_USER` / `RIOT_PASS`; **login only, never signup**) and clicking
`button[data-testid="btn-signin-submit"]` opens the challenge iframe
`hcaptcha.html#frame=challenge&id=<same id>`.  One challenge per login submit.

**Sitekey.** `019f1553-3845-481c-a6f5-5a60ccf6d830`.

**Shared quirks.**

- Failed / unsolved challenges never reach `/api/v1/login` POST, so a
  capture-only run does not spend login attempts.
- The `Skip` button stays `aria-disabled="true"` on a fresh board (it cannot
  be used to reroll).
- The `"Please try again ⚠️"` footer appears on every fresh Riot board too —
  not a dead-challenge signal.

**Capture harness.** `scripts/live/riot_probe.py` (capture-only) logs in and
dumps the challenge DOM (`dom.html`, `dom.json`), iframe screenshot
(`frame.png`), each `.task` (`tileNN.png`) and any `<canvas>` backing store
(`canvasNN.png`) under `artifacts/runs/riot_probe/<stamp>/attemptNN/`.
Recon captures live in `20261218_233832`, `233919`, `234004`, `234035`,
`234149`, `234348`.

**Runner.** `steamgen.riot` + `scripts/live/riot_solve.py` uses the system
Chrome, classifies the board (`size_grid` / `identify_grid` /
`electricity` / `towers` / `animal_scene` / `shape_drag` / `odd_row`), runs the
matching solver and is **capture-only by default**; `--submit` (explicit
operator approval only, one challenge per run) clicks the plan and Verify,
never Skip.  Runbook and exit codes: `docs/OPERATIONS.md` (“Riot sign-in”).

**Live status (2026-12-20).** The supplied credentials are valid: a manual
Brave login and a plain-Chrome login driven by OS-level input both reached
Riot's emailed-code “Verification Required” screen in ~3 s after a single
submission, with no visible hCaptcha challenge.  The Playwright/CDP path
(previously the only engine) passed the web-SSO PKCE flow and even solved a
visible hCaptcha (`token=true`, `passed=true`), but Riot answered
`PUT /api/v1/login` with HTTP 200 `{"type":"auth","error":"auth_failure"}`
for the same valid credentials; CDP-controlled browsers tripped hCaptcha's
automation risk signal.  Starting from `https://www.riotgames.com/en` and
clicking the header **Sign In** uses the web SSO flow (`prod-xsso-riotgames`)
and, in a plain-Chrome OS-input test, returned to the homepage logged in in
~3 s with **no email-code prompt**; the profile stored Riot's SSO session
cookies (`__Secure-access_token`, `__Secure-session_state`, xsso refresh
token).  The `--native --submit` engine (`steamgen.riot.native_chrome`) now
uses this main-site flow: plain system Chrome, dedicated persistent profile
`%LOCALAPPDATA%\steamgen\riot-profile-native`, no CDP/automation flags,
exactly one Sign In click, and post-login verification that the profile holds
an unexpired Riot session cookie (metadata only; values never read/logged).
`--native --background --submit` runs the same flow with Chrome confined to a
unique private Windows desktop: posted window messages deliver trusted
click/Unicode page events without activating the window, `PrintWindow` handles
diagnostics, and the user's foreground app/cursor are untouched.  If Riot ever
still shows the email gate it stops there with exit code `8` (foreground mode
leaves the window open for the operator to enter the emailed code; background
mode closes it without typing a code); an existing unexpired profile session
is reported as success without typing credentials.  The Playwright engine
remains for hCaptcha board capture/research.  No credentials/tokens/cookies are
written to artifacts (native snapshots redact the credential form and Chrome
password popup).

### 9a. Canvas animal sticker scene 🟡

**Prompt.** e.g. “Click the animal with paws” (one attribute / species per
challenge); footer shows `page 1 of 2` when there are two boards.

**Layout.** A single `<canvas>` in the challenge iframe: 500×470 CSS at
`(10, 10)` inside the 400×600 iframe, backing store **1000×940**.  The scene
is a gradient/plaid background with 4–7 opaque die-cut cartoon animal
stickers with a white outline.  Species pool seen across the 6 captured
boards: Siamese **cat** (brown face, cream body), **pig**, **zebra**,
**giraffe**, **rooster/chicken**, **duck**.  The cat is the only pawed animal.

**Solver.** `steamgen.solvers.animal_scene`:

1. `analyze_animal_scene(canvas_bgr, prompt)` crops the task ROI
   `canvas[270:910, 20:980]`, runs SAM automatic proposals
   (`icons._sam_proposals`), keeps masks with area ≥ 4000, bbox side ≥ 45 and
   sticker boundary contrast `icons._sticker_boundary(...).edge >= 55`
   (background plaid blobs score ~17–27 with no white rim; stickers score
   104–221).  Nested/duplicate proposals are collapsed to the largest mask
   (same rule as the Steam icon boards).
2. Each sticker is embedded twice with CLIP ViT-B/32
   (`icons._encode_patches`): masked sticker patch on gray + padded bbox crop;
   the two unit vectors are averaged.
3. **Species call**: nearest masked-sticker prototype from
   `artifacts/riot_prototypes/<species>_NN.png` (captured live stickers,
   regenerated by `scripts/research/riot_build_prototypes.py`).  A prototype
   cosine ≥ 0.82 wins (`source="prototype"`); otherwise the CLIP zero-shot
   text distribution over 58 animal species is used (`source="text"`).
   Prototypes are required for the Siamese cat: CLIP text alone reads the
   brown face as rabbit/panda/dog (attempt05 cat: text cat 0.53 / rabbit 0.35,
   prototype cat 0.97).
4. **Prompt → target set**: `parse_prompt_targets(prompt)` maps phrases
   (`paws`, `hooves`, `feathers`, `wings`, `trunk`, `long neck`, directional
   groups, direct species/groups like `bird`/`farm animal`) onto species sets
   in `ATTRIBUTE_SPECIES`; an unknown prompt yields an empty set (fail closed,
   no click).
5. Click point = `icons._click_point` of the matching sticker mask; returned
   in 1000×940 **canvas backing** coordinates.  The runner maps them to page
   coordinates via iframe box + canvas CSS rect + `canvas_px × css/backing`.

**Status.** 🟡 Offline: 6/6 captured boards solved
(`scripts/research/riot_animal_test.py`, including 1×-screenshot boards
upscaled to 1000×940); regression `tests/test_animal_scene.py` replays the two
hardest full-res boards (8 passed, 3 model-free prompt tests + 2 boards).
`scripts/research/riot_build_prototypes.py` rebuilds the prototype bank.
Live submission pending operator approval.  Multi-page boards (`page 1 of 2`)
are looped by the runner: solve page, click mapped points, click Next, re-read
the fresh canvas, then Verify on the last page.

### 9b. Size-comparison grid 🟡

**Prompt.** “Click all items bigger than the reference object” (sibling
prompt expected: “smaller than…”).

**Layout.** DOM grid inside the 400×600 challenge iframe: a 90×90 reference
object `.image` in the header (`https://imgs.hcaptcha.com/<token>` bg) and a
3×3 grid of `.task[aria-label="Challenge Image N"]` tiles (120×120 CSS each,
`https://imgs3.hcaptcha.com/tip/<hash>/<hash>.jpeg` backgrounds, 128×128 JPEG
originals stored as `src_tileNN.jpg` in the captures).  Recurring objects:
basketball (reference), surfboard, smartphone, white game controller, robin.

**Solver.** `steamgen.solvers.size_grid`:

1. `parse_size_prompt(prompt)` yields `"bigger"` / `"smaller"` for
   “bigger/larger than the reference object” and “smaller than the reference
   object”; anything else is `("", "")` (fail closed).
2. **Reference**: zero-shot CLIP text against a curated 813-label real-world
   size table (typical longest dimension in cm, ~100 aliases).  Unknown or
   low-confidence references select nothing.
3. **Tiles**: appearance prototypes from `artifacts/riot_grid_prototypes/`
   (98 PNGs + `manifest.json`: 23 smartphone, 26 surfboard, 27 game
   controller, 22 bird — all 128×128 originals captured from live boards)
   win at cosine >= 0.75 with margin >= 0.04; otherwise CLIP text fallback
   (>= 0.45, margin >= 0.02), else unknown.
4. **Selection**: `_select_indices(ref_size, tile_sizes, direction)` with a
   15 % dead band (`SIZE_MARGIN = 1.15`) skips near-threshold objects and
   never selects unknown tiles.  Output is sorted 0-based tile indices
   (row-major DOM order), plus reference/tile detail dictionaries and
   optional standard 400×600 iframe tile centres.
5. In the runner, tiles are clicked by DOM index (`frame.locator(".task").nth(i)`),
   then the Skip→Verify button morph is awaited and the primary button is
   clicked once.

**Validation.** `scripts/research/riot_grid_test.py` replays all 14 captured
grid boards (11 unique; 3 duplicate pairs) and reports **14/14 boards
selection-accurate and 14/14 tile-label accurate**; leave-one-board-group-out
prototype check also scores 14/14.  Every reference is classified
`basketball` (24 cm, CLIP text sim ~0.32); surfboards (bigger) are selected,
while smartphone / game controller / robin (smaller) are not.
Prototype bank rebuilt with `scripts/research/riot_build_grid_prototypes.py`;
tests in `tests/test_size_grid.py` (32 passed, 1 CLIP integration test
skipped unless `STEAMGEN_RUN_CLIP=1`).

**Status.** 🟡 Built + offline-validated on all captured boards; the runner's
bridge was replayed offline through the exact `analyze_grid_board()` path
(`selected [2, 3, 8]` on `234149/attempt01_c01`).  Not yet submitted live.
Note: reference image tokens (originals kept as `src_tileNN.jpg` for tiles)
are cropped from the 90×90 header for the two `233832` boards because their
signed URLs had already expired (403); the live runner downloads them
immediately after reading the board.

### 9c. Odd-row grid (“Click the object that is different from its row”) 🟡

**Prompt.** “Click the object that is different from its row”.

**Layout.** One `<canvas>` in the challenge iframe: 500×470 CSS at `(10, 10)`,
backing store **1000×940**. A 4×4 grid of 3D block objects. Exactly one row
contains the odd object — three identical objects plus one that differs — and
the other three rows are uniform sets of four identical objects each. The task
is to click that single odd object. Two pages: the footer reports
`page 1 of 2` (Skip `aria-label` “Skip Challenge, page 1 of 2”, `crumbs = 2`).
Page 1 has **no Verify/Next button** — the only `.button-submit` is **Skip**
(plus EN, About and an empty `A`). Captured board:
`artifacts/runs/riot_solve/20261219_123740/board.json` + `canvas.png`.

**Solver interface.** `steamgen.solvers.odd_row.analyze_odd_row(canvas_bgr,
prompt, debug_path=None)` returns
`{"points": [[x, y]], "rows": [...], "scores": {...}, "detail": {...},
"ambiguous": bool, "reason": str}`: one click point on the single odd object
in 1000×940 canvas-backing coordinates (empty `points` + `ambiguous=True`
fails closed). The runner bridge
`steamgen.riot.solvers.analyze_odd_row_board` decodes the canvas data URI,
imports the solver lazily, normalises the points to floats and returns
`{family: "odd_row", points, rows, detail}`. Any import failure, missing
canvas or solver crash becomes `SolverUnavailable` (exit 4); the solver's own
`SolverUnavailable` passes through. Registered in
`DEFAULT_ANALYZERS[FAMILY_ODD_ROW]`.

**Classification / plan.** `classify_board` returns `family="odd_row"`
(`reason="odd-one-out row grid: click the object that differs in each row"`)
for a large canvas whose prompt matches “different … row”, checked before the
`animal_scene` fallback. Small canvases or other prompts stay
`unsupported` / `animal_scene` (fail closed). `build_plan` emits
`solver="odd_row"`, `targets` = the solver points (one odd-object click per
page), one `kind="canvas"` action per point with backing `point` and page-space
`page` mapped via
`canvas_point_to_page` (iframe box + canvas CSS rect × backing/CSS scale),
`button={"selector": ".button-submit", "expected": ["verify", "next",
"submit"]}`, and notes stating the page count and that Skip is never clicked.

**Runner (`--submit`) mechanics.** Page 1 is analysed during the normal
capture step; on `--submit` the runner clicks each page's planned odd-object
canvas point (humanised, `click_canvas_points`), then:

1. if an enabled primary Verify/Next/Submit button is present (now or during
   polling), clicks **exactly one** — never Skip;
2. otherwise waits for the board to advance: the `page X of Y` indicator /
   page dots moving forward, the prompt changing, or the canvas bitmap
   changing (`board_advanced` compares page indicator, prompt and a SHA-1
   digest of the canvas data URI; a newly appeared Verify button or an
   unchanged re-render is *not* an advance).

On advance it saves `board_page{N}.json` / `canvas.png`, re-classifies the
fresh board (must still be `odd_row`), re-runs the analyzer, writes
`analysis_page{N}.json` + `plan_page{N}.json`, and repeats for up to
`min(classification["pages"], --max-pages)` pages (2 for the captured board).
After the final page the runner calls `wait_for_pass` as for the other
families (hCaptcha is expected to auto-submit after page 2, or a Verify button
may be clicked if one appears). Capture-only default (`submit=False`) never
clicks a point, never advances a page and never presses a button; it writes
the page-1 plan only.

**Fail-closed behaviour.**

- No Verify/Next button and the board does not advance within the poll window
  (6 s) → exit 1 (`EXIT_ERROR`) with “no Verify/Next button and the board did
  not advance; not clicking Skip”; **no further clicks**.
- Board advances past the page budget, or the next page classifies as another
  family → exit 1, stop before clicking the new page.
- Page 2 analyzer returns no targets → exit 5 (`EXIT_NO_TARGETS`), no clicks.
- Page 2 analyzer raises `SolverUnavailable` → exit 4; solver crash → exit 1.
- Skip is never returned by `find_primary_button` (blocked labels include
  `skip`, and the button must be `.button-submit` with a Verify/Next/Submit-style
  label).

**Status.** 🟡 Runner integration, board helpers and mocked tests are in place
(`tests/test_riot_runner.py`, single odd-object click per page). The solver
`steamgen.solvers.odd_row` (`analyze_odd_row` / `solve_odd_row`) is
implemented in pure OpenCV/NumPy: grid detection + whole-board homography,
per-cell high-pass/gradient features, coarse-to-fine masked-NCC alignment for
all 120 cell pairs, column-pair normalised similarity, global uniqueness +
leave-one-out row oddity consensus with fail-closed thresholds, and a click
point at the odd object's edge-energy centroid mapped back through the
inverse homography.  Offline tests in `tests/test_odd_row.py` (synthetic
board, contract/fail-closed cases, debug overlay, captured B1/B2 gated by
`STEAMGEN_RUN_ODD_ROW=1`) and the synthetic stress harness
`scripts/research/oddrow_stress.py` run on GitHub Actions (see `docs/CI.md`).
Live page-advance behaviour is **unconfirmed**: whether page 1 auto-advances
immediately on the odd-object click, after a short delay, or only reveals a
Next button is not yet observed live; the runner handles all three and fails
closed otherwise.  Live submission is owned separately / pending live
validation.

### 9d. Canvas electricity / household sticker scene 🟡

**Prompt.** e.g. “Select the item that uses electricity to work” and other
`electricity` / `electric` / `electrical` / `battery` phrasings, or household
phrasings such as “Select the item or pet commonly found at home” / “Click the
item or pet you’d usually see at home”; often 2 pages.  Both classify as
`family="electricity"` and use the `icons` solver (`category="electricity"` or
`category="home"`).

**Layout.** Same direct `<canvas>` as §9a (500×470 CSS, 1000×940 backing,
solvers use the ROI `canvas[270:910, 20:980]`): a gradient background with
~5 opaque kawaii stickers.  Live page 1 (`artifacts/runs/riot_solve/
20261219_154516/canvas.png`, copied to `tests/fixtures/electricity/
r6_canvas.png`) showed a pink/white eraser, green game controller, yellow
clothes hanger, manual toothbrush and blue-handled scissors; the game
controller is the electricity target.  A later live household board
(`artifacts/runs/riot_solve/live_towers_fix/canvas.png`, copied to
`tests/fixtures/electricity/home_lamp.png`) showed a green lamp, tiger, lion,
penguin, crocodile, snake-like and small background stickers; the lamp is the
target.  This is distinct from the Steam `.task`/point widget described in §1,
even though both use `icons.analyze_icons`.

**Classification / plan.** `classify_board` matches
`\b(?:electricity|electric|electrical|battery)\b` on a large canvas before
the generic `animal_scene` fallback and returns `family="electricity"`;
`build_plan` emits `solver="icons"` with canvas-backing points mapped to page
space.  The bridge `steamgen.riot.solvers.analyze_electricity_board` decodes
the canvas data URI, calls `steamgen.solvers.icons.analyze_icons(image,
prompt)` lazily and returns `{family, points, detail}`; registered in
`DEFAULT_ANALYZERS[FAMILY_ELECTRICITY]`.

**Selection.** `icons._select_electricity` (`category="electricity"`):
`controller` was added to the target prototype kinds with prototype
`artifacts/icon_prototypes/controller_r6p0.png` captured from the live
board.  A trusted prototype match at `proto_sim >= 0.86` is decisive (an
exact iron/robot/battery/vacuum/controller sticker wins regardless of CLIP
noise); below that, the CLIP positive-minus-decoy label margin selects unseen
electric stickers (floor `+0.05`, `+0.06` for every/all prompts; eraser,
scissors, toothbrush and hanger land near or below zero), tightening a
union-like mask to a contained sticker when its margin is comparable.
`tests/test_icons_electricity.py` pins the live capture click `(335, 544)`
on the controller bbox `(249, 475, 171, 154)` and the eraser rejection.

**Household selection.** `icons._select_home` combines the multi-class animal
head with a zero-shot CLIP wild-animal veto (`HOME_WILD_LABELS`, 35 species):
a proposal is wild when its best wild-animal similarity is at least
`home_sim + HOME_WILD_MARGIN` (`0.02`).  Wild stickers (tiger/lion/penguin/
crocodile) are never eligible; if every proposal is vetoed by the animal head,
the sticker-edge + wild veto (`home_sticker_ok`) and then the sticker-area
prior are used as fallbacks.  `tests/test_icons_home.py::
test_home_prompt_picks_the_lamp_on_riot_capture` pins one click inside the
lamp box `(238, 365, 149, 162)` on `home_lamp.png`; the pre-existing iron
captures still pass.

**Runner.** Multi-page `--submit` flow mirrors `animal_scene`: click the
planned canvas point(s), wait for primary `Next`/`Verify`, advance via
`wait_board_change` after `Next` and re-read/re-solve the next canvas (must
stay `electricity`), then `Verify` on the last page and `wait_for_pass`.
Live status: classification + page-1 solver validated on the saved capture;
multi-page live submission of the electricity board not yet observed.  A live
household-sticker board on 2026-12-20 was solved across both pages (one lamp
click per page, token `true`, `passed=true`), reaching `/api/v1/login` where
the Playwright/CDP path received `auth_failure` even with valid credentials
(see §9 live status: use `--native --submit` for real sign-in).

### 9e. Identify-grid (“Identify everything … in the example image”) 🟡

**Prompt.** “Identify everything that you can see in the example image”
(close variants mention “reference image”).  Layout is the same 9-tile DOM
grid (`.task`) plus one header reference image as `size_grid`; `classify_board`
checks this prompt when the reference + 9 tiles are complete and
`size_grid.parse_size_prompt` did not match, returning
`family="identify_grid"` with `supported=true`.

**Solver.** `steamgen.solvers.identify_grid.analyze_identify_grid(reference,
tiles)`:

1. Build denoised variants of each image: raw plus Gaussian (kernels
   5/9/15/21/25) and median (5/11/15) blurs.  This removes the high-frequency
   concentric ring/swirl overlays hCaptcha draws on live tiles, which otherwise
   make birds misclassify as vases/cats/dogs.
2. Run COCO object detection (YOLO11x, default weights
   `artifacts/models/yolo11x.pt` — git-ignored, 224 px inference, conf 0.05)
   on every variant and keep the max confidence per class per image.
3. Classes in the example image with confidence ≥ `REF_THRESHOLD` (0.45) form
   the reference class set.  A tile is selected when any reference class
   reaches `TILE_THRESHOLD` (0.45) in that tile.
4. Result contains 0-based tile indices in ascending order plus
   `reference_classes`, per-tile evidence and thresholds.  No match returns an
   empty selection (runner fails closed).

**Bridge / plan.** `steamgen.riot.solvers.analyze_identify_board` downloads the
reference and 9 tile images, calls the solver and normalises `selected`;
registered in `DEFAULT_ANALYZERS[FAMILY_IDENTIFY_GRID]`.  `build_plan` emits
`solver="identify_grid"`, one `click` action per selected tile index (clicks
the same `.task` tiles as `size_grid`), then a single Verify/Next/Submit click
(never Skip).  Runner `--submit` routes `identify_grid` through
`click_grid_tiles` and the grid primary-button wait.

**Validation.** Offline replay of live capture
`artifacts/runs/riot_solve/live_web_sso` selects tiles `[1, 6, 8]` (the three
birds; reference car/cat/bird evidence `0.905/0.839/0.687`; selected tiles
bird `0.917/0.923/0.819`).  Unit/bridge tests in `tests/test_identify_grid.py`
with an injected fake detector; no live submission observed yet.

### 9f. Tower-height canvas (“Click on the TWO shortest towers”) 🟡

**Prompt.** e.g. “Click on the TWO shortest towers” (variant counts/words and
“tallest” supported by `parse_tower_prompt`); one 500×470 CSS (1000×940
backing) canvas, often 2 pages, same patterned background and ROI
`canvas[270:910, 20:980]` as the other canvas families.

**Solver.** `steamgen.solvers.towers`:

1. SAM automatic masks (`lines._sam_masks`, injectable `masks_provider`) on
   the ROI; keep tower-stack masks with width 75–175, height 45–330, area
   2500–45000, fill ≥ 0.70, not touching the ROI border (10 px), and mean
   Sobel gradient ≥ 45.0.  The edge threshold rejects patterned-background
   SAM patches (mean gradient ~16–24) that mimic tower bounding boxes; real
   stacks score ~70–100.  Single-block towers are ~78 px tall with ~0.75
   fill, so the lower bounds must stay low.
2. Collapse overlapping/contained masks (overlap ≥ 0.70, largest first).
3. Rank stacks by bounding-box pixel height ascending/descending according to
   the prompt direction and choose the requested count.  Click point is the
   largest inscribed circle centre in each chosen mask (`distanceTransform`),
   converted back to 1000×940 canvas coordinates by adding the ROI offset.

**Bridge / plan.** `steamgen.riot.solvers.analyze_towers_board` decodes the
canvas data URI, calls `analyze_towers` lazily (optional `towers_debug.png`),
normalises `points` and is registered in `DEFAULT_ANALYZERS[FAMILY_TOWERS]`.
`classify_board` returns `family="towers"` for large canvases whose prompt
mentions towers plus a shortest/tallest-style word.  `build_plan` emits
`solver="towers"`, canvas click points mapped to page space and the same
multi-page `Next`/`Verify` flow as `animal_scene`/`electricity`.

**Validation.** On the page-2 capture from `live_towers` the solver selects
height 78 (`bbox [232, 350, 102, 78]`, click `[304, 659]`) and height 115
(`bbox [487, 314, 105, 115]`, click `[560, 641]`), rejecting 178/180-px
stacks and background patches; page 1's two 112-px shortest stacks were
already selected.  A live two-page attempt before the edge/threshold fix was
rejected (`passed=false`), then another live run drew a different family
(`animal_scene`) before the household fix.  Offline/bridge tests in
`tests/test_towers.py`; a full live-passed towers submission is still pending.
