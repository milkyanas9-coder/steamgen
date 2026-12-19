# Architecture

This document explains how the pieces fit together, the coordinate systems
used by every solver, and the invariants the live flow relies on.

---

## 1. Module map

```
src/steamgen/
├─ paths.py          Filesystem anchors and `weight_path()` resolver.
├─ cdp.py            Synchronous CDP client for Steam's out-of-process iframes.
│                    Includes the trusted `drag()` pointer primitive.
├─ cli.py            `python -m steamgen` command dispatch.
├─ prompts.py        Prompt canonicalization and hCaptcha question parsing.
│
├─ agent/            Browser-side automation (Playwright demo path)
│  ├─ hcaptcha.py    Session bootstrap, challenge payload, pass detection.
│  ├─ hooks.py       Init-script telemetry hooks + canvas PNG/box/dump JS.
│  ├─ humanize.py    Curved pointer paths, hover-before-click, typing cadence.
│  └─ dispatch.py    Prompt -> family classifier and page flow driver.
│
├─ data/
│  └─ manifest.py    Raw dataset scan, dedup, class balance, parquet manifest.
│
├─ models/
│  ├─ clip_backbone.py  Frozen OpenCLIP ViT-B/32 + embedding cache.
│  ├─ detector.py       YOLO-World zero-shot detector fallback.
│  ├─ scorer.py         Load probe + score tiles for a prompt.
│  └─ train_probe.py    Multi-class probe and prompt-conditioned pair probe.
│
├─ solvers/
│  ├─ icons.py       Kawaii sticker area-select (prototypes + CLIP + SAM).
│  ├─ point.py       Electricity point-board adapter (frame <-> canvas).
│  ├─ strings.py     Instrument-grid CLIP string-instrument scorer.
│  ├─ countgrid.py   Legend + photo grid count challenges.
│  ├─ lines.py       "Click the two shorter lines" (SAM + skeleton).
│  ├─ overlap_grid.py "Cells where two lines overlap" (8x8 lattice).
│  ├─ drag.py        "Drag the tile to line up three matching shapes".
│  └─ picture_drag.py Picture-piece `image_drag_drop`: find the hole, then drag.
│
└─ steam/
   └─ join_flow.py   Live Steam-client flow: challenge -> token -> account.
```

### Legacy run folder

`artifacts/runs/steam_client_probe/` contains the exact scripts used during the
2026-12-11 live run. To avoid breaking those historical entry points:

- `cdp.py` → shim for `steamgen.cdp`
- `point_solver.py` → shim for `steamgen.solvers.point`
- `auto_solver.py` → shim for `steamgen.steam.join_flow`

The other probe scripts remain as runnable evidence.

---

## 2. Coordinate systems

There are three coordinate spaces. Mixing them is the most common source of
off-by-N click bugs.

### Canvas space (solvers)

- A challenge canvas is **1000×940 BGR**.
- The task image ROI is `canvas[270:910, 20:980]` → 960×640
  (`ROI_LEFT=20, ROI_TOP=270, ROI_RIGHT=980, ROI_BOTTOM=910`).
- `icons.analyze_icons()` and friends return boxes/points in this canvas space.

### Frame space (point widget)

- Steam's point widget is **520×570**; the photo strip is `(20,145,480,320)`.
- `point.fit_image()` letterboxes that strip into the 960×640 ROI at scale 2×
  (`scale=2.0, ox=20, oy=270` for a 480×320 strip).
- `point.analyze_point_board()` returns `frame_point`:
  `frame_x = rect_x + (canvas_x - ox) / scale`.
- Click through CDP at `box.x + frame_x, box.y + frame_y` where `box` is the
  challenge iframe's page-space rect.

### Page space (clicks)

- Playwright clicks add the challenge iframe offset (a real bug found during
  development: clicks landed ~89 px left without it).
- CDP clicks are relative to the top-level page; always add the iframe box.
- The Steam client window may be backgrounded; CDP input does not require
  focus and must never activate the window.
- `CDP.drag(start, end)` adds the same offset itself: it presses at `start`,
  glides with `buttons=1`, releases at `end`. See
  [NOPECHA_DRAG_RE](NOPECHA_DRAG_RE.md) for the hCaptcha drag mapping.

---

## 3. Offline solve pipeline

```
image (BGR)
  │
  ├─ SAM automatic masks ──► proposals (bbox, mask, area, sharpness)
  │
  ├─ CLIP image embeddings ─┐
  ├─ CLIP text ensembles ───┼─► score per proposal
  ├─ prototype cosine ──────┤
  └─ trained probe (opt.) ──┘
  │
  ├─ family selection rules (dedupe, decoy veto, count)
  │
  └─ absolute canvas points + debug overlay
```

`analyze_icons()` is the shared engine; `point.py`, `countgrid.py` reuse its
embedding helpers. Family selection is split out so tests can exercise it
without loading SAM/CLIP.

---

## 4. Live Steam client flow

```
ensure_window_visible()          # ShowWindow(SW_SHOWNOACTIVATE) + no-activate move
CDP(version.webSocketDebuggerUrl)
  └─ attach_join()               # top-level store.steampowered.com/join target
      ├─ reload_and_fill()       # email, reenter, age checkbox, country MA
      ├─ find checkbox iframe    # 280..330 w, 60..95 h
      ├─ click checkbox
      ├─ wait for challenge box  # w,h >= 300
      ├─ if box.w >= 470:        # point board (electricity)
      │    analyze_point_board()
      │    click picks -> Next/Verify -> poll token
      └─ else:                   # 3x3 instrument grid
           capture tiles -> ClipStrings -> click -> Verify -> poll token
      └─ refresh token/gid       # token is single-use, must be fresh
      └─ submit_join()           # clicks #createAccountButton, captures
                                 # /join/ajaxverifyemail response body
```

After `{"success":1}`:

1. Gmail verification email (subject “New Steam Account Email Verification”).
   When the signup used a DuckDuckGo alias, search `to:<alias>`; it still
   arrives in the same inbox.
2. Open the link (Brave CDP, port 9223 when using Gmail).
3. `join/completesignup?creationid=<sessionid>` (do not rely on the lost
   "previous window" poller).
4. Fill account name/password and POST the form.
5. Expect `{"bSuccess":true,"bInSteamClient":true,"eresult":1}`.
6. Decode SteamID64 from the refresh token; save credentials/result/proof.

### Invariants

- One submission per solve; no fixed cooldown (operator approval gates re-runs).
- Never run `CHALLENGE_HOOK_JS`, `DRAG_HOOK_JS`, or canvas patches on Steam.
- Never activate/focus the Steam window; CDP only.
- On captcha refresh, reload the page instead of `RefreshCaptcha()`.
- Treat hCaptcha's “Please try again” text as intermediate, not failure.
- Success is a token, not a screenshot.

---

## 5. Failure handling

| Failure | Meaning | Handling |
|---|---|---|
| `success:101` | Steam rejected the token | Stop; ask before alias/network changes |
| Short token (~15 chars) | Rate-limit/error token | Reject; wait and retry |
| No token after Verify | Wrong picks or unsupported task | Reload a fresh challenge |
| Drag task served | Canvas match-3 has a solver but no live input; the picture-piece family has no solver | Reload; expect a supported board |
| “Please try again” | hCaptcha intermediate state | Wait/reload; do not treat as fatal |

The live flow writes `auto_status.json`, `auto_solver.log`, and
`last_token.json` under `artifacts/runs/steam_client_probe/` so an interrupted
run is diagnosable.
