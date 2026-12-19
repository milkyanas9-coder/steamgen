# NopeCHA drag solver — reverse-engineering notes

Notes from reading NopeCHA `0.6.2-rc.2` (the standalone Chromium build), focused
only on the hCaptcha `image_drag_drop` family. The goal was not to reuse their
answer service, but to learn **how a working solver maps the server's
percentages onto a real drag gesture** and whether the gesture needs trusted
input.

Artifacts referenced below live outside the repo (temporary RE workspace); the
extension source itself is not vendored here.

---

## 0. TL;DR

- NopeCHA is a **thin client**. The hCaptcha content script grabs the challenge
  JSON (`request_type`, `requester_question`, `tasklist`, entities), posts it to
  `https://api.nopecha.com/v1/recognition/hcaptcha`, and applies the returned
  placements locally. There is no local drag vision.
- The response for drag is a per-task list of
  `{entity_id, x, y, w, h}` where `x/y` are **percentages of the board image**
  and NopeCHA treats `x, y` as the **drop point** (it never uses `w/h`).
- The drag **start** comes from the challenge's own entity data:
  `entity.coords` are pixels in a **480×330** board space and are scaled by the
  displayed image size, then offset by the image's padding/position.
- Input is sent through one of two backends, chosen at runtime:
  - `cdp` — `chrome.debugger` → `Input.dispatchMouseEvent` (trusted input);
  - `javascript` — synthetic `PointerEvent` + `MouseEvent` via
    `dispatchEvent` on `document.elementFromPoint(...)` (untrusted).
  The extension prefers `cdp` and falls back to `javascript`.
- For **steamgen** the useful result is negative and simple: we do not need
  their API or their mapping. Our solver computes pixels directly, and our CDP
  client can emit the same (better) trusted gesture:
  `mousePressed` → `mouseMoved` (buttons=1) → `mouseReleased`.
  The only open piece is the picture-piece **solver**, not the input plumbing.

---

## 1. Where the code lives

`chromium/manifest.json` (MV3):

| Asset | Role |
|---|---|
| `assets/hk4f9r.js` | content script on `*://*.hcaptcha.com/captcha/*`; contains the drag engine |
| `assets/kzxqfu.js` | same frames, `world: "MAIN"`; page-context helper |
| `assets/tfls1m.js` | background service worker; owns `chrome.debugger` sessions and the API calls |
| `assets/7dxf0f.js`, `64286h.js`, `38xsoc.js` | reCAPTCHA / Turnstile / Arkose |
| `assets/yzu7pu.js`, `srd4om.js` | generic page hooks |

Permissions: `storage`, `scripting`, `debugger`, `declarativeNetRequest`. The
`debugger` permission is what makes the trusted `cdp` backend possible.

`hk4f9r.js` is obfuscated with a rotated numeric table and a custom base91
string table. Two decoders are enough to read it:

- `L1(<table>, <index>)` with alphabet
  `w/[+<#0,ELur|aOGvD8inC1?gM]RpSIB6f$(2&y7ZJ~Azts@HQP5F`U_!l4m=kcYh"3TN9q>bo:WKeV}{)dXjx%^*;.`
- table rotation 8 for the string array `z`, 10 for the constant array `t`.

Deobfuscated anchors used below are named by their enclosing function
(`T1`, `_t`, `Z0`, `m2`, `R0`, `Z2`, `E3`), because line numbers only exist in
the temporary workspace copy.

---

## 2. API contract

### Request

The challenge object is forwarded essentially verbatim. NopeCHA's public docs
give this shape (abridged):

```json
{
  "data": {
    "request_type": "image_drag_drop",
    "requester_question": { "en": "Drag the object on the right to the pattern that matches it" },
    "tasklist": [
      {
        "datapoint_uri": "<board image>",
        "task_key": "<uuid>",
        "entities": [
          {
            "entity_id": "<uuid>",
            "entity_uri": "<piece image>",
            "coords": [412, 82],
            "size": [85, 85]
          }
        ]
      }
    ]
  }
}
```

Field meanings, confirmed against the extension and third-party schemas:

- `coords` — **centre of the piece**, in board pixels. Not a top-left corner
  and not a percentage. Third-party docs say so explicitly (“the centre of the
  piece, unchanged”), and NopeCHA uses `coords` as the pointer-down point.
- `size` — piece size in the same board pixel space.
- The board space observed in every example is **480×330**; NopeCHA hardcodes
  exactly those divisors (see §4), so this is a stable invariant of the current
  hCaptcha renderer, not a heuristic.

### Response

```json
{
  "data": [
    [
      { "entity_id": "<uuid>", "x": 45, "y": 27.89, "w": 17.71, "h": 26.56 }
    ]
  ]
}
```

- Outer array = tasklist order, inner array = placements for that board.
- `x`, `y`, `w`, `h` are percentages of the board image.
- **Discrepancy worth knowing:** NopeCHA's client uses `x, y` directly as the
  drop point, so in *their* response `x, y` is the centre of the target box.
  Other vendors document `x, y` as the **top-left** and tell integrators to drop
  at `x + w/2, y + h/2`. The two conventions cannot both be right; NopeCHA's
  extension demonstrably assumes the centre convention. If we ever consume a
  third-party drag response, apply the vendor's stated convention rather than
  copying NopeCHA's.

---

## 3. Code path

`hk4f9r.js` dispatches on `request_type`. The `image_drag_drop` branch does,
per task:

```text
for (taskIndex, resultSet) in serverResults:
    task = challenge.tasklist[taskIndex]
    image = locateBoardImage(frame)            # g0
    if not image: fail

    aspect = loadImageAspect(task.datapoint_uri)          # K0: w/h ratio
    box    = imageLayout(image, aspect)                   # R0: letterbox math
    ensureStartPoint(image)                               # wt -> sets S1

    items = []
    for entity in resultSet:                              # one per server placement
        source = task.entities.find(e => e.entity_id == entity.entity_id)
        if not source: continue
        yBias = isMobile ? -7 : -14
        if cdpMode: yBias = 0
        x = source.coords[0] / 480 * box.w
        y = source.coords[1] / 330 * box.h
        items.push({
            selection: entity,                            # holds x,y % (drop point)
            startX: x + box.pl,
            startY: y + box.pt + box.mt + yBias,
            startPoint: { ... },
        })

    planned = m2(items, startPoint = cursor)               # order the drags
    for item in planned:
        _t(frame, image, item.startX, item.startY,
           item.selection.x, item.selection.y, aspect, item.isLock)
        sleep(interPageDelay(...))
```

Key helpers:

- `R0` / `Z2` — letterbox and percentage→pixel mapping.
- `m2` — orders multiple pieces by a greedy nearest-neighbour + cost pass. It
  returns the same item objects, reordered; it does **not** rewrite the
  coordinates.
- `_t` — one drag: path generation, hover, press, move, drop, post-drop drift.
- `Z0` — dispatches one waypoint (`mousemove`, optionally with `buttons=1`)
  and enforces the per-point delay budget.
- `T1` — the only function that talks to either input backend.

---

## 4. Coordinate math

`R0(imageElement, aspect)` returns the displayed board rectangle inside the
element, accounting for `object-fit: contain` and any letterboxing:

```text
scale   = element.clientWidth / image.naturalWidth
inline  = element.clientHeight < element.clientWidth   # orientation hint

# when the container is taller than the image ratio, shrink horizontally;
# otherwise shrink vertically. result:
box = { w, h,            # displayed image size
        pl, pr,          # horizontal padding left/right
        pt, pb,          # vertical padding top/bottom
        mt,              # offset from the element top (scroll/overlay)
        isMobile }
```

`Z2(element, xPct, yPct)` then clamps the percentages to `[5, 95]` and maps
them:

```text
px = box.pl + clamp(xPct, 5, 95) / 100 * box.w
py = box.mt + box.pt + clamp(yPct, 5, 95) / 100 * box.h
```

Entity start:

```text
sx = box.pl + entity.coords[0] / 480 * box.w
sy = box.mt + box.pt + entity.coords[1] / 330 * box.h + yBias
```

Notes:

- The `/480` and `/330` are literal constants in the bundle (not `100`), which
  is what identifies the board space as 480×330 rather than 0–100 percent.
- `yBias` is `-14` on desktop and `-7` on mobile, and **zero in CDP mode**. It
  compensates for how the piece sprite is drawn in the tray relative to the
  logical `coords`; trusted input can click the real sprite, so no bias is
  needed. This is a small but useful hint: with CDP, trust the hit-test rather
  than replicating sprite offsets.
- Every point is converted to page coordinates by adding the image element's
  position, so the values passed to input are viewport CSS pixels — the same
  convention as our `join_flow.click()`.

---

## 5. Input synthesis

### 5.1 Backend selection

`E3()` resolves the configured strategy:

| Value | Meaning |
|---|---|
| `auto` | try `cdp`, else `javascript` |
| `cdp` | use `chrome.debugger` + `Input.dispatchMouseEvent` |
| `javascript` | synthetic events only |
| `javascript_unsafe` | synthetic events, bypassing a trust pre-check |

`T3()` is the “are we on CDP?” predicate used throughout. The CDP probe is a
`chrome.debugger` attach; if it fails, `E3()` returns `javascript`.

`T1(frame, eventName, x, y, buttons, target)` translates the internal event
names to CDP types when on `cdp`:

| internal | CDP `Input.dispatchMouseEvent` |
|---|---|
| `mousedown` | `mousePressed`, `buttons: 1` |
| `mousemove` | `mouseMoved`, `buttons: 0 or 1` |
| `mouseup` | `mouseReleased`, `buttons: 0` |
| `pointerrawupdate` | not dispatched on CDP |

`focus`, `blur`, `click`, and all `pointer*`/`mouseover`/`mouseout` names are
**early-returned without dispatch**. They exist in the call sites because the
same animation code also serves the click/select families, but on the drag
path they are no-ops. Do not copy the “then click” line from older notes: no
`click` event is emitted.

On `javascript`, `T1` expands each mouse event into a pair and dispatches to the
topmost element:

```text
mousedown  -> PointerEvent("pointerdown") + MouseEvent("mousedown")
mousemove  -> PointerEvent("pointermove") + MouseEvent("mousemove")
mouseup    -> PointerEvent("pointerup")   + MouseEvent("mouseup")
```

Event options (observed):

```js
new PointerEvent(type, {
  bubbles: true, cancelable: true, view: window,
  clientX, clientY,
  buttons,              // 1 while "held", 0 for press/release
  pointerId: 1,
  pointerType: "mouse",
});
new MouseEvent(type, {
  bubbles: true, cancelable: true, view: window,
  clientX, clientY,
  buttons,
});
```

Target: `document.elementFromPoint(x, y) ?? document.body` (or the supplied
frame element). Events are collected and dispatched in a `queueMicrotask`, and
a cosmetic overlay cursor (`__nopecha_js_mouse*`) is drawn on the next frame.

Because the extension ships and uses this fallback, most hCaptcha challenge DOM
handlers in this family do not reject `event.isTrusted === false`. That said,
hCaptcha still scores behaviour server-side, and untrusted input is easier to
flag; trusted CDP input remains the better choice.

### 5.2 Observed drag sequence

Reproduced from `_t` (CDP mode). The important part is the *shape*, not the
exact delays:

```text
# 0. travel to the piece
mouseMoved(...) x N                     # smooth path to the piece, buttons=0

# 1. press / settle
mousePressed(piece,  buttons=1)
mouseMoved(piece +/- jitter) x K        # buttons=1
mouseReleased(piece, buttons=0)

# 2. glide to the target
mouseMoved(...) x N                     # buttons=1, curved path piece -> target
mouseReleased(target, buttons=0)

# 3. post-drop drift
mouseMoved(target + small offset) x M   # buttons=0
```

Two surprises, both real:

1. NopeCHA releases at the **start** point before gliding to the target. This
   matches hCaptcha's click-to-pick mode: a click selects the piece, the ghost
   follows the pointer, and the next release drops it. It is not a normal
   press-and-hold gesture.
2. There is no `mousedown` before phase 2. The intermediate moves carry
   `buttons: 1`, which is enough for the handler once the piece is selected.

Timing is drawn from a per-profile distribution with named parameters, including
`beforePointerDelayMs`, `pointerToMouseDelayMs`, `afterMouseDownDelayMs`,
`beforePointerUpDelayMs`, `postActionDelayMs`, `clickHoldDelayMs`, and
`durationMs`. `U2`/`$1` hash the profile, entity id and step index into a
deterministic jitter, so repeated runs are reproducible.

---

## 6. Implications for steamgen

### What we should copy

- Trusted input through our existing CDP session, at page-space coordinates
  (`iframe box + element rect`). We already do this for clicks.
- A curved, lightly jittered path with a short press hold and per-step delays.
- Press on the piece, glide with `buttons: 1`, release on the target. This is
  the canonical gesture and should be tried first; the pick-click variant is a
  fallback if hCaptcha ever switches the drag UI to click-to-select.

### What we should not copy

- The API call, the 480×330 assumption for our own geometry, and the
  `coords`-derived start. We read the live DOM: the board element, the piece
  sprites and the target slots are all available, so we can compute exact
  pixels instead of reconstructing the renderer.
- The double press/release sequence, unless testing proves it necessary. It is
  an artefact of supporting two drag UIs at once.
- Synthetic DOM events as the primary backend. They are a useful offline
  debugging aid, but not our production path.

### Concrete next steps

1. Capture one `image_drag_drop` challenge payload from Steam (the
   `"Complete the picture by dragging the correct piece into place"` board) and
   save the board + entity images. Do **not** attach hooks or patches to Steam;
   read the challenge through the existing CDP target and its network responses.
2. Add a picture-piece solver: locate the empty slot and match each
   `entity_uri` crop to it (template/edge/CLIP), returning `(from, to)` in board
   pixels.
3. Wire `CDP.drag()` between `box`-relative points, behind
   `--allow-drag` (default off).
4. Validate with one operator-approved submission; record the event
   log and the before/after board screenshots.

---

## 7. Open questions

- Why `w/h` are ignored. If a future hCaptcha build changes the drop anchor to
  top-left, NopeCHA's client would need `x + w/2`; the fact that it does not
  suggests the backend normalises to a centre.
- Whether the 480×330 board space is guaranteed. It is hardcoded in the
  extension, so it is effectively an assumption. Our solver should derive the
  mapping from the live element and the board image's natural size.
- The exact cost weights in `m2` (distance, direction change, delay). Only the
  ordering matters for correctness; it is irrelevant for a one-piece board.
- Whether `chrome.debugger` attach itself is detectable here. It leaves a
  visible “being debugged” banner in some Chrome builds and can perturb timing;
  our CDP endpoint is the app's own, so we do not need to attach a second
  debugger.

---

## Appendix — reproduction

The temporary workspace contained:

| Path | Purpose |
|---|---|
| `nopecha/chromium/` | extracted `0.6.2-rc.2` `chromium.zip` |
| `nopecha/strings_hk4f9r.tsv` | decoded 3,285-entry string table |
| `nopecha/deobf_hk4f9r/deobfuscated.js` | webcrack/deobfuscator output (`--ignore-scripts`) |
| `nopecha/decode_t.js` | resolves `t[i]` / `r(t[i])` to values or strings |
| `nopecha/find_t.js` | maps constant indices to decoded strings |

Useful string indices in `t` (deobfuscated copy):

```text
images/drag types : 1141 "image_", 1495 "drag_d", 1496 "rop"
API fields        : 1143 "taskli"+"st", 1160 "entity"+"_id", 1162 "coords"
response fields   : 86 "x", 79 "y", 1164 "startX", 1165 "startY",
                    1166 "isLock", 1147 "startP"+"oint"
input names       : 440 "auto", 441 "cdp", 445/446 "javasc"+"ript",
                    449/450 "mouseP"+"ressed", 451/452 "mouseR"+"elease",
                    400/401 "mousem"+"ove", 464 "focus", 469 "click"
```
