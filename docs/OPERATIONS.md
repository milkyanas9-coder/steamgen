# Operations: live Steam runbook

This is the operator guide for the live Steam client path. It assumes the
Steam client exposes CDP at `http://127.0.0.1:8080`.

## Safety rules (non-negotiable)

1. **Never activate or focus the Steam window.** The flow uses CDP only and
   an SW_SHOWNOACTIVATE window move. No OS-level mouse/keyboard input.
2. **Do not run `CHALLENGE_HOOK_JS`, `DRAG_HOOK_JS`, or canvas patches on
   Steam.** They are for the public demo only.
3. **One submission per solved token.** Re-runs need operator approval; if
   Steam starts throttling or returns an error, back off instead of retrying.
4. **Never submit while the operator is in a game/match.** No exceptions.
5. **Refresh the token/gid immediately before submitting.** Tokens are
   single-use and short-lived.
6. **Stop on `success:101`.** Ask before trying a plus-alias or a different
   network.
7. **On captcha refresh, reload the page** instead of `RefreshCaptcha()`.
8. Treat hCaptcha's **“Please try again”** as an intermediate state, not a
   failure. Success is a token.

---

## Prerequisites

- Steam client running with the signup window open at
  `https://store.steampowered.com/join/`.
- Remote debugging reachable:
  `Invoke-RestMethod http://127.0.0.1:8080/json/version`.
- GPU for SAM/CLIP; the point solver warms CLIP once per process.
- `.venv` installed (`uv pip install -e .`).
- For email verification: Brave with CDP on `127.0.0.1:9223`, logged into
  the Gmail account. The in-app browser is rejected by Google.

---

## Signup email (DuckDuckGo aliases)

Set a DuckDuckGo Email Protection bearer token and every run uses a fresh
`@duck.com` address:

```powershell
$env:DDG_EMAIL_TOKEN = "..."   # Email Protection -> Autofill -> Network -> addresses
.venv\Scripts\python.exe scripts\live\steam_join.py --allow-drag
```

- `--email someone@example.com` pins an address; `--no-duck` falls back to
  the built-in `EMAIL` even when the token is set; `--duck` forces an alias.
- `python scripts/live/new_duck_alias.py --count 3 --note "steam"` creates
  aliases without starting a signup.
- Every alias is recorded in `artifacts/emails/duck_aliases.json` and updated
  with the submission `sessionid`, so the verification mail can be matched.
- Aliases forward to the DuckDuckGo account's inbox (the Gmail account used
  for verification), so the rest of the flow is unchanged.
- An overused bearer token can make DuckDuckGo serve the same address for a
  while; the client retries a few times and the ledger shows duplicates.
- Set `DDG_EMAIL_TOKEN_FILE` to a file path instead of the variable if you
  prefer (keeps the token out of shell history); `DDG_EMAIL_TOKEN` wins
  when both are present.
- The token is never logged or written to the repository.

## Dry run: solve without submitting

```powershell
.venv\Scripts\python.exe scripts\live\steam_join.py
```

What it does:

1. Re-uploads/reloads the join page and fills email, re-enter email, age
   checkbox, country (`MA`).
2. Clicks the hCaptcha checkbox.
3. If no challenge appears but a token does, saves it (passive pass).
4. Point board (`box.w >= 470`): captures the strip, solves with
   `analyze_point_board`, clicks picks, presses Next/Verify, polls.
5. Writes a fresh token to
   `artifacts/runs/steam_client_probe/last_token.json`.
6. **Does not submit** unless `--submit` is passed.

Instrument-grid branch: if the prompt is “instruments that have strings”, it
captures the 9 tiles, scores them with `ClipStrings`, clicks the selection and
presses Verify.

If the served task is unsupported (e.g. drag), the run exits without
submitting; reload for a fresh challenge.

---

## Submission

```powershell
.venv\Scripts\python.exe scripts\live\steam_join.py --submit
```

Before the POST, the flow re-reads the token and gid from the page and refuses
if the token is stale (>90 s) or does not match the saved one. It then clicks
`#createAccountButton` once and captures the `/join/ajaxverifyemail` response.

Expected success:

```json
{"success": 1, "sessionid": "2629903183197293976"}
```

The `sessionid` is the `creationid` used in the verification link.

Observed on 2026-12-12 03:06 (electricity board, foreground untouched):

```json
{"status": 200, "body": "{\"success\":1,\"sessionid\":\"5174049742754460826\",\"details\":\"\"}"}
```

The page then shows **"Verify Your Email" / "Waiting for you to verify..."**; it does
not poll itself forward, so the emailed link is still required. No fixed cooldown is enforced; back off if Steam starts throttling.

### Reading the result code

`submit_or_save` writes `artifacts/runs/steam_client_probe/submit_verdict.json`
with a human-readable `hint` and exits **10** when the POST is not accepted
(exit 0 only for `success:1`, exit 8 for a stale token). Steam's own codes:

| `success` | Meaning | What to do |
| --- | --- | --- |
| `1` | accepted, `sessionid` issued | verify the email |
| `13` | invalid email address | fix the address |
| `17` | disposable email / provider not allowed | change the mail host |
| `84` | rate limited (`k_EResultRateLimitExceeded`) | wait, then retry |

`13`/`17` come from the server's address check; `84` is a throttle and says
nothing about the domain. `joinsteam.js` maps `17` to the visible
"disposable email" error, so a throttled run only ever shows the generic
"There was a problem creating your Steam account, please try again later."

### mail.tm feasibility test (2026-12-12, inconclusive)

`userf3bf5f97@euploading.com` was generated and filled, the jigsaw solved, and
the form submitted once: result was `success:84` (rate limit), no mail arrived,
and no account was created. This does **not** prove or disprove mail.tm: Steam
throttled the request before judging the domain. Retry later for a `13`/`17`
or a real `1`; mail.tm stays a feasibility test only (ephemeral inboxes are
unsuitable for long-term Steam Guard).

## Email verification

1. Open Gmail over Brave CDP (port 9223).
2. Search for the Steam verification email (6:36 PM in the recorded run).
3. Open the link; it contains `creationid=<sessionid>`.
4. Do **not** rely on the lost “previous window” poller. Go directly to:

```
https://store.steampowered.com/join/completesignup?creationid=<sessionid>
```

5. Fill the account name/password and submit.

Expected: `{"bSuccess":true,"bInSteamClient":true,"eresult":1}` and the
“New Account Created Successfully” dialog.

## Finalize / record

The flow saves:

| file | contents |
|---|---|
| `last_token.json` | token, gid, prompt, pages, age |
| `submit_result.json` | click rect, HTTP status, ajaxverifyemail body |
| `auto_status.json` | last phase/status |
| `auto_solver.log` | timestamped run history |
| `account_credentials.json` | account name, password, email, SteamID64 |
| `account_result.json` | sanitized success/eresult/page state/SteamID |
| `account_created.png` | “New Account Created Successfully” proof |

---

## Recorded account (2026-12-11)

| field | value |
|---|---|
| account name | `samanzasamanzo` |
| email | `samanzasamanzo@gmail.com` |
| SteamID64 | `76561198591119220` |
| created | 2026-12-11 19:46:53 |
| password | in `artifacts/runs/steam_client_probe/account_credentials.json` |

Change the password on first interactive login.

---

## Troubleshooting

| Symptom | Check |
|---|---|
| `CDP endpoint unavailable` | Steam launched without `--remote-debugging-port=8080` |
| `join target missing` | signup page not open, or already on completesignup |
| `checkbox iframe missing` | page not fully loaded; reload |
| `no_prompt` / `point_unsupported` | challenge is a new/unsupported family |
| `no_token` after Verify | wrong picks or expired board; reload |
| `101` from Steam | stop; ask before alias/network changes |
| Gmail link opens wrong tab | open `completesignup?creationid=...` directly |

Useful probes (read-only):

```powershell
.venv\Scripts\python.exe -m steamgen targets
.venv\Scripts\python.exe -m steamgen point --board <png> --prompt "<prompt>"
```

---

## Riot sign-in (hCaptcha)

Riot's sign-in page (`authenticate.riotgames.com`) uses an invisible hCaptcha
from sitekey `019f1553-3845-481c-a6f5-5a60ccf6d830`.  **Login only — never
create Riot accounts.**  Credentials are read from the environment and are
never written to artifacts or logs:

```powershell
$env:RIOT_USER = "..."; $env:RIOT_PASS = "..."
# Real sign-in on Windows: plain Chrome via riotgames.com/en Sign In
# (main-site flow normally logs in without OTP; stops at email gate if asked)
# Background (recommended): hidden isolated desktop, no focus/cursor change
.venv\Scripts\python.exe scripts\live\riot_solve.py --native --background --submit
# Foreground fallback: same flow, visible maximized Chrome window
.venv\Scripts\python.exe scripts\live\riot_solve.py --native --submit
# Playwright engine (default): hCaptcha board capture/planning only
.venv\Scripts\python.exe scripts\live\riot_solve.py            # capture-only plan (default)
.venv\Scripts\python.exe scripts\live\riot_solve.py --submit   # ONLY with operator approval

# Convenience CLI launcher: opens Explorer's file picker for a credentials .txt
release\RiotLogin.cmd
release\RiotLogin.cmd C:\path\to\credentials.txt
```

`release\RiotLogin.cmd` is the double-clickable console launcher for the
background flow.  Run with no arguments, it opens the Windows file picker and
asks the user to choose a credentials `.txt` file with one `user:password`
account per line (blank lines and `#` comments ignored; the line splits on the
first colon so passwords may contain colons).  Every account is then processed
sequentially through `--native --background --submit`, one submission per
account; a failed or verification-gated account does not stop the remaining
accounts, and the launcher prints live counters after every account
(`Stats: Working:n  2FA:n  Bad credentials:n  Other:n`) plus a per-account
summary (exit 0 only if all succeeded).  The chosen values are loaded into
memory only, placed in `RIOT_USER` / `RIOT_PASS` just for that account's run,
and scrubbed from displayed output; the file is never modified, logged or
copied.  Each account uses its own dedicated persistent profile under
`%LOCALAPPDATA%\steamgen\riot-profiles-native\<profile-id>` so sessions do not
collide, with artifacts under `artifacts\runs\riot_gui\<timestamp>\account_NN`.
`release\README.txt` and `release\credentials.example.txt` document the format
for the operator.  Chrome is launched with a lean flag set (extensions, sync,
translate, component updates, crash reporting and background services
disabled) and disposable profile caches are pruned after each closed run;
Riot session cookies and local storage are preserved.  On first launch the
launcher installs a portable Chrome for Testing runtime under
`%LOCALAPPDATA%\steamgen\browser\chrome-win64` (later launches reuse it) and
seeds each dedicated account profile's `Preferences` / `Local State` with the
same lean settings (password manager, autofill, sync, sign-in, translate and
metrics disabled) while preserving existing cookies and local storage.  If the
portable download is unavailable it falls back to installed Google Chrome;
`STEAMGEN_BROWSER_DIR` and `STEAMGEN_CHROME_PATH` override the runtime folder
and executable.  The launcher caps the
post-submit wait at 10 seconds and stops as soon as the Riot session cookie is
present instead of always sleeping a fixed interval.  Wrong credentials are
detected as soon as Riot paints its inline error message: Chrome's visible page
text is read through Windows UI Automation (the accessibility tree used by
screen readers), so there is no CDP, proxy, or TLS interception and the network
fingerprint is unchanged.

Options: `--native` (plain-Chrome Windows login path), `--background`
(run `--native` Chrome on an isolated hidden desktop), `--headed`,
`--timeout <s>` (challenge/login wait, default 20), `--max-pages <n>` (canvas
pages when submitting, default 3), `--out <dir>`, `--profile-dir <dir>`
(default `%LOCALAPPDATA%\steamgen\riot-profile` for Playwright and
`%LOCALAPPDATA%\steamgen\riot-profile-native` for `--native`) and
`--fresh-profile` (ephemeral in-memory browser context; Playwright engine
only).  Both engines launch the installed system Chrome on a *dedicated
persistent profile* (never the user's Brave/Chrome profile) so Riot's
trusted-device cookies survive between runs; the native engine uses the
portable Chrome for Testing runtime with system Chrome as fallback, while the
Playwright engine uses installed system Chrome.  Treat those profiles like
credentials and never commit them.

**Why `auth_failure` happened.** The supplied credentials are valid: a manual
Brave login and a plain-Chrome login both reached Riot's emailed-code
“Verification Required” screen with the same values.  When Chrome is driven
through Playwright/CDP, hCaptcha presents a visible challenge and Riot's
`PUT /api/v1/login` answers HTTP 200 `{"type":"auth","error":"auth_failure"}`
even for correct credentials and a solved hCaptcha token.  Plain Chrome driven
with OS-level keyboard/mouse input passes the invisible hCaptcha without a
challenge.  Starting from the main Riot site (`https://www.riotgames.com/en`,
header **Sign In**) uses Riot's web SSO and returns to the site logged in
without an emailed-code prompt; the older `account.riotgames.com` entry point
reaches the email gate.  Use the Playwright engine for board capture/research;
use `--native --submit` for real sign-in.

- **`--native --submit` (real login, Windows):** launches plain system Chrome
  (no Playwright/CDP, no automation flags) at `https://www.riotgames.com/en`
  on the dedicated native profile, waits for the header **Sign In** button,
  clicks it, fills username/password in one atomic accessibility step (no
  per-character typing and no clipboard; fast keystroke fallback if
  accessibility is unavailable), ticks “Stay signed in”, clicks Sign In
  **exactly once** and waits for Riot's SSO flow to return to the homepage.  It
  watches the window title and, through Windows UI Automation, the visible page
  text; Riot's inline bad-credentials message exits `7` immediately instead of
  waiting for the full timeout.  Focus, click, poll and close delays are kept
  short.  It
  then closes Chrome and confirms the profile actually stored Riot's SSO
  session cookies (names/expiry only, never values) before reporting success
  with exit code `0`; credentials are never retried.  If the homepage returns
  without a stored session it exits `7` (login failed).  If Riot ever still
  shows the emailed-code `Verification Required` screen, the runner stops there
  with exit code `8`; foreground mode **leaves that Chrome window open** for the
  operator to enter the code, while `--background` closes it without typing a
  code; no MFA bypass, no automatic Send/Resend, no retry.  When the dedicated
  profile already holds an unexpired Riot session and the header no longer
  offers Sign In, the run reports success without typing credentials or
  submitting.  Any failure (form not loaded, focus lost, timeout) stops without
  re-clicking and closes the window.  `--native` without `--submit` only opens
  the homepage and saves a screenshot (no typing or clicks).  `--fresh-profile`
  is rejected on this path.
  - **`--background`:** Chrome is created on a unique private Windows desktop
    (`winsta0\steamgen-riot-*`), so no window appears on the user's screen, the
    foreground app is never activated and the cursor does not move.  The
    helper attaches a worker thread to that desktop to enumerate Chrome's
    window and render widget.  Clicks and Unicode character messages are posted
    directly to the render widget (Chromium exposes them as `isTrusted` page
    events), diagnostics use `PrintWindow` instead of screen capture, and the
    private desktop/Chrome process tree is torn down at the end of the run.
    Foreground mode keeps the original OS `SendInput` path with per-event focus
    checks.
- **Playwright engine (default):** starts at the real web SSO authorize URL
  (`auth.riotgames.com/authorize?...`) with a fresh PKCE
  `code_verifier`/S256 `code_challenge` and `state` per run (stored in memory
  only), lets Riot's server redirect to the correctly encoded
  `authenticate.riotgames.com/login?...` form, fills it, ticks “Stay signed
  in”, clicks `btn-signin-submit` once and waits for the `frame=challenge`
  iframe or for an invisible-pass login response.  Hand-building the
  `authenticate.riotgames.com` URL is avoided: extra `platform`/
  `security_profile` parameters made Riot answer with “Oops! Something went
  wrong” instead of the sign-in form, and the runner now refuses to type
  credentials into that page.

- **Capture-only (default, Playwright):** classifies the board (`size_grid`,
  `electricity`, `animal_scene`, `shape_drag` or `odd_row`), runs the
  matching solver and writes the plan.  It clicks no tiles, no canvas points
  and no Verify/Next/Skip.  An unsolved or unsupported board exits without
  touching the page, and an unsolved challenge does not reach
  `/api/v1/login`, so no login attempts are spent.
- **`--submit`:** allowed only after explicit approval and at most one
  challenge attempt per run.  Grid: clicks selected `.task` tiles, waits for
  Skip→Verify/Next, clicks the primary button once.  Animal / electricity:
  clicks mapped canvas points, clicks Next for each `page X of Y`, solves the
  fresh canvas, then Verify on the last page.  Never clicks Skip.  After
  Verify it polls for a real `h-captcha-response` token (length ≥ 100), then
  waits up to `max(20 s, --timeout)` for the actual login submission
  (`PUT`/`POST /api/v1/login`; a plain `GET /api/v1/login` is page traffic and
  is ignored, as is `/api/v1/login-token`).  If Riot passes hCaptcha
  invisibly (no visible challenge frame), the runner goes straight to waiting
  for that login response.  It reports only safe status/error metadata (no
  token/cookie/verifier values), detects the emailed-code “Verification
  Required” state, and resolves the display name only after a real login
  success (one-time `login_token` or PKCE callback code exchange to
  `/userinfo`).  `after_login.png`, `login_events.json` and
  `login_request.json` are saved for diagnosis.

Email verification: the main-site `riotgames.com/en` Sign In flow normally
returns logged in without an email-code prompt, but Riot may still require a
six-digit code emailed for a new or unverified device (`Remember this device
for 30 days`).  Complete that step once interactively in the dedicated profile
so later runs can reuse the trusted device; the runner never attempts to
bypass MFA or click Send/Resend automatically.  With foreground
`--native --submit` the plain Chrome window is left open on the verification
screen for the operator; with `--native --background --submit` the hidden
window is closed and the run exits `8` (rerun foreground only if interactive
verification is needed); with the Playwright engine the run exits with code `8`
and leaves the browser state for the operator.

Alternative without a browser/OTP: if Riot Client is installed **and signed
in**, its loopback API exposes the current account's Riot ID.  This only works
for the account already signed into Riot Client (it cannot log in another
account), and the lockfile password/tokens stay in memory:

```powershell
.venv\Scripts\python.exe scripts\live\riot_client_alias.py
.venv\Scripts\python.exe scripts\live\riot_client_alias.py --json
```

It prints `game_name#tag_line` only.  On this machine Riot Client was signed
into a different account than the browser-run account, so always confirm which
account the operator wants before reporting the returned Riot ID.

Artifacts per run in `artifacts/runs/riot_solve/<stamp>/`: `page.png`,
`frame.png`, `board.json`, `analysis.json` (when solved), `plan.json`,
`result.json`, `summary.json`; animal boards also save `canvas.png`.
`--native` saves `summary.json`, empty `login_events.json` /
`login_request.json` (no CDP request capture), and screenshots
`native_home.png` (public homepage, capture-only), `native_ready.png`,
`native_filled.png`, `native_logged_in.png` (success or existing session), at
the gate `native_verification.png` (or `native_after_login.png` on timeout).
Once the sign-in form is involved, the credential form band and Chrome
password popup are redacted in every native snapshot; passwords are never
written to artifacts.

Exit codes: `0` plan ready / passed / login succeeded, `1` error or failed
submit, `2` missing credentials, `3` unsupported family, `4` solver
unavailable, `5` solver returned no targets, `6` no challenge/login outcome,
`7` login failed (`auth_failure` and similar), `8` email verification
required.  A failed login never exits `0`; hCaptcha passing is not treated as
authentication success.

Prototype banks (loaded lazily by the solvers): `artifacts/riot_prototypes/`
(animal stickers, rebuilt by `scripts/research/riot_build_prototypes.py`) and
`artifacts/riot_grid_prototypes/` (grid objects, rebuilt by
`scripts/research/riot_build_grid_prototypes.py`).  Family details and replay
scripts are in `docs/CHALLENGE_TYPES.md` §9.  Live status 2026-12-20: the
operator's credentials are valid — a manual Brave login and a plain-Chrome
OS-input login both reached Riot's emailed-code “Verification Required” screen
in ~3 s with a single submission and no visible hCaptcha challenge.  The
earlier Playwright/CDP path triggered a visible challenge and Riot answered
HTTP 200 `{"type":"auth","error":"auth_failure"}` even for valid credentials
and a solved token.  A plain-Chrome test via `https://www.riotgames.com/en`
header **Sign In** submitted once and returned to the homepage logged in with
no OTP screen; the dedicated test profile held Riot's SSO session cookies
(`__Secure-access_token`, `__Secure-session_state`, xsso refresh token), so the
`--native --submit` path now uses that main-site flow and verifies the stored
session before exit `0`.  Capture-only live run detected `size_grid` with 9
tiles + reference and made **0 clicks**.

---

## Before a long development session

```powershell
# Make sure the working tree is backed up (example destination).
robocopy . "F:\my projects\steamgen_progress_$(Get-Date -Format yyyyMMdd_HHmm)" `
    /E /COPY:DAT /DCOPY:T /R:1 /W:1 /MT:16 /NFL /NDL /NP `
    /XD .venv data artifacts\profiles artifacts\collected
```
