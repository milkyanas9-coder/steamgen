# Webmail on Cloudflare

Inbound email → Worker → D1 → Pages inbox.

```
inbound mail ──► Email Routing ──► Worker (email handler) ──► D1
                                                              │
                        Pages inbox UI ──► Worker /api/* ─────┘
```

## Status (live, 2026-12-17)

- Worker: `https://webmail-api.gordp-discord-bot.workers.dev` (`/health` OK)
- Pages UI: `https://webmail-ac9.pages.dev`
- D1: `webmail` (`a95e0ef0-f818-4735-b9ef-0b94cf80ac2c`)
- `API_TOKEN` was set via `wrangler secret put`; the current value and base URL
  live in the untracked local `.dev.vars` (also mirrored to the `steamgen`
  client as a fallback; `steamgen.mail.webmail` reads it). **Do not commit or
  share `.dev.vars`.**
- Verified: `POST /api/sync` returned `{"ok":true,"checked":2,"added":0}` and
  `GET /api/messages` listed 2 messages (Guerrilla welcome + SMTP test mail).
- Still required for real catch-all: a domain added to the Cloudflare account
  (currently 0 zones) + Email Routing enabled + catch-all → Worker.

## ⚠️ Prerequisite: you need a domain

**Email Routing only works on a zone** (a domain you own and have added to
Cloudflare). There is no way to receive mail on `*.workers.dev` or
`*.pages.dev` — Cloudflare does not hand out mail-capable domains.

The account `grokaala@gmail.com` currently has **zero zones**, so the email
leg cannot be switched on until a domain is added:

1. Buy/point a domain and add it in the dashboard → *Websites → Add a site*.
2. Change its nameservers at the registrar to the pair Cloudflare gives you.
3. Wait for status **Active**.
4. Then enable *Email → Email Routing* for that zone.

Everything else (Worker, D1, Pages UI) can be deployed and tested before the
domain is ready — the inbox will simply be empty.

## Setup

```bash
npm install

# 1. Database
npx wrangler d1 create webmail
#    copy the database_id into wrangler.toml
npm run db:apply

# 2. API secret used by the inbox UI
npx wrangler secret put API_TOKEN

# 3. Deploy the Worker
npm run deploy

# 4. Deploy the UI
npm run pages:deploy
#    then set ALLOWED_ORIGIN in wrangler.toml to the pages.dev URL and redeploy
```

## Wiring inbound mail (needs the domain)

After the zone is Active:

```bash
# Enable Email Routing on the zone
curl -X POST "https://api.cloudflare.com/client/v4/zones/$ZONE_ID/email/routing/enable" \
  -H "X-Auth-Email: grokaala@gmail.com" \
  -H "X-Auth-Key: $CF_GLOBAL_KEY"

# Point a catch-all rule at the Worker
curl -X POST "https://api.cloudflare.com/client/v4/zones/$ZONE_ID/email/routing/rules/catch_all" \
  -H "X-Auth-Email: grokaala@gmail.com" \
  -H "X-Auth-Key: $CF_GLOBAL_KEY" \
  -H "Content-Type: application/json" \
  --data '{"name":"to worker","enabled":true,"matchers":[{"type":"all"}],"actions":[{"type":"worker","value":["webmail-api"]}]}'
```

Or in the dashboard: *Email → Email Routing → Routes → Catch-all → Send to a
Worker*.

## ⚠️ Stopgap inbox (Guerrilla Mail)

Until a custom domain is delegated to this account, the Worker bridges a
Guerrilla Mail inbox so the UI has real mail to show:

- Address: `grokaala@guerrillamailblock.com` (set via `GM_USER` in `wrangler.toml`)
- Cron trigger runs every minute, polls the Guerrilla Mail API, and copies new
  messages into D1 (deduped by `gm:<mail_id>-<timestamp>`).
- `POST /api/sync` triggers the same poll on demand; the UI calls it on refresh.
- Guerrilla Mail keeps upstream mail for ~1 hour — the D1 copy is permanent.
- Remove the bridge (and the `crons` trigger) once Email Routing is live on a
  real domain; the `email()` handler already writes to the same D1 tables.

## API

All routes require `Authorization: Bearer <API_TOKEN>`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness (unauthenticated) |
| GET | `/api/stats` | Unread / inbox / trash counts |
| GET | `/api/messages?folder=inbox&q=&limit=&before=` | List (`inbox`, `starred`, `trash`) |
| GET | `/api/messages/:id` | Full message + attachment metadata |
| PATCH | `/api/messages/:id` | `{is_read,is_starred,is_deleted}` |
| DELETE | `/api/messages/:id` | Soft delete, then purge from trash |

## Design notes

- **Bodies are truncated** at 100 KB text / 200 KB HTML. D1 rows max out at
  1 MB, and mail bodies regularly exceed that once encoded.
- **Attachments store metadata only.** Bytes belong in R2 (needs R2 enabled on
  the account — currently off) with the key written to `attachments.r2_key`.
- **HTML is rendered in a sandboxed iframe** with `sandbox=""`, so message
  scripts cannot run or reach the app's origin.
- **The UI token lives in `localStorage`.** For anything beyond personal use,
  put Cloudflare Access in front of the Pages project instead.
