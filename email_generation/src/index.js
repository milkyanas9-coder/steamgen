import PostalMime from "postal-mime";

const MAX_TEXT = 100_000; // D1 rows are capped at 1 MB; keep well under
const MAX_HTML = 200_000;
const GM_BASE = "https://api.guerrillamail.com/ajax.php";

/* ------------------------------------------------------------------ utils */

const json = (data, status = 200, extra = {}) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", ...extra },
  });

function corsHeaders(env, request) {
  const origin = request.headers.get("Origin") || "";
  const allowed = (env.ALLOWED_ORIGIN || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  // If nothing is configured, fall back to echoing the caller (dev convenience).
  const allowOrigin =
    allowed.length === 0 ? origin || "*" : allowed.includes(origin) ? origin : allowed[0];

  return {
    "Access-Control-Allow-Origin": allowOrigin,
    "Access-Control-Allow-Methods": "GET,POST,PATCH,DELETE,OPTIONS",
    "Access-Control-Allow-Headers": "Authorization,Content-Type",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

function threadKey(subject, fromAddr) {
  const s = (subject || "")
    .replace(/^\s*((re|fw|fwd|aw|sv)\s*:\s*)+/i, "")
    .trim()
    .toLowerCase();
  return `${s}|${fromAddr}`;
}

function toSnippet(text, html) {
  const base = text || (html || "").replace(/<[^>]+>/g, " ");
  return base.replace(/\s+/g, " ").trim().slice(0, 220);
}

async function storeMessage(env, m) {
  const row = await env.DB.prepare(
    `INSERT OR IGNORE INTO messages
       (message_id, thread_id, from_addr, from_name, to_addr, subject, snippet,
        text_body, html_body, size, received_at, is_read)
     VALUES (?,?,?,?,?,?,?,?,?,?,?,?)`
  )
    .bind(
      m.messageId,
      threadKey(m.subject, m.fromAddr),
      m.fromAddr,
      m.fromName || "",
      m.toAddr || "",
      m.subject,
      m.snippet,
      m.text,
      m.html,
      m.size || 0,
      m.receivedAt,
      m.isRead ? 1 : 0
    )
    .run();

  // Attachment metadata only. Bytes would blow past the D1 row limit — store
  // them in R2 (see README) and write the key back into attachments.r2_key.
  const id = row.meta?.last_row_id;
  const inserted = row.meta?.changes !== 0;
  if (inserted && id && m.attachments?.length) {
    const stmt = env.DB.prepare(
      `INSERT INTO attachments (message_id, filename, content_type, size) VALUES (?,?,?,?)`
    );
    await env.DB.batch(
      m.attachments.map((a) =>
        stmt.bind(id, a.filename || "attachment", a.contentType || "application/octet-stream", a.size || 0)
      )
    );
  }
  return inserted;
}

/* ------------------------------------------------------------ email ingest */

async function ingest(message, env) {
  const raw = await new Response(message.raw).arrayBuffer();
  const mail = await new PostalMime().parse(raw);

  const fromAddr = (mail.from?.address || message.from || "").toLowerCase();
  const fromName = mail.from?.name || "";
  const toAddr = mail.to?.[0]?.address || message.to || "";
  const subject = (mail.subject || "(no subject)").slice(0, 998);
  const text = (mail.text || "").slice(0, MAX_TEXT);
  const html = (mail.html || "").slice(0, MAX_HTML);
  const snippet = toSnippet(text, html);

  const headerId = mail.headers?.find?.((h) => h.key === "message-id")?.value;
  const messageId = (headerId || `${fromAddr}-${Date.parse(mail.date || "") || Date.now()}-${raw.byteLength}`).slice(0, 500);
  const receivedAt = Date.parse(mail.date || "") || Date.now();

  await storeMessage(env, {
    messageId,
    fromAddr,
    fromName,
    toAddr,
    subject,
    snippet,
    text,
    html,
    size: raw.byteLength,
    receivedAt,
    attachments: (mail.attachments || []).map((a) => ({
      filename: a.filename || "attachment",
      contentType: a.mimeType || "application/octet-stream",
      size: a.content?.byteLength ?? a.content?.length ?? 0,
    })),
  });

  if (env.FORWARD_TO) {
    try {
      await message.forward(env.FORWARD_TO);
    } catch (e) {
      console.error("forward failed:", e?.message || e);
    }
  }
}

/* ------------------------------------------------- Guerrilla Mail bridge
 * Stopgap until a custom domain is delegated to this account: the Worker
 * polls a Guerrilla Mail inbox and copies new messages into D1 so the inbox
 * UI has something real to show. Remove once Email Routing is live.
 */

let gmSid = null;

async function gmGet(query) {
  const r = await fetch(`${GM_BASE}?${query}`, {
    headers: {
      accept: "application/json",
      "user-agent":
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    },
  });
  if (!r.ok) throw new Error(`guerrillamail ${r.status}`);
  return r.json();
}

async function gmSession(env, force = false) {
  if (gmSid && !force) return gmSid;
  const user = env.GM_USER || "grokaala";
  const s = await gmGet("f=get_email_address&lang=en");
  const r = await gmGet(
    `f=set_email_user&email_user=${encodeURIComponent(user)}&lang=en&sid_token=${s.sid_token}`
  );
  gmSid = r.sid_token || s.sid_token;
  return gmSid;
}

async function pollGm(env) {
  let sid = await gmSession(env);
  let list = await gmGet(`f=get_email_list&offset=0&sid_token=${sid}`);
  if (!list || !Array.isArray(list.list)) {
    sid = await gmSession(env, true);
    list = await gmGet(`f=get_email_list&offset=0&sid_token=${sid}`);
  }

  const items = list?.list || [];
  let added = 0;

  for (const it of items) {
    const key = `gm:${it.mail_id}-${it.mail_timestamp}`;
    const exists = await env.DB.prepare("SELECT 1 AS x FROM messages WHERE message_id = ?").bind(key).first();
    if (exists) continue;

    let d = it;
    try {
      d = await gmGet(`f=fetch_email&email_id=${encodeURIComponent(it.mail_id)}&sid_token=${sid}`);
    } catch (e) {
      console.error("gm fetch failed:", e?.message || e);
    }

    const fromRaw = d.mail_from || it.mail_from || "";
    const m = String(fromRaw).match(/^\s*(.*?)\s*<([^>]+)>\s*$/);
    const fromAddr = (m ? m[2] : fromRaw).toLowerCase();
    const fromName = m ? m[1].replace(/^"|"$/g, "") : "";

    const body = d.mail_body || "";
    const isHtml = d.content_type === "html" || /<\/?[a-z][\s\S]*>/i.test(body);
    const html = isHtml ? body.slice(0, MAX_HTML) : "";
    const text = (isHtml ? body.replace(/<[^>]+>/g, " ") : body).replace(/\s+/g, " ").trim().slice(0, MAX_TEXT);
    const subject = (d.mail_subject || it.mail_subject || "(no subject)").slice(0, 998);

    const inserted = await storeMessage(env, {
      messageId: key,
      fromAddr,
      fromName,
      toAddr: `${env.GM_USER || "grokaala"}@guerrillamailblock.com`,
      subject,
      snippet: it.mail_excerpt ? it.mail_excerpt.replace(/\s+/g, " ").trim().slice(0, 220) : toSnippet(text, html),
      text,
      html,
      size: d.mail_size || it.mail_size || 0,
      receivedAt: (Number(d.mail_timestamp || it.mail_timestamp) || Math.floor(Date.now() / 1000)) * 1000,
      isRead: !!(it.mail_read && Number(it.mail_read) > 0),
      attachments: [],
    });
    if (inserted) added++;
  }

  return { ok: true, checked: items.length, added };
}

/* ------------------------------------------------------------------ routes */

async function listMessages(url, env, cors) {
  const folder = url.searchParams.get("folder") || "inbox";
  const q = (url.searchParams.get("q") || "").trim();
  const limit = Math.min(Number(url.searchParams.get("limit") || 50), 200);
  const before = Number(url.searchParams.get("before") || Date.now() + 1);

  const where = ["received_at < ?"];
  const args = [before];

  if (folder === "trash") where.push("is_deleted = 1");
  else {
    where.push("is_deleted = 0");
    if (folder === "starred") where.push("is_starred = 1");
  }

  if (q) {
    where.push("(subject LIKE ? OR from_addr LIKE ? OR from_name LIKE ? OR snippet LIKE ?)");
    const like = `%${q}%`;
    args.push(like, like, like, like);
  }

  const sql = `SELECT id, thread_id, from_addr, from_name, to_addr, subject, snippet,
                      received_at, size, is_read, is_starred, is_deleted
               FROM messages WHERE ${where.join(" AND ")}
               ORDER BY received_at DESC LIMIT ?`;
  const { results } = await env.DB.prepare(sql).bind(...args, limit).all();

  return json(
    {
      messages: results,
      nextBefore: results.length === limit ? results[results.length - 1].received_at : null,
    },
    200,
    cors
  );
}

async function getMessage(id, env, cors) {
  const msg = await env.DB.prepare("SELECT * FROM messages WHERE id = ?").bind(id).first();
  if (!msg) return json({ error: "not found" }, 404, cors);

  const { results: attachments } = await env.DB.prepare(
    "SELECT id, filename, content_type, size FROM attachments WHERE message_id = ?"
  )
    .bind(id)
    .all();

  await env.DB.prepare("UPDATE messages SET is_read = 1 WHERE id = ? AND is_read = 0").bind(id).run();

  return json({ message: { ...msg, is_read: 1 }, attachments }, 200, cors);
}

async function patchMessage(id, request, env, cors) {
  const body = await request.json().catch(() => ({}));
  const sets = [];
  const args = [];

  if (typeof body.is_read === "boolean") { sets.push("is_read = ?"); args.push(body.is_read ? 1 : 0); }
  if (typeof body.is_starred === "boolean") { sets.push("is_starred = ?"); args.push(body.is_starred ? 1 : 0); }
  if (typeof body.is_deleted === "boolean") { sets.push("is_deleted = ?"); args.push(body.is_deleted ? 1 : 0); }

  if (!sets.length) return json({ error: "no updatable fields" }, 400, cors);

  await env.DB.prepare(`UPDATE messages SET ${sets.join(", ")} WHERE id = ?`).bind(...args, id).run();
  return json({ ok: true }, 200, cors);
}

async function deleteMessage(id, env, cors) {
  // Soft delete first; hard delete only from trash.
  const msg = await env.DB.prepare("SELECT is_deleted FROM messages WHERE id = ?").bind(id).first();
  if (!msg) return json({ error: "not found" }, 404, cors);

  if (msg.is_deleted) {
    await env.DB.prepare("DELETE FROM messages WHERE id = ?").bind(id).run();
    return json({ ok: true, purged: true }, 200, cors);
  }

  await env.DB.prepare("UPDATE messages SET is_deleted = 1 WHERE id = ?").bind(id).run();
  return json({ ok: true, purged: false }, 200, cors);
}

async function stats(env, cors) {
  const row = await env.DB.prepare(
    `SELECT
       COUNT(*) FILTER (WHERE is_deleted = 0 AND is_read = 0) AS unread,
       COUNT(*) FILTER (WHERE is_deleted = 0) AS inbox,
       COUNT(*) FILTER (WHERE is_deleted = 1) AS trash
     FROM messages`
  ).first();
  return json(row, 200, cors);
}

/* ------------------------------------------------------------------ export */

export default {
  async email(message, env, ctx) {
    ctx.waitUntil(
      ingest(message, env).catch((e) => {
        console.error("ingest failed:", e?.stack || e?.message || e);
        message.setReject("Temporary failure, try again later.");
      })
    );
  },

  async scheduled(event, env, ctx) {
    ctx.waitUntil(
      pollGm(env).catch((e) => console.error("guerrillamail poll failed:", e?.message || e))
    );
  },

  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const cors = corsHeaders(env, request);

    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors });
    if (url.pathname === "/health") return json({ ok: true, service: "webmail-api" }, 200, cors);

    const auth = request.headers.get("Authorization") || "";
    const token = auth.replace(/^Bearer\s+/i, "").trim();
    if (!env.API_TOKEN || token !== env.API_TOKEN) {
      return json({ error: "unauthorized" }, 401, cors);
    }

    const p = url.pathname;
    const m = p.match(/^\/api\/messages\/(\d+)$/);

    try {
      if (p === "/api/messages" && request.method === "GET") return listMessages(url, env, cors);
      if (p === "/api/stats" && request.method === "GET") return stats(env, cors);
      if (p === "/api/sync" && request.method === "POST") return json(await pollGm(env), 200, cors);
      if (m && request.method === "GET") return getMessage(Number(m[1]), env, cors);
      if (m && request.method === "PATCH") return patchMessage(Number(m[1]), request, env, cors);
      if (m && request.method === "DELETE") return deleteMessage(Number(m[1]), env, cors);
      return json({ error: "not found" }, 404, cors);
    } catch (e) {
      return json({ error: String(e?.message || e) }, 500, cors);
    }
  },
};
