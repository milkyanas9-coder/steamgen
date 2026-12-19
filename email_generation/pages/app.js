const $ = (sel) => document.querySelector(sel);

const state = {
  base: localStorage.getItem("wm.base") || "",
  token: localStorage.getItem("wm.token") || "",
  folder: "inbox",
  q: "",
  selected: null,
};

const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const fmtTime = (ms) => {
  const d = new Date(ms);
  const today = new Date();
  const sameDay = d.toDateString() === today.toDateString();
  return sameDay
    ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : d.toLocaleDateString([], { month: "short", day: "numeric" });
};

/* -------------------------------------------------------------------- api */

async function api(path, opts = {}) {
  const res = await fetch(state.base.replace(/\/$/, "") + path, {
    ...opts,
    headers: {
      Authorization: `Bearer ${state.token}`,
      "Content-Type": "application/json",
      ...(opts.headers || {}),
    },
  });

  const text = await res.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch { /* non-JSON */ }

  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

/* ------------------------------------------------------------------- gate */

function showGate(error) {
  $("#gate").hidden = false;
  $("#app").hidden = true;
  $("#in-base").value = state.base;
  const err = $("#gate-error");
  err.hidden = !error;
  err.textContent = error || "";
}

$("#gate-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  state.base = $("#in-base").value.trim();
  state.token = $("#in-token").value.trim();

  try {
    const health = await fetch(state.base.replace(/\/$/, "") + "/health").then((r) => r.json());
    if (!health.ok) throw new Error("Worker did not answer /health");
    await api("/api/stats");
  } catch (err) {
    showGate(`Could not connect: ${err.message}`);
    return;
  }

  localStorage.setItem("wm.base", state.base);
  localStorage.setItem("wm.token", state.token);
  $("#gate").hidden = true;
  $("#app").hidden = false;
  refresh();
});

$("#btn-signout").addEventListener("click", () => {
  localStorage.removeItem("wm.base");
  localStorage.removeItem("wm.token");
  state.base = state.token = "";
  showGate();
});

/* ------------------------------------------------------------------ lists */

async function refresh() {
  try {
    await api("/api/sync", { method: "POST" }).catch(() => {});
    const [list, stats] = await Promise.all([
      api(`/api/messages?folder=${state.folder}&q=${encodeURIComponent(state.q)}`),
      api("/api/stats"),
    ]);
    renderList(list.messages);
    $("#count-inbox").textContent = stats.unread || "";
    $("#count-trash").textContent = stats.trash || "";
  } catch (err) {
    if (/unauthorized/i.test(err.message)) showGate("Token rejected. Check the API_TOKEN secret.");
    else console.error(err);
  }
}

function renderList(messages) {
  const box = $("#messages");
  box.innerHTML = "";
  $("#list-empty").hidden = messages.length > 0;

  for (const m of messages) {
    const row = document.createElement("div");
    row.className = "row" + (m.is_read ? "" : " unread") + (state.selected === m.id ? " selected" : "");
    row.innerHTML = `
      <div class="top">
        <span class="from">${esc(m.from_name || m.from_addr)}</span>
        <span class="time">${esc(fmtTime(m.received_at))}</span>
      </div>
      <div class="subject">${esc(m.subject || "(no subject)")}</div>
      <div class="snippet">${esc(m.snippet || "")}</div>`;
    row.addEventListener("click", () => openMessage(m.id));
    box.appendChild(row);
  }
}

/* ----------------------------------------------------------------- reader */

async function openMessage(id) {
  state.selected = id;
  document.querySelectorAll(".row").forEach((r) => r.classList.remove("selected"));

  try {
    const { message, attachments } = await api(`/api/messages/${id}`);
    const reader = $("#reader");

    reader.innerHTML = `
      <header>
        <h2>${esc(message.subject || "(no subject)")}</h2>
        <div class="meta">
          <strong>${esc(message.from_name || message.from_addr)}</strong>
          &lt;${esc(message.from_addr)}&gt;<br />
          to ${esc(message.to_addr || "—")} · ${new Date(message.received_at).toLocaleString()}
        </div>
        <div class="actions">
          <button data-act="star">${message.is_starred ? "★ Unstar" : "☆ Star"}</button>
          <button data-act="unread">Mark unread</button>
          <button data-act="delete" class="danger">Delete</button>
        </div>
      </header>
      <div id="body-slot"></div>
      ${attachments.length ? `<div class="attachments">${attachments.map((a) => `<span>${esc(a.filename)} · ${Math.round((a.size || 0) / 1024)} KB</span>`).join("")}</div>` : ""}
    `;

    const slot = $("#body-slot");
    if (message.html_body) {
      const frame = document.createElement("iframe");
      frame.className = "frame";
      frame.setAttribute("sandbox", ""); // no scripts, no same-origin
      frame.srcdoc = message.html_body;
      slot.appendChild(frame);
      frame.addEventListener("load", () => {
        try { frame.style.height = Math.min(frame.contentWindow.document.body.scrollHeight + 40, 1200) + "px"; } catch { /* ignore */ }
      });
    } else {
      const pre = document.createElement("div");
      pre.className = "plain";
      pre.textContent = message.text_body || message.snippet || "(empty message)";
      slot.appendChild(pre);
    }

    reader.querySelector('[data-act="star"]').addEventListener("click", async () => {
      await api(`/api/messages/${id}`, { method: "PATCH", body: JSON.stringify({ is_starred: !message.is_starred }) });
      openMessage(id);
      refresh();
    });

    reader.querySelector('[data-act="unread"]').addEventListener("click", async () => {
      await api(`/api/messages/${id}`, { method: "PATCH", body: JSON.stringify({ is_read: false }) });
      state.selected = null;
      reader.innerHTML = '<p class="muted empty">Select a message to read.</p>';
      refresh();
    });

    reader.querySelector('[data-act="delete"]').addEventListener("click", async () => {
      await api(`/api/messages/${id}`, { method: "DELETE" });
      state.selected = null;
      reader.innerHTML = '<p class="muted empty">Select a message to read.</p>';
      refresh();
    });

    document.getElementById("app").classList.add("reading");
    refresh();
  } catch (err) {
    console.error(err);
  }
}

/* --------------------------------------------------------------- controls */

document.querySelectorAll(".nav").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.folder = btn.dataset.folder;
    state.selected = null;
    $("#reader").innerHTML = '<p class="muted empty">Select a message to read.</p>';
    refresh();
  });
});

let searchTimer;
$("#search").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  const v = e.target.value;
  searchTimer = setTimeout(() => { state.q = v; refresh(); }, 250);
});

$("#btn-refresh").addEventListener("click", refresh);

/* ------------------------------------------------------------------- boot */

if (state.base && state.token) {
  $("#gate").hidden = true;
  $("#app").hidden = false;
  refresh();
} else {
  showGate();
}
