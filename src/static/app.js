/* Meridian Intranet Copilot — vanilla JS front end. No build step, no external requests. */
(() => {
  "use strict";

  const ROLES = [
    ["public", "Public"], ["engineering", "Engineering"], ["hr", "HR"], ["finance", "Finance"], ["admin", "Admin"],
  ];
  const TIERS = ["public", "engineering", "hr", "finance"];
  const SUGGESTIONS = {
    public: [
      ["What are the core office hours?", "handbook"],
      ["What is the minimum password length?", "handbook"],
      ["How many days of annual leave do full-time employees receive?", "rbac test"],
    ],
    engineering: [
      ["What is the maximum p95 latency allowed for the production API under the SLA?", "sop"],
      ["What is the total budget in USD of all active projects?", "sql"],
      ["What is the average resolution time in minutes for critical incidents?", "sql"],
      ["What is the Q3 budget cap for the Engineering department?", "rbac test"],
    ],
    hr: [
      ["Who must approve a leave request longer than 10 days?", "policy"],
      ["How many days of annual leave do full-time employees receive?", "policy"],
      ["What is the maximum p95 latency allowed for the production API?", "rbac test"],
    ],
    finance: [
      ["What is the total cost of the Hardware_BOM?", "xlsx"],
      ["What is the Q3 budget cap for the Engineering department?", "xlsx"],
      ["How many projects are over budget?", "sql"],
    ],
    admin: [
      ["Which project has the highest spent_usd?", "sql"],
      ["Who must approve a leave request longer than 10 days?", "policy"],
      ["What is the capital of Australia?", "out of scope"],
    ],
  };

  const $ = (sel, el = document) => el.querySelector(sel);
  const thread = $("#thread");
  const drawer = $("#drawer");
  const scrim = $("#scrim");
  const q = $("#question");
  const askBtn = $("#ask");
  const store = {
    get(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
  };
  let role = store.get("mer.role", "engineering");
  if (!ROLES.some(([r]) => r === role)) role = "engineering";

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmtNum = (v) => (typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: 4 }) : esc(v));

  async function api(path, opts = {}) {
    const res = await fetch(path, opts);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : res.statusText);
    return body;
  }

  /* ---------------- roles & scope ---------------- */
  function renderRoles() {
    const wrap = $("#roles");
    wrap.innerHTML = "";
    for (const [id, label] of ROLES) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(id === role));
      b.addEventListener("click", () => setRole(id));
      wrap.appendChild(b);
    }
  }

  function setRole(id) {
    role = id;
    store.set("mer.role", id);
    renderRoles();
    renderSuggestions();
    loadScope();
  }

  async function loadScope() {
    const el = $("#scope");
    try {
      const s = await api(`/api/sources?role=${encodeURIComponent(role)}`);
      const docs = s.documents.map((d) => esc(d.file)).join(", ") || "none";
      const tables = s.tables.map((t) => esc(t.table)).join(", ") || "none";
      el.innerHTML = `Acting as <b>${esc(role)}</b> · tiers [${s.tiers.map(esc).join(", ")}] · documents: ${docs} · tables: ${tables}`;
    } catch (e) {
      el.textContent = `Scope unavailable: ${e.message}`;
    }
  }

  function renderSuggestions() {
    const ol = $("#suggestions");
    if (!ol) return;
    ol.innerHTML = "";
    for (const [text, tag] of SUGGESTIONS[role] || []) {
      const li = document.createElement("li");
      li.innerHTML = `<button type="button"><span>${esc(text)}</span><span class="tag">${esc(tag)}</span></button>`;
      li.firstChild.addEventListener("click", () => ask(text));
      ol.appendChild(li);
    }
  }

  /* ---------------- answer rendering ---------------- */
  function renderAnswer(text, citations) {
    let html = esc(text);
    // citations -> buttons (canonical labels are returned by the enforcer, so exact matching is safe)
    const labels = [...new Set(citations || [])].sort((a, b) => b.length - a.length);
    labels.forEach((label, i) => {
      const e = esc(label);
      html = html.split(e).join(`\u0000${i}\u0000`);
    });
    html = html.replace(/\u0000(\d+)\u0000/g, (_, i) => {
      const label = labels[Number(i)];
      return `<button type="button" class="cite" data-cite="${esc(label)}">${esc(label.slice(1, -1))}</button>`;
    });
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    // paragraphs and "- " bullet lists
    const out = [];
    let list = [];
    for (const line of html.split(/\n+/)) {
      if (/^\s*[-•*]\s+/.test(line)) { list.push(`<li>${line.replace(/^\s*[-•*]\s+/, "")}</li>`); continue; }
      if (list.length) { out.push(`<ul>${list.join("")}</ul>`); list = []; }
      if (line.trim()) out.push(`<p>${line}</p>`);
    }
    if (list.length) out.push(`<ul>${list.join("")}</ul>`);
    return out.join("");
  }

  function stepSummary(s) {
    const skip = new Set(["node", "ms", "hits"]);
    return Object.entries(s)
      .filter(([k, v]) => !skip.has(k) && v !== null && v !== undefined && !(Array.isArray(v) && !v.length))
      .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`)
      .join("  ");
  }

  function renderTrace(r) {
    const t = r.trace || {};
    const ex = t.executed;
    const ret = t.retrieval;
    const parts = [];
    parts.push(`<h4>Route</h4><dl class="kv">
      <dt>route</dt><dd>${esc(r.route || "—")} <span class="soft">(${esc(t.route_source || "")})</span></dd>
      <dt>reason</dt><dd>${esc(t.route_reason || "—")}</dd>
      <dt>role / tiers</dt><dd>${esc(t.role)} → [${(t.tiers || []).map(esc).join(", ")}]</dd>
      <dt>model</dt><dd>${esc(t.llm)}</dd>
      ${r.refused ? `<dt>refusal</dt><dd>${esc(r.refusal_reason || "")}</dd>` : ""}
    </dl>`);
    if (ex) {
      parts.push(`<h4>Executed ${esc(ex.tool === "sql" ? "SQL (read-only sandbox)" : "Python (restricted sandbox)")}</h4>
        <pre class="code">${esc(ex.code)}</pre>
        <dl class="kv" style="margin-top:6px"><dt>planner</dt><dd>${esc(ex.planner)}</dd>
        <dt>tables</dt><dd>${(ex.tables || []).map(esc).join(", ") || "—"}</dd>
        <dt>exec time</dt><dd>${esc(ex.exec_ms)} ms</dd></dl>`);
    }
    if ((t.calc_attempts || []).length) {
      parts.push(`<h4>Calculation attempts</h4>` + t.calc_attempts.map((a) =>
        `<div class="warn">${esc(a.source)}: ${esc(a.error || a.tool || "")}${a.code ? `<br>${esc(a.code)}` : ""}</div>`).join(""));
    }
    if (ret) {
      const hits = (t.steps.find((s) => s.node === "retrieve") || {}).hits || [];
      parts.push(`<h4>Retrieval · ${esc(ret.fusion || "")}</h4>
        <dl class="kv"><dt>candidates</dt><dd>${esc(ret.candidates)} (RBAC-filtered in Qdrant)</dd>
        <dt>kept</dt><dd>${esc(ret.kept)} · threshold cos ≥ ${esc(ret.threshold)} · best ${esc(ret.max_score)}</dd>
        <dt>post-filter</dt><dd>${esc(ret.rbac_violations_blocked)} unauthorised chunk(s) blocked</dd></dl>
        ${hits.length ? `<div class="table-wrap"><table class="data" style="margin-top:6px"><tr><th>chunk</th><th>cosine</th><th>rrf</th></tr>
        ${hits.map((h) => `<tr><td>${esc(h.citation)}</td><td class="num">${esc(h.score)}</td><td class="num">${esc(h.rrf)}</td></tr>`).join("")}</table></div>` : ""}`);
    }
    parts.push(`<h4>Graph steps</h4><div class="table-wrap"><table class="steps"><tr><th>node</th><th>ms</th><th>detail</th></tr>
      ${(t.steps || []).map((s) => `<tr><td>${esc(s.node)}</td><td class="num">${esc(s.ms)}</td><td>${esc(stepSummary(s))}</td></tr>`).join("")}
      </table></div>`);
    if ((t.llm_calls || []).length) {
      parts.push(`<h4>LLM calls</h4>` + t.llm_calls.map((c) =>
        `<div>${esc(c.node)} · ${esc(c.ms)} ms · ${esc(c.prompt_tokens ?? "?")}→${esc(c.completion_tokens ?? "?")} tokens</div>`).join(""));
    }
    if ((t.warnings || []).length) parts.push(`<h4>Warnings</h4>` + t.warnings.map((w) => `<div class="warn">${esc(w)}</div>`).join(""));

    const routeBadge = `<span class="badge inv">${esc(r.route_label || "—")}</span>`;
    const ms = `<span class="badge soft">${Math.round(t.latency_ms || 0).toLocaleString()} ms</span>`;
    const sqlBadge = ex ? `<span class="badge soft">${esc(ex.tool)}</span>` : "";
    const ref = r.refused ? `<span class="badge">refused</span>` : `<span class="badge soft">${(r.citations || []).length} cited</span>`;
    return `<details class="trace"><summary><span class="label">Execution trace</span>${routeBadge}${sqlBadge}${ms}${ref}</summary>
      <div class="trace-body">${parts.join("")}</div></details>`;
  }

  /* ---------------- drawer ---------------- */
  function openSource(label, r, btn) {
    document.querySelectorAll(".cite.active").forEach((b) => b.classList.remove("active"));
    btn?.classList.add("active");
    const items = (r.sources || []).filter((s) => s.citation === label);
    $("#drawer-title").textContent = label.slice(1, -1);
    const body = $("#drawer-body");
    if (!items.length) {
      body.innerHTML = `<p>No source payload returned for this citation.</p>`;
    } else {
      body.innerHTML = items.map((s) => {
        if (s.type === "tool") {
          const table = s.columns ? `<div class="table-wrap"><table class="data"><tr>${s.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>
            ${(s.rows || []).map((row) => `<tr>${row.map((v) => `<td class="${typeof v === "number" ? "num" : ""}">${fmtNum(v)}</td>`).join("")}</tr>`).join("")}</table></div>`
            : `<pre class="code">${esc(JSON.stringify(s.result, null, 2))}</pre>`;
          return `<div class="chunk"><p class="kicker">Tool output · ${esc(s.tool)}</p>
            <pre class="code">${esc(s.code)}</pre><h4 class="kicker" style="margin-top:16px">Result</h4>${table}
            <dl class="kv" style="margin-top:12px"><dt>tables read</dt><dd>${(s.tables || []).map(esc).join(", ")}</dd></dl></div>`;
        }
        const loc = s.sheet_name ? `Sheet ${esc(s.sheet_name)}${s.row_range ? `, rows ${esc(s.row_range)}` : ""}` : `Page ${esc(s.page_number)}`;
        return `<div class="chunk"><dl class="kv">
            <dt>file</dt><dd>${esc(s.source_file)}</dd>
            <dt>location</dt><dd>${loc}</dd>
            <dt>section</dt><dd>${esc(s.section_title || "—")}</dd>
            <dt>access</dt><dd>${(s.allowed_roles || []).map(esc).join(", ")}</dd>
            <dt>relevance</dt><dd>cosine ${esc(s.score)} · rrf ${esc(s.rrf_score)}</dd>
            <dt>chunk id</dt><dd>${esc(s.id)}</dd></dl>
            <div class="chunk-text">${esc(s.text)}</div></div>`;
      }).join("");
    }
    drawer.classList.add("open");
    drawer.setAttribute("aria-hidden", "false");
    scrim.hidden = false;
    $("#close-drawer").focus();
  }

  function closeDrawer() {
    drawer.classList.remove("open");
    drawer.setAttribute("aria-hidden", "true");
    scrim.hidden = true;
    document.querySelectorAll(".cite.active").forEach((b) => b.classList.remove("active"));
  }

  /* ---------------- ask ---------------- */
  async function ask(text) {
    const question = (text ?? q.value).trim();
    if (!question) return;
    $("#intro")?.remove();
    q.value = "";
    autosize();
    const turn = document.createElement("article");
    turn.className = "turn";
    const when = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    turn.innerHTML = `<div class="q-meta">${esc(role)} · ${when}</div><h2 class="q-text">${esc(question)}</h2>
      <div class="answer pending">Routing, retrieving, verifying citations</div>`;
    thread.appendChild(turn);
    turn.scrollIntoView({ behavior: "smooth", block: "start" });
    askBtn.disabled = true;
    try {
      const r = await api("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, role }),
      });
      const ans = turn.querySelector(".answer");
      ans.className = "answer" + (r.refused ? " refusal" : "");
      ans.innerHTML = renderAnswer(r.answer, r.citations);
      ans.insertAdjacentHTML("afterend", renderTrace(r));
      ans.querySelectorAll(".cite").forEach((b) => b.addEventListener("click", () => openSource(b.dataset.cite, r, b)));
    } catch (e) {
      const ans = turn.querySelector(".answer");
      ans.className = "answer refusal";
      ans.textContent = `Request failed: ${e.message}`;
    } finally {
      askBtn.disabled = false;
      q.focus();
    }
  }

  function autosize() {
    q.style.height = "auto";
    q.style.height = Math.min(q.scrollHeight, 180) + "px";
  }

  /* ---------------- upload / re-index ---------------- */
  function initUpload() {
    const modal = $("#upload-modal");
    const log = $("#upload-log");
    const tiers = $("#upload-tiers");
    tiers.innerHTML = TIERS.map((t) => `<label><input type="checkbox" value="${t}" ${t === "public" ? "checked" : ""}> ${t}</label>`).join("");
    const show = (msg) => { log.hidden = false; log.textContent = msg; };
    const summarize = (rep) => [
      ...rep.results.map((x) => `${x.status.padEnd(10)} ${x.file}${x.chunks !== undefined ? `  (${x.chunks} chunks)` : ""}  roles=${(x.allowed_roles || []).join(",")}`),
      ...rep.errors.map((x) => `ERROR      ${x.file}: ${x.error}`),
      `total chunks: ${rep.total_chunks} · tables: ${rep.tables.join(", ")} · ${rep.seconds}s`,
    ].join("\n");

    $("#open-upload").addEventListener("click", () => { log.hidden = true; modal.showModal(); });
    $("#upload-submit").addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      const file = $("#upload-file").files[0];
      const roles = [...tiers.querySelectorAll("input:checked")].map((i) => i.value);
      if (!file) return show("Choose a file first.");
      if (!roles.length) return show("Select at least one access tier.");
      const fd = new FormData();
      fd.append("file", file);
      fd.append("allowed_roles", roles.join(","));
      fd.append("title", $("#upload-title-input").value);
      btn.disabled = true;
      show(`Uploading ${file.name} and indexing…`);
      try {
        const r = await api("/api/ingest/upload", { method: "POST", body: fd });
        show(`Indexed ${r.file} for [${r.allowed_roles.join(", ")}]\n\n${summarize(r.report)}`);
        loadScope(); loadHealth();
      } catch (e) { show(`Upload failed: ${e.message}`); } finally { btn.disabled = false; }
    });
    $("#reindex").addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      btn.disabled = true;
      show("Re-indexing…");
      try {
        const rep = await api("/api/ingest", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ force: $("#force-reindex").checked }),
        });
        show(summarize(rep));
        loadScope(); loadHealth();
      } catch (e) { show(`Re-index failed: ${e.message}`); } finally { btn.disabled = false; }
    });
  }

  async function loadHealth() {
    const el = $("#status");
    try {
      const h = await api("/api/health");
      const llm = h.llm.ok ? `<span class="ok">${esc(h.llm.provider)}:${esc(h.llm.model)}</span>` : `${esc(h.llm.provider)}:${esc(h.llm.model)} — ${esc(h.llm.detail)}`;
      el.innerHTML = `${esc(h.status)} · llm ${llm} · qdrant ${esc(h.qdrant.mode || "")} ${esc(h.qdrant.chunks ?? "?")} chunks · embeddings ${esc(h.embeddings.dense)} + ${esc(h.embeddings.sparse)} · no external calls`;
    } catch (e) {
      el.textContent = `API unreachable: ${e.message}`;
    }
  }

  /* ---------------- wire up ---------------- */
  $("#composer").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
  q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } });
  q.addEventListener("input", autosize);
  $("#close-drawer").addEventListener("click", closeDrawer);
  scrim.addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && drawer.classList.contains("open")) closeDrawer(); });

  renderRoles();
  renderSuggestions();
  initUpload();
  loadScope();
  loadHealth();
})();
