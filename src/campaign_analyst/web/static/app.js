const PALETTE = ["#4f7cff", "#22c55e", "#a855f7", "#06b6d4", "#ec4899"];

const state = {
  requests: [],
  activeId: null,
  context: null,
  result: null,
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function setStatus(msg, isError = false) {
  const banner = el("status-banner");
  if (!msg) {
    banner.className = "status-banner hidden";
    banner.textContent = "";
    return;
  }
  banner.className = isError ? "status-banner error" : "status-banner";
  banner.textContent = msg;
}

async function api(url, opts = {}) {
  const resp = await fetch(url, opts);
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

async function init() {
  const status = await api("/api/status");
  el("data-dir-input").value = status.data_dir;
  el("chain-input").value = status.provider_chain;

  const keyHtml = Object.entries(status.configured_keys)
    .map(([k, ok]) => `<span class="pill ${ok ? "pill-green" : "pill-muted"}">${escapeHtml(k)}: ${ok ? "key set" : "no key"}</span>`)
    .join("");
  el("key-badges").innerHTML = keyHtml;

  await loadRequests();
}

async function loadRequests() {
  const data = await api("/api/requests");
  state.requests = data.requests || [];
  el("request-count").textContent = String(state.requests.length);

  const list = el("request-list");
  list.innerHTML = "";
  for (const r of state.requests) {
    const btn = document.createElement("button");
    btn.className = `req-item ${r.request_id === state.activeId ? "active" : ""}`;
    btn.innerHTML = `
      <div class="req-item-top">
        <span>${escapeHtml(r.request_id)}</span>
        <span>$${Number(r.budget_usd).toLocaleString()}</span>
      </div>
      <div class="req-item-sub">${escapeHtml(r.objective)} · as of ${escapeHtml(r.as_of)}</div>
    `;
    btn.onclick = () => selectRequest(r.request_id);
    list.appendChild(btn);
  }

  if (state.requests.length > 0 && (!state.activeId || !state.requests.some((x) => x.request_id === state.activeId))) {
    await selectRequest(state.requests[0].request_id);
  }
}

async function selectRequest(requestId) {
  state.activeId = requestId;
  setStatus("");
  document.querySelectorAll(".req-item").forEach((n, idx) => {
    n.classList.toggle("active", state.requests[idx]?.request_id === requestId);
  });

  const data = await api(`/api/context?request_id=${encodeURIComponent(requestId)}`);
  state.context = data.context;
  state.result = data.cached_result || (await api(`/api/preview?request_id=${encodeURIComponent(requestId)}`));

  el("preview-btn").disabled = false;
  el("analyze-btn").disabled = false;
  render();
}

function render() {
  const ctx = state.context;
  const res = state.result;
  if (!ctx) return;

  const req = ctx.request;
  el("active-title").textContent = `${req.request_id} · ${req.campaign_id}`;
  el("active-question").textContent = req.question || "";
  el("kpi-budget").textContent = `$${Number(req.budget_usd).toLocaleString()}`;
  el("kpi-guardrail").textContent = `${req.secondary_metric} ${req.secondary_operator} ${req.secondary_limit_pct}%`;

  const isAgent = res?.mode === "agent";
  const allocs = isAgent ? res.recommendation.allocations : res?.optimization?.allocations_json || [];
  const unalloc = isAgent ? res.recommendation.unallocated_budget_usd : res?.optimization?.unallocated_budget_usd ?? Number(req.budget_usd);
  const allocSum = allocs.reduce((s, a) => s + Number(a.allocation_usd || 0), 0);

  el("kpi-allocated").textContent = `$${allocSum.toLocaleString()}`;
  el("kpi-unallocated").textContent = `$${Number(unalloc).toLocaleString()}`;

  const badge = el("verdict-badge");
  if (isAgent) {
    const v = res.validation?.verdict || "DONE";
    badge.textContent = v;
    badge.className = `pill ${v === "PASS" ? "pill-green" : v === "WARN" ? "pill-amber" : "pill-red"}`;
  } else {
    badge.textContent = "DETERMINISTIC PREVIEW";
    badge.className = "pill pill-muted";
  }

  renderAllocationBar(allocs, unalloc, Number(req.budget_usd));
  renderPlanTab(ctx, res, isAgent, allocs);
  renderDiagnosticsTab(ctx, res, isAgent);
  renderCreativesTab(ctx, res, isAgent);
  renderTraceTab(res, isAgent);
}

function renderAllocationBar(allocs, unalloc, budget) {
  const bar = el("allocation-bar");
  const legend = el("allocation-legend");
  if (!budget || budget <= 0) {
    bar.innerHTML = "";
    legend.innerHTML = "";
    return;
  }

  let segs = "";
  let leg = "";
  allocs.forEach((a, idx) => {
    const pct = Math.max(0, (Number(a.allocation_usd) / budget) * 100);
    const color = PALETTE[idx % PALETTE.length];
    segs += `<div class="alloc-seg" style="width:${pct}%;background:${color}" title="${escapeHtml(a.ad_variant_id)}"></div>`;
    leg += `<span><span class="legend-dot" style="background:${color}"></span>${escapeHtml(a.ad_variant_id)} @ ${escapeHtml(a.scope?.scope_id)}: $${a.allocation_usd}</span>`;
  });
  if (unalloc > 0) {
    const pct = Math.max(0, (Number(unalloc) / budget) * 100);
    segs += `<div class="alloc-seg" style="width:${pct}%;background:#334155"></div>`;
    leg += `<span><span class="legend-dot" style="background:#334155"></span>Unallocated: $${unalloc}</span>`;
  }
  bar.innerHTML = segs;
  legend.innerHTML = leg;
}

function renderPlanTab(ctx, res, isAgent, allocs) {
  const dm = isAgent ? res.recommendation.decision_metrics : res?.optimization?.decision_metrics_json || [];
  const warnings = !isAgent ? res?.optimization?.warnings || [] : [];

  let html = "";
  if (isAgent && res.recommendation.rationale) {
    const refs = (res.recommendation.evidence_refs || [])
      .map((r) => `<span class="pill pill-muted" title="${escapeHtml(r.detail)}">${escapeHtml(r.source_id)}</span>`)
      .join(" ");
    html += `
      <div class="card">
        <h3>AI Analyst Recommendation</h3>
        <p>${escapeHtml(res.recommendation.rationale)}</p>
        <div class="badge-wrap">${refs}</div>
      </div>`;
  } else if (warnings.length) {
    html += `<div class="card"><h3>Optimizer Notices</h3><p class="muted">${warnings.map(escapeHtml).join("<br>")}</p></div>`;
  }

  html += `<div class="card"><h3>Budget Allocation Split</h3>`;
  if (!allocs.length) {
    html += `<p class="muted">No allocations recommended; unsupported spend remains unallocated.</p>`;
  } else {
    html += `<table><thead><tr><th>Ad Variant</th><th>Scope</th><th>Allocation</th></tr></thead><tbody>`;
    for (const a of allocs) {
      html += `<tr><td><code>${escapeHtml(a.ad_variant_id)}</code></td><td><code>${escapeHtml(a.scope?.scope_id)}</code></td><td><strong>$${a.allocation_usd}</strong></td></tr>`;
    }
    html += `</tbody></table>`;
  }
  html += `</div>`;

  html += `<div class="card"><h3>Eligible Scope Decision Metrics</h3>`;
  if (!dm.length) {
    html += `<p class="muted">No eligible scope deliveries found.</p>`;
  } else {
    html += `<table><thead><tr><th>Ad</th><th>Scope</th><th>Spend</th><th>Outcomes</th><th>Primary</th><th>Secondary</th><th>Limit Met</th></tr></thead><tbody>`;
    for (const m of dm) {
      const ok = m.secondary?.meets_limit;
      const pill = ok === true ? "pill-green" : ok === false ? "pill-red" : "pill-amber";
      html += `<tr>
        <td><code>${escapeHtml(m.ad_variant_id)}</code></td>
        <td><code>${escapeHtml(m.scope?.scope_id)}</code></td>
        <td>$${m.spend_usd}</td>
        <td>${m.qualifying_outcomes ?? "pending"}</td>
        <td>${m.primary?.value ?? "—"} (${escapeHtml(m.primary?.status)})</td>
        <td>${m.secondary?.value !== null && m.secondary?.value !== undefined ? m.secondary.value + "%" : escapeHtml(m.secondary?.status)}</td>
        <td><span class="pill ${pill}">${ok === true ? "YES" : ok === false ? "NO" : "PENDING"}</span></td>
      </tr>`;
    }
    html += `</tbody></table>`;
  }
  html += `</div>`;
  el("tab-plan").innerHTML = html;
}

function renderDiagnosticsTab() {}
function renderCreativesTab() {}
function renderTraceTab() {}

el("load-dataset-btn").onclick = async () => {
  try {
    setStatus("Loading dataset...");
    await api("/api/dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data_dir: el("data-dir-input").value }),
    });
    state.activeId = null;
    await loadRequests();
    setStatus("");
  } catch (err) {
    setStatus(err.message, true);
  }
};

init().catch((err) => setStatus(err.message, true));
