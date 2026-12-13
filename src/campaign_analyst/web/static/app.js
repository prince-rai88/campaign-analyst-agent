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

function renderDiagnosticsTab(ctx, res, isAgent) {
  const diags = ctx.underperforming_diagnostics || [];
  const abs = isAgent ? res.recommendation.comparisons || [] : ctx.ab_comparisons || [];

  let html = `<div class="card"><h3>Underperforming &amp; Blocked Deliveries</h3>`;
  if (!diags.length) {
    html += `<p class="muted">No underperforming or blocked deliveries detected.</p>`;
  } else {
    html += `<table><thead><tr><th>Delivery</th><th>Ad</th><th>Scope</th><th>Reasons</th></tr></thead><tbody>`;
    for (const d of diags) {
      html += `<tr><td><code>${escapeHtml(d.delivery_id)}</code></td><td><code>${escapeHtml(d.ad_id)}</code></td><td><code>${escapeHtml(d.scope_id)}</code></td><td>${d.reasons.map(escapeHtml).join("; ")}</td></tr>`;
    }
    html += `</tbody></table>`;
  }
  html += `</div>`;

  html += `<div class="card"><h3>Active Ad Limits</h3>`;
  const lims = ctx.scopes.flatMap((s) => (s.active_ad_limits || []).map((l) => ({ ...l, scope_id: s.scope_id })));
  if (!lims.length) {
    html += `<p class="muted">No active ad limits before ${escapeHtml(ctx.request.as_of)}.</p>`;
  } else {
    html += `<table><thead><tr><th>Limit ID</th><th>Ad</th><th>Scope</th><th>Cap</th><th>Reason</th></tr></thead><tbody>`;
    for (const l of lims) {
      html += `<tr><td><code>${escapeHtml(l.limit_id)}</code></td><td><code>${escapeHtml(l.ad_id)}</code></td><td><code>${escapeHtml(l.scope_id)}</code></td><td>$${l.max_spend_usd ?? "∞"}</td><td>${escapeHtml(l.reason)}</td></tr>`;
    }
    html += `</tbody></table>`;
  }
  html += `</div>`;

  html += `<div class="card"><h3>A/B Experiments</h3><pre class="muted" style="white-space:pre-wrap;font-size:12px;">${escapeHtml(JSON.stringify(abs, null, 2))}</pre></div>`;
  el("tab-diagnostics").innerHTML = html;
}

function renderCreativesTab(ctx, res, isAgent) {
  const seen = new Map();
  for (const sc of ctx.scopes || []) {
    for (const dl of sc.deliveries || []) {
      if (!seen.has(dl.ad_id)) seen.set(dl.ad_id, dl);
    }
  }
  const recs = isAgent ? res.recommendation.creative_recommendations || [] : [];

  let html = "";
  if (recs.length) {
    html += `<div class="card"><h3>AI Creative Recommendations</h3><ul>`;
    for (const r of recs) {
      html += `<li><strong>${escapeHtml(r.ad_variant_id || "Creative")}</strong> (${escapeHtml(r.element)}): ${escapeHtml(r.proposed_change)}</li>`;
    }
    html += `</ul></div>`;
  }

  html += `<div class="card"><h3>Ad Creative Assets</h3><div class="creative-grid">`;
  for (const dl of seen.values()) {
    const mediaHtml = (dl.media_urls || [])
      .map((u) => (u.endsWith(".mp4") ? `<video src="${escapeHtml(u)}" controls style="width:100%;max-height:150px;"></video>` : `<img src="${escapeHtml(u)}" alt="${escapeHtml(dl.ad_id)}" />`))
      .join("");
    html += `
      <div class="creative-card">
        ${mediaHtml || `<div class="muted" style="padding:20px 0;font-size:12px;">Text-only ad</div>`}
        <div><strong>${escapeHtml(dl.ad_id)}</strong> · <span class="pill pill-muted">${escapeHtml(dl.cta || "No CTA")}</span></div>
        <p class="muted" style="font-size:12px;margin:6px 0 0;">${escapeHtml(dl.ad_copy || "")}</p>
      </div>`;
  }
  html += `</div></div>`;
  el("tab-creatives").innerHTML = html;
}

function renderTraceTab(res, isAgent) {
  if (!isAgent) {
    el("tab-trace").innerHTML = `<div class="card"><p class="muted">Click <strong>Run AI Analyst</strong> to execute tool calls, VLM creative inspection, and evidence validation.</p></div>`;
    return;
  }
  const tr = res.trace || {};
  const val = res.validation || {};
  let html = `
    <div class="card">
      <h3>Validation Audit (${escapeHtml(val.verdict || "—")})</h3>
      <p class="muted">Handled by: <code>${escapeHtml(tr.handled_by_provider)}:${escapeHtml(tr.handled_by_model)}</code> · Wall time: ${tr.wall_s ?? "—"}s · Tool calls: ${tr.tool_calls_count ?? 0}</p>
      ${(val.evidence_issues || []).concat(val.reasoning_issues || [], val.decision_issues || []).map((i) => `<div class="pill pill-amber">${escapeHtml(i)}</div>`).join(" ") || `<span class="pill pill-green">All evidence, cutoff, and budget checks passed</span>`}
    </div>
    <div class="card"><h3>Execution Turns</h3>`;

  for (const t of tr.turns || []) {
    const tcs = (t.tool_calls || []).map((c) => `<code>${escapeHtml(c.name)}(${escapeHtml(JSON.stringify(c.arguments))})</code>`).join("<br>");
    html += `
      <div class="trace-turn">
        <div><strong>Turn ${t.turn}</strong> · <code>${escapeHtml(t.provider)}:${escapeHtml(t.model)}</code> · ${t.wall_s}s · ${t.tokens?.prompt || 0}+${t.tokens?.output || 0} tok</div>
        ${tcs ? `<div style="margin-top:6px;font-size:12px;">${tcs}</div>` : `<div class="muted" style="margin-top:6px;font-size:12px;">Final JSON response emitted</div>`}
      </div>`;
  }
  html += `</div>`;
  el("tab-trace").innerHTML = html;
}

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

el("probe-btn").onclick = async () => {
  try {
    el("probe-btn").disabled = true;
    el("probe-results").innerHTML = `<span class="muted">Probing configured API endpoints...</span>`;
    const data = await api("/api/providers/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider_chain: el("chain-input").value }),
    });
    el("probe-results").innerHTML = (data.providers || [])
      .map((p) => `<div class="probe-row"><span><code>${escapeHtml(p.provider)}:${escapeHtml(p.model)}</code></span><span class="${p.ready ? "accent-green" : "muted"}">${escapeHtml(p.reason)}</span></div>`)
      .join("");
  } catch (err) {
    el("probe-results").innerHTML = `<span class="pill pill-red">${escapeHtml(err.message)}</span>`;
  } finally {
    el("probe-btn").disabled = false;
  }
};

el("preview-btn").onclick = async () => {
  if (!state.activeId) return;
  try {
    setStatus("");
    state.result = await api(`/api/preview?request_id=${encodeURIComponent(state.activeId)}`);
    render();
  } catch (err) {
    setStatus(err.message, true);
  }
};

el("analyze-btn").onclick = async () => {
  if (!state.activeId) return;
  try {
    el("analyze-btn").disabled = true;
    setStatus("Running multi-turn AI Campaign Analyst...");
    state.result = await api("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ request_id: state.activeId, provider_chain: el("chain-input").value }),
    });
    await loadRequests();
    render();
    setStatus("");
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    el("analyze-btn").disabled = false;
  }
};

document.querySelectorAll(".tab").forEach((tab) => {
  tab.onclick = () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    tab.classList.add("active");
    el(`tab-${tab.dataset.tab}`).classList.add("active");
  };
});

init().catch((err) => setStatus(err.message, true));
