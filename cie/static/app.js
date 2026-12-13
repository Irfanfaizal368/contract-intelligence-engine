const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const textCache = new Map();
const EXAMPLES = [
  "Which law governs this contract?",
  "Can either party terminate for convenience? How much notice is required?",
  "Is there a cap on liability?",
  "Does the agreement auto-renew?",
  "Are there exclusivity or non-compete obligations?",
];

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (res.status === 204) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body?.error?.message || `Request failed (${res.status})`);
  return body;
}

async function refreshHealth() {
  try {
    const h = await api("/health");
    $("#status").textContent = `${h.documents} contract(s) · ${h.chunks} clauses · answers: ${h.llm} · dense: ${h.dense_retrieval ? "on" : "off"} · rerank: ${h.reranker ? "on" : "off"}`;
  } catch { $("#status").textContent = "server unreachable"; }
}

async function refreshDocs() {
  const docs = await api("/documents");
  $("#docs").innerHTML = docs.length ? docs.map((d) => `
    <li><input type="checkbox" class="doc-check" value="${d.id}" aria-label="Use ${esc(d.filename)}">
      <span class="name">${esc(d.filename)}<span class="sub">${d.page_count} page(s) · ${d.chunk_count} clauses${d.warnings.length ? " · ⚠ " + esc(d.warnings.join(" ")) : ""}</span></span>
      <button title="Delete" data-del="${d.id}">×</button></li>`).join("") : '<li class="hint">No contracts yet. Upload one to start.</li>';
  refreshHealth();
}

$("#docs").addEventListener("click", async (e) => {
  const id = e.target.dataset?.del;
  if (!id || !confirm("Delete this contract and its index?")) return;
  await api(`/documents/${id}`, { method: "DELETE" });
  textCache.delete(id);
  refreshDocs();
});

$("#file").addEventListener("change", async (e) => {
  const msg = $("#upload-msg");
  for (const file of e.target.files) {
    msg.className = "msg"; msg.textContent = `Indexing ${file.name}...`;
    const fd = new FormData(); fd.append("file", file);
    try {
      const d = await api("/documents", { method: "POST", body: fd });
      msg.textContent = d.duplicate ? `${file.name} was already uploaded.` : `Indexed ${file.name}: ${d.chunk_count} clauses.`;
    } catch (err) { msg.className = "msg err"; msg.textContent = `${file.name}: ${err.message}`; }
  }
  e.target.value = "";
  refreshDocs();
});

$("#examples").innerHTML = EXAMPLES.map((q) => `<button type="button">${esc(q)}</button>`).join("");
$("#examples").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") { $("#question").value = e.target.textContent; $("#ask-form").requestSubmit(); } });

$("#ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("#question").value.trim();
  if (question.length < 3) return;
  const ids = [...document.querySelectorAll(".doc-check:checked")].map((c) => c.value);
  const btn = $("#ask-btn"); btn.disabled = true; btn.textContent = "Thinking...";
  $("#result").hidden = false;
  $("#answer").className = "answer"; $("#answer").textContent = ""; $("#citations").innerHTML = ""; $("#warnings").innerHTML = ""; $("#answer-meta").textContent = "";
  try {
    const r = await api("/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, document_ids: ids.length ? ids : null }) });
    render(r);
  } catch (err) {
    $("#answer").innerHTML = `<div class="error">${esc(err.message)}</div>`;
  } finally { btn.disabled = false; btn.textContent = "Ask"; }
});

function render(r) {
  const t = r.timings_ms || {};
  const cost = r.usage?.cost_usd != null ? ` · $${r.usage.cost_usd.toFixed(5)}` : "";
  $("#answer-meta").textContent = `${r.mode}${r.degraded ? " (fallback)" : ""} · ${Math.round(t.total_ms || 0)} ms${cost}`;
  $("#warnings").innerHTML = (r.warnings || []).map((w) => `<div class="warning">${esc(w)}</div>`).join("");
  $("#answer").className = r.found ? "answer" : "answer notfound";
  $("#answer").textContent = r.answer;
  $("#citations").innerHTML = r.citations.length ? r.citations.map((c, i) => `
    <li><div class="cite" data-i="${i}">“${esc(c.quote)}”<br><span class="loc">[${c.source_id}] ${esc(c.filename)} · ${esc(c.section)} · p.${c.page_start}${c.page_end !== c.page_start ? "-" + c.page_end : ""}</span><span class="badge">verified</span></div></li>`).join("") : '<li class="hint">No citations.</li>';
  $("#source-count").textContent = r.sources.length;
  $("#sources").innerHTML = r.sources.map((s, i) => `
    <li><div class="src" data-s="${i}"><span class="loc">[${s.source_id}] ${esc(s.filename)} · ${esc(s.section)} · score ${s.score}</span><span class="txt">${esc(s.text)}</span></div></li>`).join("");
  $("#citations").onclick = (e) => { const el = e.target.closest(".cite"); if (el) { const c = r.citations[+el.dataset.i]; show(c.document_id, c.filename, c.start, c.end, "mark"); } };
  $("#sources").onclick = (e) => { const el = e.target.closest(".src"); if (el) { const s = r.sources[+el.dataset.s]; show(s.document_id, s.filename, s.start, s.end, "chunk"); } };
  if (r.citations[0]) show(r.citations[0].document_id, r.citations[0].filename, r.citations[0].start, r.citations[0].end, "mark");
}

async function show(docId, filename, start, end, cls) {
  if (!textCache.has(docId)) textCache.set(docId, (await api(`/documents/${docId}?include_text=true`)).text);
  const text = textCache.get(docId);
  $("#viewer-title").textContent = filename;
  $("#viewer").innerHTML = `${esc(text.slice(0, start))}<mark class="${cls === "chunk" ? "chunk" : ""}" id="hl">${esc(text.slice(start, end))}</mark>${esc(text.slice(end))}`;
  $("#hl").scrollIntoView({ block: "center", behavior: "smooth" });
}

refreshDocs();
