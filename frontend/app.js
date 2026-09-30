(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const els = {
    status: $("#status"),
    fileInput: $("#file-input"),
    dropzone: $("#dropzone"),
    progress: $("#upload-progress"),
    list: $("#doc-list"),
    empty: $("#doc-empty"),
    title: $("#chat-title"),
    messages: $("#messages"),
    form: $("#ask-form"),
    question: $("#question"),
    send: $("#send"),
    template: $("#doc-item"),
  };

  const state = { docs: [], activeId: null, histories: {}, busy: false };

  // ---------------------------------------------------------------- helpers
  async function api(path, options = {}) {
    const res = await fetch(path, options);
    let body = null;
    try { body = await res.json(); } catch { /* empty body */ }
    if (!res.ok) {
      const detail = body && body.detail;
      const message = typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join(", ") : `Request failed (${res.status})`;
      throw new Error(message);
    }
    return body;
  }

  const time = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

  function fmtSize(chars) {
    return chars > 1000 ? `${(chars / 1000).toFixed(1)}k chars` : `${chars} chars`;
  }

  function fmtDate(iso) {
    const d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleDateString([], { month: "short", day: "numeric", year: "numeric" });
  }

  // ---------------------------------------------------------------- status
  async function checkHealth() {
    try {
      const h = await api("/health");
      els.status.className = "status " + (h.ai_configured ? "ok" : "warn");
      els.status.title = h.ai_configured ? "Connected" : "Server is running but OPENAI_API_KEY is missing";
    } catch {
      els.status.className = "status err";
      els.status.title = "Server unreachable";
    }
  }

  // ---------------------------------------------------------------- documents
  function renderDocs() {
    els.list.innerHTML = "";
    els.empty.hidden = state.docs.length > 0;
    for (const doc of state.docs) {
      const node = els.template.content.firstElementChild.cloneNode(true);
      node.dataset.id = doc.document_id;
      node.querySelector(".doc-name").textContent = doc.filename;
      node.querySelector(".doc-name").title = doc.filename;
      node.querySelector(".doc-info").textContent = `${doc.pages} page${doc.pages === 1 ? "" : "s"} · ${fmtSize(doc.characters)} · ${fmtDate(doc.uploaded_at)}`;
      node.classList.toggle("active", doc.document_id === state.activeId);
      node.addEventListener("click", () => selectDoc(doc.document_id));
      node.querySelector(".delete").addEventListener("click", (e) => {
        e.stopPropagation();
        deleteDoc(doc);
      });
      els.list.appendChild(node);
    }
  }

  async function loadDocs() {
    try {
      state.docs = await api("/documents");
    } catch {
      state.docs = [];
    }
    if (state.activeId && !state.docs.some((d) => d.document_id === state.activeId)) state.activeId = null;
    renderDocs();
  }

  function selectDoc(id) {
    state.activeId = id;
    const doc = state.docs.find((d) => d.document_id === id);
    els.title.textContent = doc ? `Chat: ${doc.filename}` : "Select or upload a document";
    els.question.disabled = !doc;
    els.send.disabled = !doc;
    renderDocs();
    renderMessages();
    if (doc) els.question.focus();
  }

  async function deleteDoc(doc) {
    if (!confirm(`Delete "${doc.filename}"?`)) return;
    try {
      await api(`/documents/${encodeURIComponent(doc.document_id)}`, { method: "DELETE" });
      delete state.histories[doc.document_id];
      if (state.activeId === doc.document_id) selectDoc(null);
      await loadDocs();
    } catch (err) {
      alert(err.message);
    }
  }

  async function upload(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      alert("Only PDF files are supported.");
      return;
    }
    const data = new FormData();
    data.append("file", file);
    els.progress.hidden = false;
    try {
      const doc = await api("/upload", { method: "POST", body: data });
      await loadDocs();
      state.histories[doc.document_id] = [{ role: "system", text: `"${doc.filename}" is ready — ${doc.pages} pages indexed. Ask anything about it.` }];
      selectDoc(doc.document_id);
    } catch (err) {
      alert(`Upload failed: ${err.message}`);
    } finally {
      els.progress.hidden = true;
      els.fileInput.value = "";
    }
  }

  // ---------------------------------------------------------------- chat
  function messageNode(entry) {
    const div = document.createElement("div");
    div.className = `msg ${entry.role}${entry.error ? " error" : ""}${entry.pending ? " typing" : ""}`;
    div.textContent = entry.text;
    if (entry.sources && entry.sources.length) {
      const details = document.createElement("details");
      details.className = "sources";
      const summary = document.createElement("summary");
      summary.textContent = `Source excerpts (${entry.sources.length})`;
      details.appendChild(summary);
      for (const s of entry.sources) {
        const src = document.createElement("div");
        src.className = "source";
        const head = document.createElement("b");
        head.textContent = `[${s.ref}] page ${s.page}`;
        src.appendChild(head);
        src.appendChild(document.createTextNode(` — ${s.excerpt}`));
        details.appendChild(src);
      }
      div.appendChild(details);
    }
    if (entry.time) {
      const t = document.createElement("span");
      t.className = "time";
      t.textContent = entry.time;
      div.appendChild(t);
    }
    return div;
  }

  function renderMessages() {
    els.messages.innerHTML = "";
    const history = state.histories[state.activeId] || [];
    if (!state.activeId) {
      els.messages.appendChild(messageNode({ role: "system", text: "Upload a PDF or pick one from the list to start." }));
      return;
    }
    history.forEach((m) => els.messages.appendChild(messageNode(m)));
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  async function ask(question) {
    const id = state.activeId;
    const history = (state.histories[id] = state.histories[id] || []);
    history.push({ role: "user", text: question, time: time() });
    const pending = { role: "bot", text: "Thinking", pending: true };
    history.push(pending);
    renderMessages();

    state.busy = true;
    els.send.disabled = true;
    try {
      const res = await api("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ document_id: id, question }),
      });
      Object.assign(pending, { text: res.answer, sources: res.sources, pending: false, time: time() });
    } catch (err) {
      Object.assign(pending, { text: err.message, error: true, pending: false, time: time() });
    } finally {
      state.busy = false;
      els.send.disabled = !state.activeId;
      if (state.activeId === id) renderMessages();
    }
  }

  // ---------------------------------------------------------------- events
  els.fileInput.addEventListener("change", () => upload(els.fileInput.files[0]));
  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") els.fileInput.click(); });
  ["dragenter", "dragover"].forEach((ev) =>
    els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) =>
    els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.remove("over"); }));
  els.dropzone.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));

  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = els.question.value.trim();
    if (!q || !state.activeId || state.busy) return;
    els.question.value = "";
    ask(q);
  });

  checkHealth();
  loadDocs().then(() => {
    if (state.docs.length) selectDoc(state.docs[0].document_id);
    else renderMessages();
  });
})();
