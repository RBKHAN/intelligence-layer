const KEY_STORAGE = "il_groq_api_key";

const TYPE_LABELS = {
  Repository: "Repository",
  Path: "File",
  Commit: "Commit",
  PullRequest: "Pull request",
  WorkflowRun: "Workflow run",
  Job: "Job",
  Person: "Person",
  Team: "Team",
  Issue: "Issue",
  Organization: "Organization",
  Branch: "Branch",
  Workflow: "Workflow",
  Document: "Document",
  Entity: "Entity",
};

const els = {
  groqKey: document.getElementById("groqKey"),
  useCaseSelect: document.getElementById("useCaseSelect"),
  question: document.getElementById("question"),
  askBtn: document.getElementById("askBtn"),
  status: document.getElementById("status"),
  docFolderPath: document.getElementById("docFolderPath"),
  extractGraphCheckbox: document.getElementById("extractGraphCheckbox"),
  syncDocsBtn: document.getElementById("syncDocsBtn"),
  docSyncStatus: document.getElementById("docSyncStatus"),
  answer: document.getElementById("answer"),
  feedbackBar: document.getElementById("feedbackBar"),
  feedbackUpBtn: document.getElementById("feedbackUpBtn"),
  feedbackDownBtn: document.getElementById("feedbackDownBtn"),
  feedbackCorrectionRow: document.getElementById("feedbackCorrectionRow"),
  feedbackCorrectionInput: document.getElementById("feedbackCorrectionInput"),
  feedbackSubmitDownBtn: document.getElementById("feedbackSubmitDownBtn"),
  feedbackStatus: document.getElementById("feedbackStatus"),
  confidence: document.getElementById("confidence"),
  confidenceValue: document.getElementById("confidenceValue"),
  confidenceFill: document.getElementById("confidenceFill"),
  citationsPanel: document.getElementById("citationsPanel"),
  citations: document.getElementById("citations"),
  tokensPanel: document.getElementById("tokensPanel"),
  optContext: document.getElementById("optContext"),
  nativeContext: document.getElementById("nativeContext"),
  tokenSavings: document.getElementById("tokenSavings"),
  saved: document.getElementById("saved"),
  reduction: document.getElementById("reduction"),
};

if (window.marked) {
  marked.setOptions({
    gfm: true,
    breaks: true,
  });
}

els.groqKey.value = localStorage.getItem(KEY_STORAGE) || "";

els.groqKey.addEventListener("change", () => {
  localStorage.setItem(KEY_STORAGE, els.groqKey.value.trim());
});

function escapeHtml(text) {
  return String(text || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function cleanSnippetText(raw) {
  return String(raw || "")
    .replace(/<[^>]+>/g, " ")
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function renderMarkdown(text) {
  if (!text) return "";
  if (window.marked) {
    return marked.parse(text);
  }
  return `<p>${escapeHtml(text).replaceAll("\n", "<br>")}</p>`;
}

function friendlyTitle(citation) {
  if (citation.title && citation.title.trim()) return citation.title.trim();
  const id = citation.entity_id || "";
  if (citation.entity_type === "Path" && id.includes(":")) {
    return id.split(":").slice(1).join(":");
  }
  if (citation.entity_type === "Document" && id.startsWith("doc:")) {
    return id.slice(4);
  }
  if (citation.entity_type === "Commit" && id.length >= 7) {
    return id.slice(0, 7);
  }
  return id || "Source";
}

function friendlyType(entityType) {
  return TYPE_LABELS[entityType] || entityType || "Source";
}

function setStatus(text) {
  els.status.textContent = text || "";
}

function setDocSyncStatus(text, state = "") {
  if (!els.docSyncStatus) return;
  els.docSyncStatus.textContent = text || "";
  if (state) {
    els.docSyncStatus.dataset.state = state;
  } else {
    delete els.docSyncStatus.dataset.state;
  }
}

let lastResponseMeta = null;

function setFeedbackStatus(text, state = "") {
  if (!els.feedbackStatus) return;
  els.feedbackStatus.textContent = text || "";
  if (state) {
    els.feedbackStatus.dataset.state = state;
  } else {
    delete els.feedbackStatus.dataset.state;
  }
}

function setFeedbackButtonsDisabled(disabled) {
  if (els.feedbackUpBtn) els.feedbackUpBtn.disabled = disabled;
  if (els.feedbackDownBtn) els.feedbackDownBtn.disabled = disabled;
  if (els.feedbackSubmitDownBtn) els.feedbackSubmitDownBtn.disabled = disabled;
}

function resetFeedbackUI() {
  lastResponseMeta = null;
  if (els.feedbackBar) els.feedbackBar.hidden = true;
  if (els.feedbackCorrectionRow) els.feedbackCorrectionRow.hidden = true;
  if (els.feedbackCorrectionInput) els.feedbackCorrectionInput.value = "";
  if (els.feedbackUpBtn) els.feedbackUpBtn.classList.remove("is-active");
  if (els.feedbackDownBtn) els.feedbackDownBtn.classList.remove("is-active");
  setFeedbackButtonsDisabled(false);
  setFeedbackStatus("");
}

function showFeedbackBar(meta) {
  if (!els.feedbackBar || !meta || !String(meta.answer || "").trim()) return;
  lastResponseMeta = meta;
  els.feedbackBar.hidden = false;
  if (els.feedbackCorrectionRow) els.feedbackCorrectionRow.hidden = true;
  if (els.feedbackCorrectionInput) els.feedbackCorrectionInput.value = "";
  if (els.feedbackUpBtn) els.feedbackUpBtn.classList.remove("is-active");
  if (els.feedbackDownBtn) els.feedbackDownBtn.classList.remove("is-active");
  setFeedbackButtonsDisabled(false);
  setFeedbackStatus("");
}

function setAnswer(text, { streaming = false, empty = false } = {}) {
  els.answer.classList.toggle("streaming", streaming);
  if (empty) {
    els.answer.replaceChildren();
    els.answer.dataset.empty = "Ask a question to stream a grounded answer.";
    return;
  }
  delete els.answer.dataset.empty;
  const parsed = new DOMParser().parseFromString(renderMarkdown(text), "text/html");
  els.answer.replaceChildren(...Array.from(parsed.body.childNodes));
}

function clearCitations() {
  els.citationsPanel.hidden = true;
  els.citations.replaceChildren();
}

function clearConfidence() {
  els.confidence.hidden = true;
  els.confidence.removeAttribute("data-level");
  els.confidenceValue.textContent = "—";
  els.confidenceFill.style.width = "0%";
}

function confidenceLevel(score) {
  if (score >= 0.75) return "high";
  if (score >= 0.45) return "medium";
  return "low";
}

function confidenceLabel(score) {
  const level = confidenceLevel(score);
  const pct = Math.round(score * 100);
  if (level === "high") return `High · ${pct}%`;
  if (level === "medium") return `Medium · ${pct}%`;
  return `Low · ${pct}%`;
}

function renderConfidence(score) {
  if (score == null || Number.isNaN(Number(score))) {
    clearConfidence();
    return;
  }
  const value = Math.max(0, Math.min(1, Number(score)));
  const level = confidenceLevel(value);
  els.confidence.hidden = false;
  els.confidence.dataset.level = level;
  els.confidenceValue.textContent = confidenceLabel(value);
  els.confidenceFill.style.width = `${Math.round(value * 100)}%`;
}

function renderCitations(citations) {
  if (!citations || !citations.length) {
    clearCitations();
    return;
  }

  // De-dupe by url+title for a cleaner UI
  const seen = new Set();
  const items = [];
  for (const c of citations) {
    const key = `${c.url || ""}|${c.title || ""}|${c.entity_id || ""}`;
    if (seen.has(key)) continue;
    seen.add(key);
    items.push(c);
  }

  els.citationsPanel.hidden = false;
  const fragment = document.createDocumentFragment();
  items.forEach((c, i) => {
    const card = document.createElement("article");
    card.className = "citation-card";

    const top = document.createElement("div");
    top.className = "citation-top";

    const idxSpan = document.createElement("span");
    idxSpan.className = "citation-index";
    idxSpan.textContent = String(i + 1);

    const typeSpan = document.createElement("span");
    typeSpan.className = "citation-type";
    typeSpan.textContent = friendlyType(c.entity_type);

    top.append(idxSpan, typeSpan);
    card.appendChild(top);

    const heading = document.createElement("h3");
    heading.className = "citation-title";
    heading.textContent = friendlyTitle(c);
    card.appendChild(heading);

    const snippet = cleanSnippetText(c.snippet);
    if (snippet) {
      const snippetEl = document.createElement("p");
      snippetEl.className = "citation-snippet";
      snippetEl.textContent = snippet;
      card.appendChild(snippetEl);
    }

    const url = (c.url || "").trim();
    if (url && /^https?:\/\//i.test(url)) {
      const anchor = document.createElement("a");
      anchor.className = "citation-link";
      anchor.href = url;
      anchor.target = "_blank";
      anchor.rel = "noopener noreferrer";
      anchor.textContent = "Open on GitHub";
      card.appendChild(anchor);
    } else {
      const muted = document.createElement("span");
      muted.className = "citation-muted";
      muted.textContent =
        c.entity_type === "Document" ? "Local document" : "No public link";
      card.appendChild(muted);
    }

    fragment.appendChild(card);
  });
  els.citations.replaceChildren(fragment);
}

function renderTokens(tokens) {
  if (!tokens) {
    els.tokensPanel.hidden = true;
    return;
  }
  const opt = tokens.optimization || {};
  const optimized = opt.optimized_context_tokens ?? tokens.context_tokens ?? 0;
  const naive = opt.naive_context_tokens ?? 0;
  const saved = opt.tokens_saved ?? Math.max(0, naive - optimized);

  els.tokensPanel.hidden = false;
  els.optContext.textContent = optimized;
  els.nativeContext.textContent = naive;

  if (saved > 0 || (opt.reduction_pct != null && opt.reduction_pct > 0)) {
    els.tokenSavings.hidden = false;
    els.saved.textContent = saved;
    els.reduction.textContent =
      opt.reduction_pct != null ? `${opt.reduction_pct}%` : "—";
  } else {
    els.tokenSavings.hidden = true;
  }
}

const SESSION_ID =
  sessionStorage.getItem("il_session_id") ||
  (() => {
    const id = crypto.randomUUID ? crypto.randomUUID() : `sess_${Date.now()}`;
    sessionStorage.setItem("il_session_id", id);
    return id;
  })();

async function ask() {
  const query = els.question.value.trim();
  const groqKey = els.groqKey.value.trim();
  if (!query) {
    setStatus("Enter a question.");
    return;
  }

  if (groqKey) {
    localStorage.setItem(KEY_STORAGE, groqKey);
  } else {
    localStorage.removeItem(KEY_STORAGE);
  }

  els.askBtn.disabled = true;
  setStatus("Retrieving…");
  setAnswer("", { streaming: true });
  resetFeedbackUI();
  clearCitations();
  clearConfidence();
  els.tokensPanel.hidden = true;

  try {
    const headers = { "Content-Type": "application/json" };
    if (groqKey) {
      headers["X-Groq-Api-Key"] = groqKey;
    }

    const useCase = (els.useCaseSelect?.value || "auto").trim();
    const response = await fetch("/v1/ask/stream", {
      method: "POST",
      headers,
      body: JSON.stringify({ use_case: useCase, query, session_id: SESSION_ID }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Request failed (${response.status})`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let answer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const chunks = buffer.split("\n\n");
      buffer = chunks.pop() || "";

      for (const chunk of chunks) {
        const line = chunk
          .split("\n")
          .map((l) => l.trim())
          .find((l) => l.startsWith("data:"));
        if (!line) continue;
        const payload = JSON.parse(line.slice(5).trim());

        if (payload.type === "token") {
          answer += payload.text || "";
          setAnswer(answer, { streaming: true });
          setStatus("Streaming answer…");
        } else if (payload.type === "error") {
          throw new Error(payload.detail || "Stream error");
        } else if (payload.type === "done") {
          const finalAnswer = payload.answer || answer;
          setAnswer(finalAnswer, { streaming: false });
          renderConfidence(payload.confidence);
          renderCitations(payload.citations || []);
          renderTokens(payload.tokens);
          showFeedbackBar({
            query,
            answer: finalAnswer,
            use_case: useCase,
            route: payload.route_mode || null,
            tenant_id: "default",
            user_id: "default",
          });
          const n = (payload.citations || []).length;
          const parts = ["Done"];
          if (n) parts.push(`${n} source${n === 1 ? "" : "s"}`);
          if (payload.route_mode) parts.push(payload.route_mode);
          if (payload.model_used) parts.push(payload.model_used);
          setStatus(parts.join(" · "));
        }
      }
    }
  } catch (err) {
    setAnswer(
      `## Something went wrong\n\n- **Why:** ${String(err.message || err)}\n- **Try next:** Check your server .env GROQ_API_KEY (or paste a key above) and try again.`,
      { streaming: false }
    );
    clearCitations();
    clearConfidence();
    setStatus("Failed");
  } finally {
    els.askBtn.disabled = false;
    els.answer.classList.remove("streaming");
  }
}

async function syncDocuments() {
  if (!els.docFolderPath || !els.syncDocsBtn) return;
  const folderPath = els.docFolderPath.value.trim();
  if (!folderPath) {
    setDocSyncStatus("Enter a folder path to sync.", "error");
    els.docFolderPath.focus();
    return;
  }

  const extractGraph = Boolean(els.extractGraphCheckbox?.checked);
  const originalLabel = els.syncDocsBtn.textContent;
  els.syncDocsBtn.disabled = true;
  els.syncDocsBtn.textContent = "Syncing...";
  setDocSyncStatus("Syncing folder…");

  try {
    const response = await fetch("/v1/sync/documents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        folder_path: folderPath,
        extract_graph: extractGraph,
      }),
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail =
        typeof data.detail === "string"
          ? data.detail
          : `Sync failed (${response.status})`;
      setDocSyncStatus(detail, "error");
      return;
    }

    const files = data.files_processed ?? data.files_loaded ?? 0;
    const skipped = data.files_skipped ?? 0;
    const nodes = data.nodes_written ?? data.nodes_upserted ?? 0;
    const edges = data.edges_written ?? data.edges_upserted ?? 0;
    const chunks = data.chunks_upserted ?? 0;
    const skippedNote = skipped ? ` (${skipped} skipped)` : "";
    setDocSyncStatus(
      `Synced ${files} file${files === 1 ? "" : "s"}${skippedNote} · ${nodes} nodes · ${edges} edges · ${chunks} chunks`,
      "ok"
    );
  } catch (err) {
    setDocSyncStatus(String(err.message || err), "error");
  } finally {
    els.syncDocsBtn.disabled = false;
    els.syncDocsBtn.textContent = originalLabel;
  }
}

async function submitFeedback(rating, correction = null) {
  if (!lastResponseMeta) return;
  setFeedbackButtonsDisabled(true);
  setFeedbackStatus("Saving feedback…");

  try {
    const response = await fetch("/v1/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: lastResponseMeta.query,
        answer: lastResponseMeta.answer,
        rating,
        correction,
        use_case: lastResponseMeta.use_case,
        route: lastResponseMeta.route,
        tenant_id: lastResponseMeta.tenant_id || "default",
        user_id: lastResponseMeta.user_id || "default",
      }),
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail =
        typeof data.detail === "string"
          ? data.detail
          : `Feedback failed (${response.status})`;
      setFeedbackStatus(detail, "error");
      setFeedbackButtonsDisabled(false);
      return;
    }

    if (els.feedbackCorrectionRow) els.feedbackCorrectionRow.hidden = true;
    if (rating === "up") {
      if (els.feedbackUpBtn) els.feedbackUpBtn.classList.add("is-active");
      if (els.feedbackDownBtn) els.feedbackDownBtn.classList.remove("is-active");
      setFeedbackStatus("Thanks — feedback saved.", "ok");
    } else {
      if (els.feedbackDownBtn) els.feedbackDownBtn.classList.add("is-active");
      if (els.feedbackUpBtn) els.feedbackUpBtn.classList.remove("is-active");
      const parts = ["Feedback saved"];
      if (data.cache_invalidated) parts.push("Cache cleared");
      if (data.memory_saved) parts.push("Correction saved to memory");
      setFeedbackStatus(parts.join(" · "), "ok");
    }
  } catch (err) {
    setFeedbackStatus(String(err.message || err), "error");
    setFeedbackButtonsDisabled(false);
  }
}

els.askBtn.addEventListener("click", ask);
els.question.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") ask();
});
if (els.syncDocsBtn) {
  els.syncDocsBtn.addEventListener("click", syncDocuments);
}
if (els.docFolderPath) {
  els.docFolderPath.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      syncDocuments();
    }
  });
}
if (els.feedbackUpBtn) {
  els.feedbackUpBtn.addEventListener("click", () => {
    submitFeedback("up", null);
  });
}
if (els.feedbackDownBtn) {
  els.feedbackDownBtn.addEventListener("click", () => {
    if (!lastResponseMeta) return;
    if (els.feedbackCorrectionRow) els.feedbackCorrectionRow.hidden = false;
    els.feedbackDownBtn.classList.add("is-active");
    if (els.feedbackCorrectionInput) els.feedbackCorrectionInput.focus();
  });
}
if (els.feedbackSubmitDownBtn) {
  els.feedbackSubmitDownBtn.addEventListener("click", () => {
    const correction = (els.feedbackCorrectionInput?.value || "").trim() || null;
    submitFeedback("down", correction);
  });
}
if (els.feedbackCorrectionInput) {
  els.feedbackCorrectionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const correction = els.feedbackCorrectionInput.value.trim() || null;
      submitFeedback("down", correction);
    }
  });
}

setAnswer("", { empty: true });
resetFeedbackUI();
clearCitations();
clearConfidence();
