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
};

const els = {
  groqKey: document.getElementById("groqKey"),
  question: document.getElementById("question"),
  askBtn: document.getElementById("askBtn"),
  status: document.getElementById("status"),
  answer: document.getElementById("answer"),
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

function setAnswer(text, { streaming = false, empty = false } = {}) {
  els.answer.classList.toggle("streaming", streaming);
  if (empty) {
    els.answer.innerHTML = "";
    els.answer.dataset.empty = "Ask a question to stream a grounded answer.";
    return;
  }
  delete els.answer.dataset.empty;
  els.answer.innerHTML = renderMarkdown(text);
}

function clearCitations() {
  els.citationsPanel.hidden = true;
  els.citations.innerHTML = "";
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
  els.citations.innerHTML = items
    .map((c, i) => {
      const type = escapeHtml(friendlyType(c.entity_type));
      const title = escapeHtml(friendlyTitle(c));
      const snippet = escapeHtml((c.snippet || "").trim());
      const url = c.url ? escapeHtml(c.url) : "";
      const link = url
        ? `<a class="citation-link" href="${url}" target="_blank" rel="noopener noreferrer">Open on GitHub</a>`
        : `<span class="citation-muted">No public link</span>`;
      return `
        <article class="citation-card">
          <div class="citation-top">
            <span class="citation-index">${i + 1}</span>
            <span class="citation-type">${type}</span>
          </div>
          <h3 class="citation-title">${title}</h3>
          ${snippet ? `<p class="citation-snippet">${snippet}</p>` : ""}
          ${link}
        </article>
      `;
    })
    .join("");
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
  clearCitations();
  clearConfidence();
  els.tokensPanel.hidden = true;

  try {
    const headers = { "Content-Type": "application/json" };
    if (groqKey) {
      headers["X-Groq-Api-Key"] = groqKey;
    }

    const response = await fetch("/v1/ask/stream", {
      method: "POST",
      headers,
      body: JSON.stringify({ use_case: "github", query, session_id: SESSION_ID }),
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
          setAnswer(payload.answer || answer, { streaming: false });
          renderConfidence(payload.confidence);
          renderCitations(payload.citations || []);
          renderTokens(payload.tokens);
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

els.askBtn.addEventListener("click", ask);
els.question.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") ask();
});

setAnswer("", { empty: true });
clearCitations();
clearConfidence();
