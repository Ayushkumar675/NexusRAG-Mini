(() => {
  "use strict";

  const STOPWORDS = new Set([
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "the", "a", "an",
    "and", "or", "of", "to", "in", "on", "for", "with", "by", "from", "as",
    "at", "under", "about", "does", "do", "did", "can", "could", "should",
    "would", "may", "might", "that", "this", "these", "those", "any", "all",
  ]);

  const PIPE_EXPLANATIONS = {
    pdfs: "Source regulatory PDFs from SEBI and RBI (circulars, master circulars, and master directions). Each file is hashed and catalogued in manifest.jsonl with issuer and year.",
    chunk: "PyMuPDF extracts text page by page, strips repeated headers/footers, detects section headings, and builds ~220-word chunks with section paths and page ranges.",
    dense: "NVIDIA NIM embeds each chunk into a dense semantic vector. Similar meaning lands close together in vector space even when exact words differ.",
    sparse: "FastEmbed (Qdrant/bm25) creates a sparse keyword vector weighted by inverse document frequency (IDF). Exact circular numbers and technical terms stand out.",
    qdrant: "A single isolated Qdrant collection (nexusdemo_chunks) stores both named vectors ('dense' and 'sparse') per chunk, plus issuer and year metadata indexes.",
    base_a: "Baseline A (Dense-only) runs cosine nearest-neighbour search on the dense vector and returns the top-5 passages.",
    base_b: "Baseline B (Hybrid) takes the top-20 from Dense and top-20 from BM25, then merges their rankings with Reciprocal Rank Fusion (k=60) to pick the top-5.",
    llm: "NVIDIA NIM (nemotron-3.5-super-vl-120b-a12b) receives the identical system prompt and top-5 passages from A or B, and must cite [E1]..[E5] or abstain.",
  };

  const state = {
    health: null,
    corpusDocs: [],
    corpusSort: { key: "title", asc: true },
    presets: [],
    activeGold: null,
    activeQid: null,
    lastCompare: null,
    latestBench: null,
    charts: { overall: null, category: null, latency: null },
    eventSource: null,
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showBanner(msg) {
    const el = $("global-banner");
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function hideBanner() {
    $("global-banner").classList.add("hidden");
  }

  async function apiJson(url, opts = {}) {
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg = data.error ? `${data.error}${data.hint ? " — " + data.hint : ""}` : `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data;
  }

  // Tabs
  function switchTab(tabName) {
    document.querySelectorAll(".tab").forEach((b) => {
      const active = b.dataset.tab === tabName;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
  }

  // Modal
  function openModal(title, meta, bodyText, copyText = null) {
    $("modal-title").textContent = title;
    $("modal-meta").textContent = meta || "";
    $("modal-body").textContent = bodyText || "";
    const copyBtn = $("modal-copy");
    if (copyText) {
      copyBtn.classList.remove("hidden");
      copyBtn.onclick = async () => {
        await navigator.clipboard.writeText(copyText);
        copyBtn.textContent = "Copied!";
        setTimeout(() => (copyBtn.textContent = "Copy citation"), 1500);
      };
    } else {
      copyBtn.classList.add("hidden");
    }
    $("modal-backdrop").classList.remove("hidden");
  }

  function closeModal() {
    $("modal-backdrop").classList.add("hidden");
  }

  // Health & status chips
  async function refreshHealth() {
    try {
      const h = await apiJson("/api/health");
      state.health = h;

      const qChip = $("chip-qdrant");
      if (h.qdrant.ok) {
        qChip.className = "chip chip-ok";
        qChip.textContent = `Qdrant ● OK · ${h.qdrant.points.toLocaleString()} chunks`;
        qChip.title = `${h.qdrant.mode}: ${h.qdrant.url}`;
      } else {
        qChip.className = "chip chip-err";
        qChip.textContent = "Qdrant ● Down";
        qChip.title = h.qdrant.start_hint;
        showBanner(`Qdrant is unreachable. Start it with: ${h.qdrant.start_hint}`);
      }

      const mChip = $("chip-models");
      mChip.className = h.models.ready ? "chip chip-ok" : "chip chip-warn";
      const dimTxt = h.models.dim ? `${h.models.dim}d` : "unprobed";
      mChip.textContent = `Models: ${h.models.dense.split("/").pop()} (${dimTxt}) + BM25`;

      const lChip = $("chip-llm");
      if (h.llm.mode === "nim" && h.llm.api_key_set) {
        lChip.className = "chip chip-ok";
        lChip.textContent = `LLM: nim (${h.llm.model.split("/").pop()})`;
      } else if (h.llm.mode === "nim" && !h.llm.api_key_set) {
        lChip.className = "chip chip-warn";
        lChip.textContent = "LLM: nim (no key → extractive fallback)";
      } else {
        lChip.className = "chip chip-neutral";
        lChip.textContent = `LLM: ${h.llm.mode}`;
      }

      $("chip-cache").textContent = `Cache: ${h.cache.entries} entries`;

      // Update Pipeline stats & params
      $("pipe-docs-stat").textContent = `${h.corpus.docs} docs`;
      $("pipe-chunks-stat").textContent = `${h.corpus.chunks.toLocaleString()} chunks`;
      $("pipe-dense-stat").textContent = h.models.dim ? `${h.models.dim}-d NIM` : "NIM embed";
      $("pipe-qdrant-stat").textContent = `${h.qdrant.points.toLocaleString()} pts`;
      $("param-dense").textContent = h.models.dense;
      $("param-sparse").textContent = h.models.sparse;
      $("param-llm").textContent = `${h.llm.model} (${h.llm.mode})`;
      $("param-depth").textContent = String(h.params.candidate_depth);
      $("param-rrf").textContent = String(h.params.rrf_k);
      $("param-topk").textContent = String(h.params.top_k);
      $("footer-corpus").textContent = `${h.corpus.docs} documents (${h.corpus.chunks.toLocaleString()} chunks), public SEBI/RBI sources.`;

      if (h.qdrant.ok) hideBanner();
    } catch (err) {
      showBanner(`API health check failed: ${err.message}`);
    }
  }

  // Tab 1: Corpus
  async function loadCorpus() {
    try {
      const data = await apiJson("/api/corpus");
      state.corpusDocs = data.docs || [];
      $("corpus-count").textContent = String(state.corpusDocs.length);
      renderCorpusTable();
    } catch (err) {
      console.error("Failed to load corpus:", err);
    }
  }

  function renderCorpusTable() {
    const q = ($("corpus-search").value || "").trim().toLowerCase();
    const { key, asc } = state.corpusSort;
    const filtered = state.corpusDocs.filter((d) => {
      if (!q) return true;
      return (
        (d.title || "").toLowerCase().includes(q) ||
        (d.issuing_body || "").toLowerCase().includes(q) ||
        (d.circular_number || "").toLowerCase().includes(q) ||
        String(d.year || "").includes(q)
      );
    });
    filtered.sort((a, b) => {
      const va = a[key] ?? "";
      const vb = b[key] ?? "";
      if (typeof va === "number" && typeof vb === "number") return asc ? va - vb : vb - va;
      return asc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
    });

    const tbody = $("corpus-tbody");
    tbody.innerHTML = filtered
      .map(
        (d) => `<tr data-sample="${esc(d.sample_chunk_id || "")}" data-title="${esc(d.title)}">
          <td>${esc(d.title)}${d.circular_number ? ` <span class="muted">(${esc(d.circular_number)})</span>` : ""}</td>
          <td>${esc(d.issuing_body || "—")}</td>
          <td class="num">${d.year ?? "—"}</td>
          <td class="num">${d.pages}</td>
          <td class="num">${d.chunks}</td>
        </tr>`
      )
      .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", async () => {
        const cid = tr.dataset.sample;
        if (!cid) return;
        try {
          const ch = await apiJson(`/api/chunks/${encodeURIComponent(cid)}`);
          openModal(
            ch.title,
            `${ch.issuing_body} · ${ch.year ?? "n/a"} · ${ch.section_path_str} · p.${ch.page_start}-${ch.page_end} · ${ch.chunk_id}`,
            ch.text,
            `${ch.title} (${ch.issuing_body}, ${ch.year ?? "n/a"}), ${ch.section_path_str}, p.${ch.page_start}`
          );
        } catch (err) {
          showBanner(err.message);
        }
      });
    });
  }

  // Query term highlighting
  function extractQueryTerms(question) {
    const tokens = (question || "").split(/[^A-Za-z0-9/.\-]+/).filter(Boolean);
    const ids = [];
    const terms = [];
    for (const raw of tokens) {
      const clean = raw.replace(/^[.,;:()\[\]"']+|[.,;:()\[\]"']+$/g, "");
      if (!clean) continue;
      if (/\d/.test(clean) || clean.includes("/")) {
        ids.push(clean);
      } else if (clean.length >= 3 && !STOPWORDS.has(clean.toLowerCase())) {
        terms.push(clean);
      }
    }
    return { ids, terms };
  }

  function highlightText(text, question) {
    const { ids, terms } = extractQueryTerms(question);
    const escaped = esc(text || "");
    const all = [...ids.map((t) => ({ t, cls: "hl-id" })), ...terms.map((t) => ({ t, cls: "hl-term" }))];
    if (all.length === 0) return escaped;
    // Sort longer tokens first to avoid partial match shadowing
    all.sort((a, b) => b.t.length - a.t.length);
    const pattern = all.map((x) => x.t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
    const idSet = new Set(ids.map((x) => x.toLowerCase()));
    const re = new RegExp(`(${pattern})`, "gi");
    return escaped.replace(re, (m) => {
      const cls = idSet.has(m.toLowerCase()) ? "hl-id" : "hl-term";
      return `<mark class="${cls}">${m}</mark>`;
    });
  }

  // Presets
  async function loadPresets() {
    try {
      const data = await apiJson("/api/presets");
      state.presets = data.presets || [];
      const bar = $("presets-bar");
      bar.innerHTML = state.presets
        .map(
          (p, i) => `<button type="button" class="preset-btn" data-idx="${i}" title="Alt+${i + 1}">
            <span class="preset-cat">${esc(p.category)}</span>
            <span>${esc(p.label)}</span>
          </button>`
        )
        .join("");
      bar.querySelectorAll(".preset-btn").forEach((btn) => {
        btn.addEventListener("click", () => runPreset(Number(btn.dataset.idx)));
      });
    } catch (err) {
      console.error("Failed to load presets:", err);
    }
  }

  function runPreset(idx) {
    const p = state.presets[idx];
    if (!p) return;
    $("question-input").value = p.question;
    state.activeGold = p.gold || null;
    state.activeQid = p.id || null;
    runCompare();
  }

  // Compare rendering
  function renderAnswerCard(containerId, answer, baselineKey, isLoading) {
    const el = $(containerId);
    if (isLoading) {
      el.innerHTML = `<div class="skeleton" aria-label="Generating answer…"></div>`;
      return;
    }
    if (!answer) {
      el.innerHTML = `<div class="answer-empty">Generation off (retrieval-only mode).</div>`;
      return;
    }
    const badges = [];
    if (answer.cached) {
      badges.push(`<span class="status-badge badge-cached">Cached (orig ${Math.round(answer.original_generate_ms || 0)} ms)</span>`);
    } else if (answer.mode === "nim") {
      badges.push(`<span class="status-badge badge-live">Live</span>`);
    } else {
      badges.push(`<span class="status-badge">${esc(answer.mode)}</span>`);
    }
    if (answer.degraded) {
      badges.push(`<span class="status-badge badge-warn" title="${esc(answer.degraded_reason || "")}">Degraded → extractive</span>`);
    }
    if (answer.abstained) {
      badges.push(`<span class="status-badge badge-warn">Abstained</span>`);
    }
    badges.push(
      answer.citations_valid
        ? `<span class="status-badge badge-live">Citations valid ✓</span>`
        : `<span class="status-badge badge-err">Citations invalid ✗</span>`
    );

    const formattedText = esc(answer.text).replace(/\[E(\d+)\]/g, (_, n) => {
      return `<button type="button" class="cite-chip" data-col="${baselineKey}" data-rank="${n}">[E${n}]</button>`;
    });

    el.innerHTML = `
      <div class="answer-badges">${badges.join("")}</div>
      <div class="answer-text">${formattedText}</div>
      <div class="answer-disclaimer">Informational only — not legal or financial advice.</div>
    `;

    el.querySelectorAll(".cite-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const rank = chip.dataset.rank;
        const target = document.querySelector(`#evidence-${baselineKey} .ev-row[data-rank="${rank}"]`);
        if (target) {
          target.scrollIntoView({ behavior: "smooth", block: "nearest" });
          target.classList.add("flash");
          setTimeout(() => target.classList.remove("flash"), 1400);
        }
      });
    });
  }

  function renderMetricsStrip(containerId, baseline) {
    const t = baseline.timings_ms || {};
    const u = (baseline.answer && baseline.answer.usage) || {};
    const costStr =
      u.cost_usd !== null && u.cost_usd !== undefined
        ? `$${Number(u.cost_usd).toFixed(5)}`
        : "set prices in .env";
    const tokStr =
      u.input_tokens !== null && u.input_tokens !== undefined
        ? `${u.input_tokens} in / ${u.output_tokens} out`
        : "—";
    $(containerId).innerHTML = `
      <span>Retrieve: <strong>${t.retrieve_total ?? "—"} ms</strong></span>
      <span>Generate: <strong>${t.generate ?? 0} ms</strong></span>
      <span>Total: <strong>${t.total ?? "—"} ms</strong></span>
      <span>Tokens: <strong>${tokStr}</strong></span>
      <span>Cost: <strong>${costStr}</strong></span>
    `;
  }

  function renderGoldLine(containerId, goldRank, hasGold) {
    const el = $(containerId);
    if (!hasGold) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    if (goldRank) {
      el.className = "gold-line gold-hit";
      el.textContent = `★ Correct passage found at rank ${goldRank}`;
    } else {
      el.className = "gold-line gold-miss";
      el.textContent = "★ Correct passage not in top-5";
    }
  }

  function renderEvidenceList(containerId, results, question) {
    const el = $(containerId);
    if (!results || results.length === 0) {
      el.innerHTML = `<div class="muted">No evidence returned.</div>`;
      return;
    }
    el.innerHTML = results
      .map((r) => {
        const star = r.is_gold ? `<span title="Labelled gold passage">★ </span>` : "";
        return `<div class="ev-row ${r.is_gold ? "ev-gold" : ""}" data-rank="${r.rank}" data-chunk="${esc(r.chunk_id)}" tabindex="0">
          <div class="ev-top">
            <span>#${r.rank} ${star}${esc(r.title)}</span>
            <span>${Number(r.score).toFixed(4)}</span>
          </div>
          <div class="ev-meta">${esc(r.issuing_body)} · ${r.year ?? "n/a"} · ${esc(r.section_path_str)} · p.${r.page_start}${r.page_end !== r.page_start ? "-" + r.page_end : ""}</div>
          <div class="ev-snippet">${highlightText(r.snippet, question)}</div>
        </div>`;
      })
      .join("");

    el.querySelectorAll(".ev-row").forEach((row) => {
      const openEv = async () => {
        const cid = row.dataset.chunk;
        try {
          const ch = await apiJson(`/api/chunks/${encodeURIComponent(cid)}`);
          openModal(
            ch.title,
            `${ch.issuing_body} · ${ch.year ?? "n/a"} · ${ch.section_path_str} · p.${ch.page_start}-${ch.page_end} · ${ch.chunk_id}`,
            ch.text,
            `${ch.title} (${ch.issuing_body}, ${ch.year ?? "n/a"}), ${ch.section_path_str}, p.${ch.page_start}`
          );
        } catch (err) {
          showBanner(err.message);
        }
      };
      row.addEventListener("click", openEv);
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openEv();
        }
      });
    });
  }

  function renderVerdict(data) {
    const el = $("verdict-banner");
    const ra = data.baseline_a.gold_rank;
    const rb = data.baseline_b.gold_rank;
    const hasGold = Boolean(state.activeGold) || ra !== null || rb !== null;
    if (!hasGold) {
      el.classList.add("hidden");
      return;
    }
    el.classList.remove("hidden");
    if (ra === null && rb === null) {
      el.textContent = "Verdict: Neither baseline placed the labelled gold passage in the top-5.";
    } else if (ra === null && rb !== null) {
      el.textContent = `Verdict: Hybrid (B) found the gold passage at rank ${rb}; Dense-only (A) missed the top-5.`;
    } else if (rb === null && ra !== null) {
      el.textContent = `Verdict: Dense-only (A) found the gold passage at rank ${ra}; Hybrid (B) missed the top-5.`;
    } else if (rb < ra) {
      el.textContent = `Verdict: Hybrid (B) ranked the gold passage ${ra - rb} place(s) higher (#${rb} vs #${ra}).`;
    } else if (ra < rb) {
      el.textContent = `Verdict: Dense-only (A) ranked the gold passage ${rb - ra} place(s) higher (#${ra} vs #${rb}).`;
    } else {
      el.textContent = `Verdict: Both baselines ranked the gold passage identically at rank ${ra}.`;
    }
  }

  function renderUnderTheHood(trace, question) {
    if (!trace) return;
    $("hood-formula").textContent = trace.worked_example
      ? `Top fused item (k=${trace.rrf_k}): ${trace.worked_example}`
      : "";

    $("hood-dense").innerHTML = (trace.dense_list || [])
      .map(
        (d) => `<div class="hood-item" data-chunk="${esc(d.chunk_id)}">
          <div class="hood-item-top"><span>#${d.rank}</span><span>${Number(d.score).toFixed(4)}</span></div>
          <div class="hood-item-title" title="${esc(d.title)}">${esc(d.title)}</div>
          <div class="muted" style="font-size:0.84em">${esc(d.section_path_str || "")}</div>
        </div>`
      )
      .join("");

    $("hood-sparse").innerHTML = (trace.sparse_list || [])
      .map(
        (s) => `<div class="hood-item" data-chunk="${esc(s.chunk_id)}">
          <div class="hood-item-top"><span>#${s.rank}</span><span>${Number(s.score).toFixed(2)}</span></div>
          <div class="hood-item-title" title="${esc(s.title)}">${esc(s.title)}</div>
          <div style="font-size:0.84em">${highlightText(s.snippet, question)}</div>
        </div>`
      )
      .join("");

    const maxScore = Math.max(0.001, ...(trace.fused || []).map((f) => f.rrf_score));
    $("hood-fused").innerHTML = (trace.fused || [])
      .map((f) => {
        const dPct = Math.round((f.dense_contrib / maxScore) * 100);
        const sPct = Math.round((f.sparse_contrib / maxScore) * 100);
        let moveHtml = `<span class="muted">＝</span>`;
        if (f.dense_rank === null || f.dense_rank > 10) {
          moveHtml = `<span class="move-up">new</span>`;
        } else if (f.moved_vs_dense > 0) {
          moveHtml = `<span class="move-up">▲${f.moved_vs_dense}</span>`;
        } else if (f.moved_vs_dense < 0) {
          moveHtml = `<span class="move-down">▼${Math.abs(f.moved_vs_dense)}</span>`;
        }
        return `<div class="hood-item" data-chunk="${esc(f.chunk_id)}">
          <div class="hood-item-top">
            <span>#${f.final_rank} · ${moveHtml}</span>
            <span>RRF ${Number(f.rrf_score).toFixed(4)}</span>
          </div>
          <div class="hood-item-title" title="${esc(f.title)}">${esc(f.title)}</div>
          <div class="rrf-bar" title="Dense contrib: ${f.dense_contrib.toFixed(6)} | Sparse contrib: ${f.sparse_contrib.toFixed(6)}">
            <div class="rrf-bar-dense" style="width:${dPct}%"></div>
            <div class="rrf-bar-sparse" style="width:${sPct}%"></div>
          </div>
          <div class="rrf-badges">
            <span class="chip" style="padding:1px 6px">Dense ${f.dense_rank ? "#" + f.dense_rank : "—"}</span>
            <span class="chip" style="padding:1px 6px">BM25 ${f.sparse_rank ? "#" + f.sparse_rank : "—"}</span>
          </div>
        </div>`;
      })
      .join("");

    // Cross-highlight on hover across all 3 columns
    document.querySelectorAll("#hood-grid .hood-item").forEach((el) => {
      el.addEventListener("mouseenter", () => {
        const cid = el.dataset.chunk;
        document.querySelectorAll("#hood-grid .hood-item").forEach((other) => {
          other.classList.toggle("hl-cross", other.dataset.chunk === cid);
        });
      });
      el.addEventListener("mouseleave", () => {
        document.querySelectorAll("#hood-grid .hood-item").forEach((other) => {
          other.classList.remove("hl-cross");
        });
      });
    });
  }

  function applyCompareData(data, showSkeletonAnswer = false) {
    state.lastCompare = data;
    $("btn-copy-trace").disabled = false;
    $("btn-open-raw").disabled = false;

    const hasGold = Boolean(state.activeGold) || data.baseline_a.gold_rank !== null || data.baseline_b.gold_rank !== null;
    renderAnswerCard("answer-a", data.baseline_a.answer, "a", showSkeletonAnswer);
    renderAnswerCard("answer-b", data.baseline_b.answer, "b", showSkeletonAnswer);
    renderMetricsStrip("metrics-a", data.baseline_a);
    renderMetricsStrip("metrics-b", data.baseline_b);
    renderGoldLine("gold-a", data.baseline_a.gold_rank, hasGold);
    renderGoldLine("gold-b", data.baseline_b.gold_rank, hasGold);
    renderEvidenceList("evidence-a", data.baseline_a.results, data.question);
    renderEvidenceList("evidence-b", data.baseline_b.results, data.question);
    renderUnderTheHood(data.baseline_b.trace, data.question);
    renderVerdict(data);
  }

  async function runCompare() {
    const question = ($("question-input").value || "").trim();
    if (!question) return;
    hideBanner();

    const issuer = $("filter-issuer").value || null;
    const yearRaw = ($("filter-year").value || "").trim();
    const year = yearRaw ? Number(yearRaw) : null;
    const wantGen = $("chk-generate").checked;

    $("filter-note").textContent =
      issuer || year
        ? `Filters applied to A and B: ${[issuer, year].filter(Boolean).join(" · ")}`
        : "Filters applied to A and B equally.";

    const basePayload = {
      question,
      issuing_body: issuer,
      year,
      q_id: state.activeQid,
      gold: state.activeGold,
    };

    $("btn-run").disabled = true;
    try {
      // Phase 1: fast retrieval first
      const retData = await apiJson("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...basePayload, generate: false, log_history: !wantGen }),
      });
      applyCompareData(retData, wantGen);

      // Phase 2: generation if enabled
      if (wantGen) {
        const genData = await apiJson("/api/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...basePayload, generate: true, log_history: true }),
        });
        applyCompareData(genData, false);
      }
      await refreshHistory();
      await refreshHealth();
    } catch (err) {
      showBanner(err.message);
      renderAnswerCard("answer-a", null, "a", false);
      renderAnswerCard("answer-b", null, "b", false);
    } finally {
      $("btn-run").disabled = false;
    }
  }

  async function refreshHistory() {
    try {
      const data = await apiJson("/api/history");
      const rows = data.rows || [];
      $("history-count").textContent = String(rows.length);
      const tbody = $("history-tbody");
      tbody.innerHTML = rows
        .map(
          (r) => `<tr data-qid="${esc(r.query_id)}">
            <td>${esc(r.question)}</td>
            <td>${esc(r.a_top1_doc || "—")}</td>
            <td>${esc(r.b_top1_doc || "—")}</td>
            <td>${r.agree ? "✓" : "✗"}</td>
            <td class="num">${r.a_latency_ms}</td>
            <td class="num">${r.b_latency_ms}</td>
          </tr>`
        )
        .join("");

      tbody.querySelectorAll("tr").forEach((tr) => {
        tr.addEventListener("click", async () => {
          try {
            const payload = await apiJson(`/api/history/${encodeURIComponent(tr.dataset.qid)}`);
            $("question-input").value = payload.question;
            state.activeGold = null;
            state.activeQid = null;
            applyCompareData(payload, false);
          } catch (err) {
            showBanner(err.message);
          }
        });
      });
    } catch (err) {
      console.error("Failed to refresh history:", err);
    }
  }

  // Tab 3: Benchmark
  function renderBenchmarkResult(doc, isLive) {
    state.latestBench = doc;
    const summary = doc.summary;
    const meta = doc.meta || {};
    const rows = doc.rows || [];

    const cats = summary.by_category || {};
    const idN = cats.identifier ? cats.identifier.n : 0;
    const semN = cats.semantic ? cats.semantic.n : 0;
    const mixN = cats.mixed ? cats.mixed.n : 0;
    $("bench-title").textContent = `Benchmark: ${summary.n} questions · identifier ${idN} · semantic ${semN} · mixed ${mixN}`;

    const badge = $("bench-run-badge");
    badge.className = isLive ? "chip chip-ok" : "chip chip-neutral";
    badge.textContent = isLive ? "Live run" : `Saved run from ${new Date(meta.timestamp).toLocaleString()}`;
    $("bench-timestamp").textContent = `Run ID: ${meta.run_id || "—"}`;
    $("btn-download-bench").classList.remove("hidden");

    const a = summary.a;
    const b = summary.b;
    const kpis = [
      { label: "Recall@1", tip: "Fraction of questions with gold passage at rank 1.", va: `${(a.recall_at_1 * 100).toFixed(0)}%`, vb: `${(b.recall_at_1 * 100).toFixed(0)}%`, sa: `${a.hits_at_1}/${a.n}`, sb: `${b.hits_at_1}/${b.n}` },
      { label: "Recall@3", tip: "Fraction of questions with gold passage in top 3.", va: `${(a.recall_at_3 * 100).toFixed(0)}%`, vb: `${(b.recall_at_3 * 100).toFixed(0)}%`, sa: `${a.hits_at_3}/${a.n}`, sb: `${b.hits_at_3}/${b.n}` },
      { label: "Recall@5", tip: "Fraction of questions with gold passage in top 5.", va: `${(a.recall_at_5 * 100).toFixed(0)}%`, vb: `${(b.recall_at_5 * 100).toFixed(0)}%`, sa: `${a.hits_at_5}/${a.n}`, sb: `${b.hits_at_5}/${b.n}` },
      { label: "MRR", tip: "Mean Reciprocal Rank (1/rank of first gold hit).", va: a.mrr.toFixed(3), vb: b.mrr.toFixed(3), sa: `n=${a.n}`, sb: `n=${b.n}` },
      { label: "Latency p50", tip: "Median retrieval latency in milliseconds.", va: `${a.latency_p50_ms}`, vb: `${b.latency_p50_ms}`, sa: "ms", sb: "ms" },
      { label: "Latency p95", tip: "95th-percentile retrieval latency in milliseconds.", va: `${a.latency_p95_ms}`, vb: `${b.latency_p95_ms}`, sa: "ms", sb: "ms" },
    ];

    $("kpi-grid").innerHTML = kpis
      .map(
        (k) => `<div class="kpi-card">
          <div class="kpi-label"><span>${k.label}</span><span title="${esc(k.tip)}">ⓘ</span></div>
          <div class="kpi-vals">
            <div><div class="kpi-num kpi-num-a">${k.va}</div><div class="kpi-sub">A · ${k.sa}</div></div>
            <div><div class="kpi-num kpi-num-b">${k.vb}</div><div class="kpi-sub">B · ${k.sb}</div></div>
          </div>
        </div>`
      )
      .join("");

    renderCharts(summary);
    renderBenchTable(rows);

    $("bench-meta-grid").innerHTML = Object.entries(meta)
      .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(String(v))}</dd>`)
      .join("");
  }

  function renderCharts(summary) {
    if (typeof window.Chart === "undefined") return;
    const destroyIf = (ch) => { if (ch) ch.destroy(); };
    destroyIf(state.charts.overall);
    destroyIf(state.charts.category);
    destroyIf(state.charts.latency);

    const a = summary.a;
    const b = summary.b;
    state.charts.overall = new window.Chart($("chart-overall"), {
      type: "bar",
      data: {
        labels: ["Recall@1", "Recall@3", "Recall@5", "MRR"],
        datasets: [
          { label: "A (Dense)", data: [a.recall_at_1, a.recall_at_3, a.recall_at_5, a.mrr], backgroundColor: "#1d4ed8" },
          { label: "B (Hybrid)", data: [b.recall_at_1, b.recall_at_3, b.recall_at_5, b.mrr], backgroundColor: "#c2410c" },
        ],
      },
      options: { scales: { y: { min: 0, max: 1 } } },
    });

    const cats = ["identifier", "semantic", "mixed"].filter((c) => summary.by_category && summary.by_category[c]);
    state.charts.category = new window.Chart($("chart-category"), {
      type: "bar",
      data: {
        labels: cats,
        datasets: [
          { label: "A (Dense)", data: cats.map((c) => summary.by_category[c].a.recall_at_5), backgroundColor: "#1d4ed8" },
          { label: "B (Hybrid)", data: cats.map((c) => summary.by_category[c].b.recall_at_5), backgroundColor: "#c2410c" },
        ],
      },
      options: { scales: { y: { min: 0, max: 1 } } },
    });

    state.charts.latency = new window.Chart($("chart-latency"), {
      type: "bar",
      data: {
        labels: ["p50 (ms)", "p95 (ms)"],
        datasets: [
          { label: "A (Dense)", data: [a.latency_p50_ms, a.latency_p95_ms], backgroundColor: "#1d4ed8" },
          { label: "B (Hybrid)", data: [b.latency_p50_ms, b.latency_p95_ms], backgroundColor: "#c2410c" },
        ],
      },
      options: { scales: { y: { beginAtZero: true } } },
    });
  }

  function renderBenchTable(rows) {
    const cat = $("bench-cat-filter").value;
    const diffOnly = $("chk-diff-only").checked;
    const q = ($("bench-search").value || "").trim().toLowerCase();

    const filtered = (rows || []).filter((r) => {
      if (cat && r.category !== cat) return false;
      if (diffOnly && r.a.rank === r.b.rank) return false;
      if (q && !r.question.toLowerCase().includes(q) && !r.q_id.toLowerCase().includes(q)) return false;
      return true;
    });

    const tbody = $("bench-tbody");
    tbody.innerHTML = filtered
      .map((r) => {
        const ra = r.a.rank;
        const rb = r.b.rank;
        const aCell = ra ? `✓ rank ${ra}` : "✗ miss";
        const bCell = rb ? `✓ rank ${rb}` : "✗ miss";
        let delta = "tie";
        if (ra !== rb) {
          if (ra === null && rb !== null) delta = `B (hit #${rb})`;
          else if (rb === null && ra !== null) delta = `A (hit #${ra})`;
          else if (rb < ra) delta = `B +${ra - rb}`;
          else delta = `A +${rb - ra}`;
        }
        return `<tr data-qid="${esc(r.q_id)}">
          <td><code>${esc(r.q_id)}</code></td>
          <td>${esc(r.category)}</td>
          <td>${esc(r.question)}</td>
          <td>${aCell}</td>
          <td>${bCell}</td>
          <td><strong>${delta}</strong></td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        const row = rows.find((x) => x.q_id === tr.dataset.qid);
        if (!row) return;
        $("question-input").value = row.question;
        state.activeGold = row.gold;
        state.activeQid = row.q_id;
        switchTab("compare");
        runCompare();
      });
    });
  }

  async function loadLatestBenchmark() {
    try {
      const data = await apiJson("/api/benchmark/latest");
      if (data.latest) renderBenchmarkResult(data.latest, false);
    } catch (err) {
      console.error("Failed to load latest benchmark:", err);
    }
  }

  async function startBenchmark() {
    hideBanner();
    const includeUnverified = $("chk-unverified").checked;
    const btn = $("btn-run-bench");
    btn.disabled = true;
    try {
      const started = await apiJson("/api/benchmark/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ include_unverified: includeUnverified }),
      });
      $("bench-progress").classList.remove("hidden");
      $("tally-a").textContent = "0";
      $("tally-b").textContent = "0";
      $("bench-prog-bar").style.width = "0%";
      $("bench-prog-text").textContent = `Running 0 / ${started.n} (warming up…)`;

      let hitsA = 0;
      let hitsB = 0;
      if (state.eventSource) state.eventSource.close();
      const es = new EventSource(`/api/benchmark/stream?run_id=${encodeURIComponent(started.run_id)}`);
      state.eventSource = es;

      es.onmessage = (evt) => {
        const ev = JSON.parse(evt.data);
        if (ev.type === "progress") {
          if (ev.a.rank !== null && ev.a.rank <= 5) hitsA += 1;
          if (ev.b.rank !== null && ev.b.rank <= 5) hitsB += 1;
          $("tally-a").textContent = String(hitsA);
          $("tally-b").textContent = String(hitsB);
          $("bench-prog-text").textContent = `Question ${ev.i} / ${ev.n}: ${ev.q_id} (${ev.category})`;
          $("bench-prog-bar").style.width = `${Math.round((ev.i / ev.n) * 100)}%`;
        } else if (ev.type === "done") {
          es.close();
          state.eventSource = null;
          btn.disabled = false;
          renderBenchmarkResult({ meta: ev.meta, summary: ev.summary, rows: ev.rows }, true);
        } else if (ev.type === "error") {
          es.close();
          state.eventSource = null;
          btn.disabled = false;
          showBanner(`${ev.error}${ev.hint ? " — " + ev.hint : ""}`);
        }
      };

      es.onerror = () => {
        es.close();
        state.eventSource = null;
        btn.disabled = false;
        showBanner("Benchmark SSE connection dropped. Click 'Run benchmark (B)' to retry.");
      };
    } catch (err) {
      btn.disabled = false;
      showBanner(err.message);
    }
  }

  // Initialization & shortcuts
  function init() {
    document.querySelectorAll(".tab").forEach((b) => {
      b.addEventListener("click", () => switchTab(b.dataset.tab));
    });

    document.querySelectorAll(".pipe-node").forEach((node) => {
      node.addEventListener("click", () => {
        document.querySelectorAll(".pipe-node").forEach((n) => n.classList.remove("selected"));
        node.classList.add("selected");
        $("pipe-explain-body").textContent = PIPE_EXPLANATIONS[node.dataset.node] || "";
      });
    });

    document.querySelectorAll("#corpus-table th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (state.corpusSort.key === key) state.corpusSort.asc = !state.corpusSort.asc;
        else state.corpusSort = { key, asc: true };
        renderCorpusTable();
      });
    });
    $("corpus-search").addEventListener("input", renderCorpusTable);

    $("compare-form").addEventListener("submit", (e) => {
      e.preventDefault();
      state.activeGold = null;
      state.activeQid = null;
      runCompare();
    });

    $("btn-copy-trace").addEventListener("click", async () => {
      if (!state.lastCompare) return;
      await navigator.clipboard.writeText(JSON.stringify(state.lastCompare.baseline_b.trace, null, 2));
      $("btn-copy-trace").textContent = "Copied!";
      setTimeout(() => ($("btn-copy-trace").textContent = "Copy trace JSON"), 1400);
    });

    $("btn-open-raw").addEventListener("click", () => {
      if (!state.lastCompare) return;
      openModal("Raw Compare Response JSON", state.lastCompare.query_id, JSON.stringify(state.lastCompare, null, 2));
    });

    $("btn-presenter").addEventListener("click", () => {
      document.body.classList.toggle("presenter");
    });

    $("btn-reset").addEventListener("click", async () => {
      await fetch("/api/history/clear", { method: "POST" }).catch(() => {});
      $("question-input").value = "";
      state.activeGold = null;
      state.activeQid = null;
      state.lastCompare = null;
      $("verdict-banner").classList.add("hidden");
      $("evidence-a").innerHTML = "";
      $("evidence-b").innerHTML = "";
      $("answer-a").innerHTML = `<div class="answer-empty">Session reset.</div>`;
      $("answer-b").innerHTML = `<div class="answer-empty">Session reset.</div>`;
      $("metrics-a").innerHTML = "";
      $("metrics-b").innerHTML = "";
      $("gold-a").classList.add("hidden");
      $("gold-b").classList.add("hidden");
      $("hood-dense").innerHTML = "";
      $("hood-sparse").innerHTML = "";
      $("hood-fused").innerHTML = "";
      $("hood-formula").textContent = "Run a query to inspect rank contributions";
      refreshHistory();
    });

    $("btn-help").addEventListener("click", () => {
      openModal(
        "Keyboard Shortcuts",
        "Available when not typing in a text field",
        [
          "1 / 2 / 3  — Switch tabs (Pipeline / Live Compare / Benchmark)",
          "Alt + 1..6 — Run preset question 1..6",
          "Enter      — Run current question (when in Ask box)",
          "B          — Start benchmark (when on Benchmark tab)",
          "P          — Toggle Presenter mode",
          "R          — Reset session",
          "?          — Show this help dialog",
          "Esc        — Close modal",
        ].join("\n")
      );
    });

    $("modal-close").addEventListener("click", closeModal);
    $("modal-backdrop").addEventListener("click", (e) => {
      if (e.target === $("modal-backdrop")) closeModal();
    });

    $("btn-run-bench").addEventListener("click", startBenchmark);
    $("btn-download-bench").addEventListener("click", () => {
      if (!state.latestBench) return;
      const blob = new Blob([JSON.stringify(state.latestBench, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `benchmark-${state.latestBench.meta?.run_id || "results"}.json`;
      a.click();
      URL.revokeObjectURL(url);
    });

    ["bench-cat-filter", "chk-diff-only", "bench-search"].forEach((id) => {
      $(id).addEventListener("input", () => {
        if (state.latestBench) renderBenchTable(state.latestBench.rows);
      });
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeModal();
        return;
      }
      if (e.altKey && ["1", "2", "3", "4", "5", "6"].includes(e.key)) {
        e.preventDefault();
        switchTab("compare");
        runPreset(Number(e.key) - 1);
        return;
      }
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "1") switchTab("pipeline");
      else if (e.key === "2") switchTab("compare");
      else if (e.key === "3") switchTab("benchmark");
      else if (e.key.toLowerCase() === "p") document.body.classList.toggle("presenter");
      else if (e.key.toLowerCase() === "r") $("btn-reset").click();
      else if (e.key === "?") $("btn-help").click();
      else if (e.key.toLowerCase() === "b" && $("tab-benchmark").classList.contains("active")) {
        startBenchmark();
      }
    });

    refreshHealth();
    setInterval(refreshHealth, 10000);
    loadCorpus();
    loadPresets();
    refreshHistory();
    loadLatestBenchmark();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
