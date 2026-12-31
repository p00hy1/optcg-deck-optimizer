/* OPTCG Deck Studio — Vanilla JS Client (zero CDN, strict safe DOM rendering) */
(() => {
  "use strict";

  const state = {
    boot: null,
    mode: "single",
    selectedLeader: "OP18-060",
    multiLeaders: ["OP09-042", "OP17-039", "OP18-021", "OP18-060"],
    metaWeights: [],
    pool: [],
    poolLeader: null,
    deckCards: {},
    lockedCards: {},
    bannedCards: new Set(),
    pollTimer: null,
    lastRunStatus: "idle",
    pollFailCount: 0,
    pollInFlight: false,
    resultsData: null,
    matchupSort: { key: "win_rate", dir: -1 },
    attrSort: { key: "ablation_delta_wr", dir: -1 },
    liveDeckSimText: "",
    liveRunName: "",
    liveActiveLeader: "",
    liveReplayKey: "",
    selectedLiveReplay: "",
    lastAutoReplay: "",
    resumeFromRun: "",
    attrRoleFilter: "all",
    variantsCache: {},
    openVariantLeaders: new Set(),
    customOppSeq: 1,
    upstreamStatus: null,
    upstreamPollTimer: null,
    upstreamPollFailCount: 0,
    runsList: [],
  };

  const $ = (id) => document.getElementById(id);

  function el(tag, attrs = {}, text = "") {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined) continue;
      if (k === "class") node.className = v;
      else if (k === "style") node.setAttribute("style", v);
      else node.setAttribute(k, String(v));
    }
    if (text !== "") node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs = {}, text = "") {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (text !== "") node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function toast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => t.classList.remove("show"), 2200);
  }

  async function copyText(text, label = "已複製") {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        throw new Error("clipboard unavailable");
      }
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    toast(label);
  }

  function fmtPct(v, digits = 1) {
    if (v === null || v === undefined) return "—";
    const n = Number(v);
    if (!Number.isFinite(n)) return "—";
    return `${(n * 100).toFixed(digits)}%`;
  }

  function fmtZ(v, digits = 2) {
    if (v === null || v === undefined) return "—";
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(digits) : "—";
  }

  function colorPips(colors) {
    const frag = document.createDocumentFragment();
    (colors || []).forEach((c) => {
      frag.appendChild(el("span", { class: `color-pip c-${c}`, title: c }));
    });
    return frag;
  }

  // Theme
  function initTheme() {
    let saved = "light";
    try { saved = localStorage.getItem("optcg_ui_theme") || "light"; } catch { /* ignore */ }
    applyTheme(saved);
    $("btn-theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      try { localStorage.setItem("optcg_ui_theme", next); } catch { /* ignore */ }
    });
  }
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    $("btn-theme-toggle").textContent = theme === "dark" ? "亮色" : "暗色";
  }

  // Tabs
  function switchTab(tab) {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tab}`));
    if (tab === "deck") loadPoolIfNeeded();
    if (tab === "monitor") pollRunStatus();
    if (tab === "results") refreshRunsList();
  }

  // Bootstrap
  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function apiPost(url, body = {}) {
    return apiJson(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  function leaderObj(id) {
    return (state.boot?.leaders || []).find((l) => l.cardNumber === id) || null;
  }

  function populateLeaderSelects(filterText = "", targetSelectId = "leader-select") {
    const q = filterText.trim().toLowerCase();
    const fmt = $("select-format").value;
    const sel = $(targetSelectId);
    const prev = sel.value || state.selectedLeader;
    clear(sel);
    const items = (state.boot?.leaders || []).filter((l) => {
      if (fmt === "standard" && !l.standardLegal) return false;
      if (!q) return true;
      return l.cardNumber.toLowerCase().includes(q) || l.name.toLowerCase().includes(q) || l.colors.join(" ").toLowerCase().includes(q);
    });
    items.forEach((l) => {
      const badge = l.hasAdapter ? " [v74 Adapter]" : "";
      sel.appendChild(el("option", { value: l.cardNumber }, `${l.cardNumber} · ${l.name} (${l.colors.join("/")})${badge}`));
    });
    if (items.some((l) => l.cardNumber === prev)) sel.value = prev;
    else if (items.length) sel.value = items[0].cardNumber;
  }

  function syncSelectedLeaderFromSelect() {
    const sel = $("leader-select");
    const next = sel ? sel.value : "";
    if (!next || next === state.selectedLeader) return;
    state.selectedLeader = next;
    state.deckCards = {};
    state.lockedCards = {};
    state.bannedCards.clear();
    state.poolLeader = null;
    if (state.resumeFromRun) {
      setDeepenMode("");
      toast("已切換領航，已自動取消接力深化模式");
    }
    renderLeaderMeta();
    renderMetaSliders();
    updateCliPreview();
  }

  function renderLeaderMeta() {
    const l = leaderObj(state.selectedLeader);
    const box = $("leader-meta-strip");
    clear(box);
    if (!l) return;
    const colChip = el("span", { class: "chip" });
    colChip.appendChild(colorPips(l.colors));
    colChip.appendChild(document.createTextNode(` ${l.colors.join(" / ")}`));
    box.appendChild(colChip);
    box.appendChild(el("span", { class: l.hasAdapter ? "chip ok" : "chip warn" }, l.hasAdapter ? "已有 v74 專屬 Adapter" : "無現成 Adapter (Stage 2 會訓練全新 LoRA)"));
    box.appendChild(el("span", { class: l.hasCommunityDeck ? "chip" : "chip warn" }, l.hasCommunityDeck ? "含上位基準牌表" : "無上位基準表"));
  }

  function renderMultiChips() {
    const box = $("multi-leader-chips");
    clear(box);
    state.multiLeaders.forEach((id) => {
      const l = leaderObj(id);
      const chip = el("span", { class: "chip" });
      if (l) chip.appendChild(colorPips(l.colors));
      chip.appendChild(document.createTextNode(` ${id}${l ? " " + l.name : ""}`));
      const rm = el("button", { type: "button", title: "移除" }, "×");
      rm.addEventListener("click", () => {
        state.multiLeaders = state.multiLeaders.filter((x) => x !== id);
        renderMultiChips();
        updateCliPreview();
      });
      chip.appendChild(rm);
      box.appendChild(chip);
    });
  }

  const COLOR_CODE = { Red: "R", Green: "G", Blue: "U", Purple: "P", Black: "B", Yellow: "Y" };

  function shortColors(colors) {
    return (colors || []).map((c) => COLOR_CODE[c] || c.slice(0, 1)).join("/");
  }

  function isSelfMetaEntry(o) {
    return !o.isCustom && state.mode === "single" && o.leader === state.selectedLeader;
  }

  function externalMetaTotal() {
    const nonSelf = state.metaWeights.filter((o) => !isSelfMetaEntry(o));
    const pool = nonSelf.length ? nonSelf : state.metaWeights;
    return pool.reduce((acc, o) => acc + Math.max(0, o.weight), 0) || 1;
  }

  function populateAddMetaSelect() {
    const sel = $("select-add-meta-opp");
    if (!sel) return;
    const fmt = $("select-format").value;
    const existing = new Set(state.metaWeights.map((o) => o.leader));
    clear(sel);
    const items = (state.boot?.leaders || []).filter((l) => {
      if (!l.hasCommunityDeck || l.banned) return false;
      if (fmt === "standard" && !l.standardLegal) return false;
      return !existing.has(l.cardNumber);
    });
    if (!items.length) {
      sel.appendChild(el("option", { value: "" }, "（已無可新增領航）"));
      sel.disabled = true;
      return;
    }
    sel.disabled = false;
    items.forEach((l) => {
      const badge = l.hasAdapter ? "[專精]" : "[通用]";
      sel.appendChild(
        el("option", { value: l.cardNumber }, `${l.cardNumber} ${l.name} (${shortColors(l.colors)}) ${badge}`)
      );
    });
  }

  function resetMetaForFormat() {
    const fmt = $("select-format").value;
    const raw = state.boot?.meta?.[fmt] || [];
    state.metaWeights = raw.map((o) => {
      const l = leaderObj(o.leader);
      return {
        id: o.id,
        name: o.name || o.id,
        leader: o.leader,
        weight: Number(o.weight || 0.1),
        hasSpecialist: o.hasSpecialist !== undefined ? Boolean(o.hasSpecialist) : Boolean(l?.hasAdapter),
      };
    });
    state.openVariantLeaders.clear();
    renderMetaSliders();
    populateAddMetaSelect();
    updateCliPreview();
  }

  function renderVariantCards(title, variants) {
    const col = el("div", { class: "variant-col" });
    col.appendChild(el("div", { class: "variant-col-title" }, `${title} (${variants.length})`));
    if (!variants.length) {
      col.appendChild(el("p", { class: "muted" }, "無變體資料"));
      return col;
    }
    variants.forEach((v) => {
      const card = el("div", { class: "variant-card" });
      const top = el("div", { class: "variant-card-top" });
      top.append(
        el("span", { class: "mono" }, v.id || v.label || "?"),
        el("span", { class: "muted mono" }, `${v.card_count || 0} 張`),
      );
      const topCards = Object.entries(v.cards || {})
        .sort((a, b) => Number(b[1]) - Number(a[1]) || a[0].localeCompare(b[0]))
        .slice(0, 4)
        .map(([cid, qty]) => `${qty}×${cid}`)
        .join(" · ");
      card.append(top, el("div", { class: "variant-card-preview mono" }, topCards || "—"));
      col.appendChild(card);
    });
    return col;
  }

  function renderVariantDrawerContent(drawer, data) {
    clear(drawer);
    const head = el("div", { class: "variant-drawer-head" });
    head.appendChild(el("span", {}, `共 ${data.total_lists || 0} 份上位表`));
    head.appendChild(
      el(
        "span",
        { class: data.blind_is_disjoint ? "chip xs ok" : "chip xs warn" },
        data.blind_is_disjoint ? "訓練 / 盲測分離" : "樣本不足未分離",
      ),
    );
    drawer.appendChild(head);
    const grid = el("div", { class: "variant-col-grid" });
    grid.append(
      renderVariantCards("訓練變體", data.train_variants || []),
      renderVariantCards("未見盲測變體", data.blind_variants || []),
    );
    drawer.appendChild(grid);
  }

  function renderCustomOpponentDrawer(drawer, opp) {
    clear(drawer);
    const entries = Object.entries(opp.cards || {})
      .sort((a, b) => Number(b[1]) - Number(a[1]) || a[0].localeCompare(b[0]));
    const total = entries.reduce((acc, [, q]) => acc + Number(q || 0), 0);
    const head = el("div", { class: "variant-drawer-head" });
    head.appendChild(el("span", {}, `自訂對手牌表 · ${opp.leader}`));
    head.appendChild(el("span", { class: "chip xs accent" }, `${total} 張`));
    drawer.appendChild(head);
    if (!entries.length) {
      drawer.appendChild(el("p", { class: "muted" }, "無牌表資料"));
      return;
    }
    const cardText = entries.map(([cid, qty]) => `${qty}×${cid}`).join(" · ");
    drawer.appendChild(el("div", { class: "variant-card-preview mono" }, cardText));
  }

  async function toggleVariantDrawer(opp, drawer) {
    const openKey = opp.id;
    if (state.openVariantLeaders.has(openKey)) {
      state.openVariantLeaders.delete(openKey);
      drawer.classList.add("hidden");
      return;
    }
    state.openVariantLeaders.add(openKey);
    drawer.classList.remove("hidden");
    if (opp.isCustom) {
      renderCustomOpponentDrawer(drawer, opp);
      return;
    }
    const key = `${$("select-format").value}|${opp.leader}`;
    if (state.variantsCache[key]) {
      renderVariantDrawerContent(drawer, state.variantsCache[key]);
      return;
    }
    clear(drawer);
    drawer.appendChild(el("p", { class: "muted" }, "載入變體清單中…"));
    try {
      const qs = new URLSearchParams({ leader: opp.leader, format: $("select-format").value });
      const data = await apiJson(`/api/opponents/variants?${qs.toString()}`);
      state.variantsCache[key] = data;
      renderVariantDrawerContent(drawer, data);
    } catch (err) {
      clear(drawer);
      drawer.appendChild(el("p", { class: "muted" }, `載入失敗：${err.message}`));
    }
  }

  function renderMetaSliders() {
    const box = $("meta-sliders");
    clear(box);
    const hasNonSelf = state.metaWeights.some((o) => !isSelfMetaEntry(o));
    const total = externalMetaTotal();
    const mirrorOn = $("chk-mirror").checked;
    const mirrorW = mirrorOn ? Number($("input-mirror-weight").value) : 0;
    const scale = 1 - mirrorW;
    state.metaWeights.forEach((o, idx) => {
      const selfDedupe = hasNonSelf && isSelfMetaEntry(o);
      const wrap = el("div", { class: "meta-row-wrap" });
      const row = el("div", { class: selfDedupe ? "meta-row is-self" : "meta-row" });
      const l = leaderObj(o.leader);
      const nameDiv = el("div", { class: "meta-name", title: `${o.id} ${o.name}` });
      if (l) nameDiv.appendChild(colorPips(l.colors));
      nameDiv.appendChild(document.createTextNode(o.name));
      const isSpec = o.hasSpecialist !== undefined ? Boolean(o.hasSpecialist) : Boolean(l?.hasAdapter);
      const specChip = el("span", { class: isSpec ? "chip xs ok" : "chip xs warn" }, isSpec ? "專精 v74" : "通用 AI");
      const sliderAttrs = { type: "range", min: "0", max: "0.50", step: "0.01", value: String(o.weight) };
      if (selfDedupe) sliderAttrs.disabled = "disabled";
      const slider = el("input", sliderAttrs);
      const pctText = selfDedupe ? "內戰" : `${((o.weight / total) * scale * 100).toFixed(1)}%`;
      const pct = el("span", { class: "mono meta-pct", style: "text-align:right" }, pctText);
      const isOpen = state.openVariantLeaders.has(o.id);
      const drawer = el("div", { class: isOpen ? "variant-drawer" : "variant-drawer hidden" });
      const varBtn = el("button", { type: "button", class: "btn-xs", title: o.isCustom ? "檢視自訂 50 張牌表" : "檢視訓練與盲測變體" }, o.isCustom ? "牌表" : "變體");
      varBtn.addEventListener("click", () => toggleVariantDrawer(o, drawer));
      if (isOpen) {
        if (o.isCustom) {
          renderCustomOpponentDrawer(drawer, o);
        } else {
          const key = `${$("select-format").value}|${o.leader}`;
          if (state.variantsCache[key]) renderVariantDrawerContent(drawer, state.variantsCache[key]);
        }
      }
      slider.addEventListener("input", () => {
        state.metaWeights[idx].weight = Number(slider.value);
        updateMetaPcts();
        updateCliPreview();
      });
      const rmBtn = el("button", { type: "button", class: "meta-remove-btn", title: "移除對手", "aria-label": `移除 ${o.name}` }, "×");
      rmBtn.addEventListener("click", () => {
        if (state.metaWeights.length <= 1) {
          toast("至少需保留 1 位對手");
          return;
        }
        state.openVariantLeaders.delete(o.id);
        state.metaWeights.splice(idx, 1);
        renderMetaSliders();
        populateAddMetaSelect();
        updateCliPreview();
      });
      row.append(nameDiv, specChip, slider, pct, varBtn, rmBtn);
      wrap.append(row, drawer);
      box.appendChild(wrap);
    });
  }

  function updateMetaPcts() {
    const hasNonSelf = state.metaWeights.some((o) => !isSelfMetaEntry(o));
    const total = externalMetaTotal();
    const mirrorW = $("chk-mirror").checked ? Number($("input-mirror-weight").value) : 0;
    const scale = 1 - mirrorW;
    const spans = $("meta-sliders").querySelectorAll(".meta-pct");
    state.metaWeights.forEach((o, i) => {
      if (!spans[i]) return;
      spans[i].textContent = (hasNonSelf && isSelfMetaEntry(o))
        ? "內戰"
        : `${((o.weight / total) * scale * 100).toFixed(1)}%`;
    });
  }

  async function parseAndAddCustomOpponent() {
    const text = $("custom-opp-textarea").value.trim();
    const statusEl = $("custom-opp-status");
    const customName = $("custom-opp-name").value.trim();
    const weight = Math.max(0.01, Math.min(0.5, Number($("custom-opp-weight").value || 0.08)));
    if (!text) {
      statusEl.textContent = "請先貼上牌表文字。";
      return;
    }
    statusEl.textContent = "驗證牌表中…";
    try {
      const res = await apiPost("/api/opponents/parse-deck", {
        text,
        format: $("select-format").value,
      });
      if (!res.valid) {
        statusEl.textContent = `牌表不合法：${(res.errors || []).slice(0, 3).join(" · ")}`;
        return;
      }
      const seq = state.customOppSeq;
      state.customOppSeq += 1;
      const oppName = customName || `${res.leader_name || res.leader} (自訂 #${seq})`;
      state.metaWeights.push({
        id: `custom-${res.leader.toLowerCase()}-${seq}`,
        name: oppName,
        leader: res.leader,
        weight,
        cards: res.cards,
        hasSpecialist: Boolean(res.has_specialist),
        isCustom: true,
      });
      $("custom-opp-textarea").value = "";
      $("custom-opp-name").value = "";
      statusEl.textContent = `已驗證加入：${oppName} (${res.total_cards} 張 · ${res.has_specialist ? "專精 v74" : "通用 AI"})`;
      renderMetaSliders();
      populateAddMetaSelect();
      updateCliPreview();
      toast(`已加入自訂對手 ${oppName}`);
    } catch (err) {
      statusEl.textContent = `解析失敗：${err.message}`;
    }
  }

  function updateAlphaFieldLabel() {
    const obj = $("select-objective").value;
    const lbl = $("label-alpha-title");
    if (obj === "robust_core") {
      lbl.textContent = "CVaR 尾端權重 α：";
      $("alpha-field").style.opacity = "1";
    } else if (obj === "minimax_blend") {
      lbl.textContent = "Minimax 權重 α：";
      $("alpha-field").style.opacity = "1";
    } else {
      lbl.textContent = "尾端權重 α（加權模式未使用）：";
      $("alpha-field").style.opacity = "0.5";
    }
  }

  function setDeepenMode(runName, leader = null, formatName = null) {
    state.resumeFromRun = runName || "";
    const banner = $("deepen-banner");
    if (!state.resumeFromRun) {
      banner.classList.add("hidden");
      $("deepen-run-label").textContent = "";
      $("chk-rerun-screening").checked = false;
      updateCliPreview();
      return;
    }
    banner.classList.remove("hidden");
    $("deepen-run-label").textContent = state.resumeFromRun;
    $("leader-search").value = "";
    $("input-run-name").value = "";
    state.deckCards = {};
    state.lockedCards = {};
    state.bannedCards.clear();
    state.poolLeader = null;
    if (formatName && (formatName === "standard" || formatName === "extra")) {
      $("select-format").value = formatName;
      resetMetaForFormat();
    }
    populateLeaderSelects("", "leader-select");
    populateLeaderSelects($("multi-leader-search").value, "multi-leader-select");
    if (leader) {
      state.mode = "single";
      document.querySelectorAll(".seg-btn[data-mode]").forEach((x) => x.classList.toggle("active", x.dataset.mode === "single"));
      $("single-leader-box").classList.remove("hidden");
      $("multi-leader-box").classList.add("hidden");
      state.selectedLeader = leader;
      const sel = $("leader-select");
      if (Array.from(sel.options).some((opt) => opt.value === leader)) sel.value = leader;
    }
    renderLeaderMeta();
    renderMetaSliders();
    updateCliPreview();
  }

  function buildRunPayload() {
    const locked = {};
    Object.entries(state.lockedCards).forEach(([k, v]) => { if (v > 0) locked[k] = v; });
    const banOneOfs = Boolean($("chk-ban-one-ofs")?.checked);
    const maxUnique = Number($("input-max-unique")?.value || 0) || null;
    return {
      mode: state.mode,
      leader: state.selectedLeader,
      leaders: state.multiLeaders,
      dynamic_meta_rounds: Math.max(1, Number($("input-dynamic-rounds").value || 1)),
      format_name: $("select-format").value,
      search_mode: $("select-search-mode").value,
      preset: $("select-preset").value,
      objective: $("select-objective").value,
      minimax_alpha: Number($("input-alpha").value),
      include_mirror: $("chk-mirror").checked,
      mirror_weight: Number($("input-mirror-weight").value),
      multi_variant_opponents: Boolean($("chk-multi-variant")?.checked),
      use_compile: Boolean($("chk-use-compile")?.checked),
      counter_adapt_top_k: $("chk-counter-adapt")?.checked ? 3 : 0,
      resume_from_run: state.resumeFromRun || "",
      rerun_screening: Boolean(state.resumeFromRun && $("chk-rerun-screening")?.checked),
      run_name: $("input-run-name").value.trim(),
      seed: Number($("input-seed").value || 42),
      batch_size: Number($("input-batch-size").value || 512),
      custom_meta_opponents: state.metaWeights
        .filter((o) => o.weight > 0)
        .map((o) => {
          const item = { id: o.id, name: o.name, leader: o.leader, weight: o.weight };
          if (o.cards && Object.keys(o.cards).length) item.cards = o.cards;
          if (o.variant_decks) item.variant_decks = o.variant_decks;
          if (o.variant_labels) item.variant_labels = o.variant_labels;
          if (o.blind_variant_decks) item.blind_variant_decks = o.blind_variant_decks;
          if (o.blind_variant_labels) item.blind_variant_labels = o.blind_variant_labels;
          return item;
        }),
      constraints: {
        locked_cards: locked,
        banned_cards: Array.from(state.bannedCards).sort(),
        allowed_sets: $("input-allowed-sets").value.split(",").map((s) => s.trim().toUpperCase()).filter(Boolean),
        max_set_number: Number($("input-max-set").value || 0) || null,
        min_2k_counters: Number($("input-min-2k").value || 0) || null,
        max_non_counters: Number($("input-max-nonctr").value || 0) || null,
        max_unique_cards: maxUnique,
        min_copies_per_card: banOneOfs ? 2 : null,
      },
    };
  }

  function updateCliPreview() {
    const p = buildRunPayload();
    const parts = ["optcg-opt", p.mode === "multi" ? "run-multi" : "run"];
    if (p.mode === "multi") {
      parts.push("--leaders", p.leaders.join(","), "--dynamic-meta-rounds", String(p.dynamic_meta_rounds));
    } else {
      parts.push("--leader", p.leader);
    }
    parts.push("--preset", p.preset, "--format", p.format_name, "--search-mode", p.search_mode, "--objective", p.objective);
    if (p.objective === "minimax_blend" || p.objective === "robust_core") {
      parts.push("--minimax-alpha", String(p.minimax_alpha));
    }
    if (!p.include_mirror) parts.push("--no-mirror");
    else parts.push("--mirror-weight", String(p.mirror_weight));
    if (p.multi_variant_opponents === false) parts.push("--no-multi-variant");
    if (p.use_compile) parts.push("--use-compile");
    if (p.counter_adapt_top_k > 0) parts.push("--counter-adapt-top-k", String(p.counter_adapt_top_k));
    if (p.resume_from_run) {
      parts.push("--resume-from", `${state.boot?.runsDir || "runs"}/${p.resume_from_run}`);
      if (p.rerun_screening) parts.push("--rerun-screening");
    }
    parts.push("--seed", String(p.seed), "--batch-size", String(p.batch_size));
    parts.push("--artifacts-dir", state.boot?.artifactsDir || ".cache/artifacts");
    const previewName = p.run_name || `${p.mode === "multi" ? "multi" : (p.leader || "run").toLowerCase().replace(/-/g, "_")}_${p.preset}_<timestamp>`;
    parts.push("--work-dir", `${state.boot?.runsDir || "runs"}/${previewName}`);
    const c = p.constraints;
    const lockedStr = Object.entries(c.locked_cards).map(([k, v]) => `${k}:${v}`).join(",");
    if (lockedStr) parts.push("--locked-cards", lockedStr);
    if (c.banned_cards.length) parts.push("--banned-cards", c.banned_cards.join(","));
    if (c.allowed_sets.length) parts.push("--allowed-sets", c.allowed_sets.join(","));
    if (c.max_set_number) parts.push("--max-set-number", String(c.max_set_number));
    if (c.min_2k_counters) parts.push("--min-2k-counters", String(c.min_2k_counters));
    if (c.max_non_counters) parts.push("--max-non-counters", String(c.max_non_counters));
    if (c.max_unique_cards) parts.push("--max-unique-cards", String(c.max_unique_cards));
    if (c.min_copies_per_card && c.min_copies_per_card > 1) parts.push("--min-copies-per-card", String(c.min_copies_per_card));
    $("cli-preview").textContent = parts.join(" \\\n  ");

    const notes = [];
    const nLock = Object.keys(c.locked_cards).length;
    const nBan = c.banned_cards.length;
    if (nLock || nBan) notes.push(`必放 ${nLock} / 排除 ${nBan}`);
    if (c.max_unique_cards) notes.push(`卡種≤${c.max_unique_cards}`);
    if (c.min_copies_per_card && c.min_copies_per_card > 1) notes.push("禁 1 張散卡");
    if (p.resume_from_run) notes.push(`接力：${p.resume_from_run}`);
    $("constraint-summary").textContent = notes.length
      ? `已同步：${notes.join(" · ")}`
      : "目前無額外鎖卡 / 黑名單";
    renderConstraintChips();
  }

  // Upstream update checker & safe sync
  function shortSha(sha) {
    return sha ? String(sha).slice(0, 7) : "unknown";
  }

  function renderLocalUpstreamBadge(info) {
    const badge = $("upstream-badge");
    if (!badge) return;
    if (!info || (!info.current_sha && !info.current_model_release)) {
      badge.classList.add("hidden");
      return;
    }
    const rel = info.current_model_release ? String(info.current_model_release).replace("model-", "").replace("-ppo", "") : "—";
    badge.textContent = `${rel} · ${shortSha(info.current_sha)}`;
    badge.className = "chip mono";
    $("upstream-local-info").textContent = `${info.current_model_release || "—"} @ ${shortSha(info.current_sha)}`;
  }

  async function checkUpstreamUpdates() {
    const panel = $("upstream-panel");
    const msgEl = $("upstream-message");
    const syncBtn = $("btn-upstream-sync");
    const badge = $("upstream-badge");
    panel.classList.remove("hidden");
    msgEl.textContent = "正在向 GitHub 查詢 daavoo/open-optcg 最新版本…";
    syncBtn.disabled = true;
    try {
      const data = await apiJson("/api/upstream/status");
      state.upstreamStatus = data;
      $("upstream-local-info").textContent = `${data.current_model_release || "—"} @ ${shortSha(data.current_sha)}`;
      if (!data.ok) {
        msgEl.textContent = `查詢失敗：${data.error || "無法連線 GitHub API"}`;
        badge.className = "chip warn mono";
        badge.textContent = "檢查失敗";
        $("upstream-remote-info").textContent = "—";
        return;
      }
      $("upstream-remote-info").textContent = `${data.latest_model_release || "—"} @ ${shortSha(data.latest_sha)}`;
      const hasUpdate = Boolean(data.has_engine_update || data.has_model_update);
      if (hasUpdate) {
        const behind = data.commits_behind !== null && data.commits_behind !== undefined
          ? `落後 ${data.commits_behind} 個 commit`
          : "偵測到新版本";
        const modelHint = data.has_model_update ? ` · 新模型 ${data.latest_model_release}` : "";
        msgEl.textContent = `有可用更新：${behind}${modelHint}${data.latest_commit_message ? ` — ${data.latest_commit_message}` : ""}`;
        badge.className = "chip warn mono";
        badge.textContent = "有上游更新";
        syncBtn.disabled = false;
      } else {
        msgEl.textContent = "目前本地引擎與模型已是最新版本。";
        badge.className = "chip ok mono";
        badge.textContent = "已最新";
        syncBtn.disabled = true;
      }
    } catch (err) {
      msgEl.textContent = `查詢失敗：${err.message}`;
    }
  }

  async function pollUpstreamSyncStatus() {
    clearTimeout(state.upstreamPollTimer);
    try {
      const st = await apiJson("/api/upstream/sync-status");
      state.upstreamPollFailCount = 0;
      const line = $("upstream-sync-status-line");
      const syncBtn = $("btn-upstream-sync");
      if (st.status === "running") {
        line.textContent = "安全同步進行中（隔離試套 Patch 與建置暫存）…";
        syncBtn.disabled = true;
        state.upstreamPollTimer = setTimeout(pollUpstreamSyncStatus, 1500);
      } else if (st.status === "succeeded") {
        const res = st.result || {};
        line.textContent = `同步完成：已更新至 ${res.target_model_release || "—"} @ ${shortSha(res.target_sha)}（已即時重新載入模型與卡池）`;
        syncBtn.disabled = true;
        $("upstream-badge").className = "chip ok mono";
        $("upstream-badge").textContent = "已同步";
        try {
          state.boot = await apiJson("/api/bootstrap");
          state.poolLeader = null;
          state.variantsCache = {};
          renderLocalUpstreamBadge(state.boot.upstream);
          populateLeaderSelects($("leader-search").value, "leader-select");
          populateLeaderSelects($("multi-leader-search").value, "multi-leader-select");
          const fmt = $("select-format").value;
          const metaMap = new Map((state.boot.meta?.[fmt] || []).map((o) => [o.leader, Boolean(o.hasSpecialist)]));
          state.metaWeights.forEach((o) => {
            const l = leaderObj(o.leader);
            o.hasSpecialist = l ? Boolean(l.hasAdapter) : Boolean(metaMap.get(o.leader));
          });
          renderLeaderMeta();
          renderMetaSliders();
          populateAddMetaSelect();
          updateCliPreview();
        } catch {
          line.textContent += "（重新載入 bootstrap 失敗，請手動重新整理頁面）";
        }
        toast("上游安全同步完成");
      } else if (st.status === "failed") {
        const rolled = st.result?.rolled_back ? "（既有快取未受影響）" : "";
        line.textContent = `同步失敗：${st.error || "未知錯誤"} ${rolled}`;
        syncBtn.disabled = false;
      }
    } catch {
      state.upstreamPollFailCount += 1;
      if (state.upstreamPollFailCount <= 8) {
        const delay = Math.min(30000, 1500 * (2 ** (state.upstreamPollFailCount - 1)));
        state.upstreamPollTimer = setTimeout(pollUpstreamSyncStatus, delay);
      } else {
        $("upstream-sync-status-line").textContent = "無法連線取得同步狀態，已停止輪詢，請稍後重試。";
        $("btn-upstream-sync").disabled = false;
      }
    }
  }

  async function startUpstreamSync() {
    const syncBtn = $("btn-upstream-sync");
    const line = $("upstream-sync-status-line");
    syncBtn.disabled = true;
    line.textContent = "正在啟動安全同步…";
    try {
      const body = {};
      if (state.upstreamStatus?.latest_sha) body.target_sha = state.upstreamStatus.latest_sha;
      if (state.upstreamStatus?.latest_model_release) body.target_model_release = state.upstreamStatus.latest_model_release;
      await apiPost("/api/upstream/sync", body);
      state.upstreamPollFailCount = 0;
      pollUpstreamSyncStatus();
    } catch (err) {
      line.textContent = `無法啟動同步：${err.message}`;
      syncBtn.disabled = false;
    }
  }

  function renderConstraintChips() {
    const box = $("constraint-chips");
    clear(box);
    const locks = Object.entries(state.lockedCards);
    const bans = Array.from(state.bannedCards).sort();
    if (!locks.length && !bans.length) {
      box.appendChild(el("span", { class: "muted" }, "無額外鎖卡或排除卡。"));
      return;
    }
    locks.forEach(([cid, qty]) => {
      const chip = el("span", { class: "chip ok" }, `必放 ${cid} ≥ ${qty} `);
      const rm = el("button", { type: "button" }, "×");
      rm.addEventListener("click", () => { delete state.lockedCards[cid]; renderPoolTable(); validateCurrentDeck(); updateCliPreview(); });
      chip.appendChild(rm);
      box.appendChild(chip);
    });
    bans.forEach((cid) => {
      const chip = el("span", { class: "chip bad" }, `排除 ${cid} `);
      const rm = el("button", { type: "button" }, "×");
      rm.addEventListener("click", () => { state.bannedCards.delete(cid); renderPoolTable(); validateCurrentDeck(); updateCliPreview(); });
      chip.appendChild(rm);
      box.appendChild(chip);
    });
  }

  function cardSetPrefix(cid) {
    const idx = String(cid || "").indexOf("-");
    return idx > 0 ? cid.slice(0, idx).toUpperCase() : String(cid || "").toUpperCase();
  }

  function setSortKey(setCode) {
    const s = String(setCode || "").toUpperCase();
    const m = s.match(/^(OP|EB|PRB|ST)(\d+)$/);
    if (m) {
      const grp = { OP: 0, EB: 1, PRB: 2, ST: 3 }[m[1]];
      return [grp, -Number(m[2]), s];
    }
    if (s === "P") return [4, 0, s];
    return [5, 0, s];
  }

  function compareSetKeys(a, b) {
    if (a[0] !== b[0]) return a[0] - b[0];
    if (a[1] !== b[1]) return a[1] - b[1];
    return a[2].localeCompare(b[2]);
  }

  function populatePoolSetFilter() {
    const sel = $("pool-set");
    if (!sel) return;
    const prev = sel.value || "all";
    const counts = new Map();
    state.pool.forEach((c) => {
      const sc = cardSetPrefix(c.cardNumber);
      counts.set(sc, (counts.get(sc) || 0) + 1);
    });
    const sortedSets = Array.from(counts.keys()).sort((a, b) => compareSetKeys(setSortKey(a), setSortKey(b)));
    clear(sel);
    sel.appendChild(el("option", { value: "all" }, `全部彈數 (${state.pool.length})`));
    sortedSets.forEach((sc) => {
      sel.appendChild(el("option", { value: sc }, `${sc} (${counts.get(sc)})`));
    });
    sel.value = prev !== "all" && counts.has(prev) ? prev : "all";
  }

  // Deck Lab
  async function loadPoolIfNeeded(force = false) {
    const fmt = $("select-format").value;
    const maxSet = $("input-max-set").value.trim();
    const allowed = $("input-allowed-sets").value.trim();
    const cacheKey = `${state.selectedLeader}|${fmt}|${maxSet}|${allowed}`;
    if (!force && state.poolLeader === cacheKey) return;
    $("deck-validation-banner").textContent = "載入合法卡池中...";
    try {
      const qs = new URLSearchParams({ leader: state.selectedLeader, format: fmt });
      if (allowed) qs.set("allowed_sets", allowed);
      if (Number(maxSet) > 0) qs.set("max_set_number", maxSet);
      const data = await apiJson(`/api/pool?${qs.toString()}`);
      state.pool = data.cards || [];
      state.poolLeader = cacheKey;
      populatePoolSetFilter();
      if (Object.keys(state.deckCards).length === 0 && Object.keys(data.defaultDeck || {}).length > 0) {
        state.deckCards = { ...data.defaultDeck };
      }
      renderPoolTable();
      renderCurrentDeck();
      validateCurrentDeck();
    } catch (err) {
      $("deck-validation-banner").className = "deck-status-banner invalid";
      $("deck-validation-banner").textContent = `無法載入卡池：${err.message}`;
    }
  }

  function cardById(cid) {
    return state.pool.find((c) => c.cardNumber === cid) || null;
  }

  function renderPoolTable() {
    const tbody = $("pool-tbody");
    clear(tbody);
    const q = $("pool-search").value.trim().toLowerCase();
    const setFilter = $("pool-set") ? $("pool-set").value : "all";
    const cat = $("pool-category").value;
    const ctr = $("pool-counter").value;
    const sortMode = $("pool-sort") ? $("pool-sort").value : "newest";
    const rows = state.pool.filter((c) => {
      if (setFilter !== "all" && cardSetPrefix(c.cardNumber) !== setFilter) return false;
      if (cat !== "all" && c.category !== cat) return false;
      if (ctr === "2000" && (c.counter || 0) < 2000) return false;
      if (ctr === "1000" && (c.counter || 0) !== 1000) return false;
      if (ctr === "0" && (c.counter || 0) > 0) return false;
      if (!q) return true;
      return c.cardNumber.toLowerCase().includes(q) || c.name.toLowerCase().includes(q) || c.types.join(" ").toLowerCase().includes(q);
    });

    rows.sort((a, b) => {
      if (sortMode === "in_deck") {
        const qa = state.deckCards[a.cardNumber] || 0;
        const qb = state.deckCards[b.cardNumber] || 0;
        if ((qa > 0) !== (qb > 0)) return qb > 0 ? 1 : -1;
        if (qa !== qb) return qb - qa;
        return compareSetKeys(setSortKey(cardSetPrefix(a.cardNumber)), setSortKey(cardSetPrefix(b.cardNumber))) || a.cardNumber.localeCompare(b.cardNumber);
      }
      if (sortMode === "cost_asc") {
        const ca = a.cost === null || a.cost === undefined ? 99 : Number(a.cost);
        const cb = b.cost === null || b.cost === undefined ? 99 : Number(b.cost);
        if (ca !== cb) return ca - cb;
        return a.cardNumber.localeCompare(b.cardNumber);
      }
      if (sortMode === "id_asc") {
        return a.cardNumber.localeCompare(b.cardNumber);
      }
      return compareSetKeys(setSortKey(cardSetPrefix(a.cardNumber)), setSortKey(cardSetPrefix(b.cardNumber))) || a.cardNumber.localeCompare(b.cardNumber);
    });

    const countEl = $("pool-count");
    if (countEl) {
      countEl.textContent = rows.length === state.pool.length
        ? `共 ${state.pool.length} 張`
        : `顯示 ${rows.length} / ${state.pool.length} 張`;
    }

    const frag = document.createDocumentFragment();
    rows.forEach((c) => {
      const qty = state.deckCards[c.cardNumber] || 0;
      const isLocked = Boolean(state.lockedCards[c.cardNumber]);
      const isBanned = state.bannedCards.has(c.cardNumber);
      const tr = el("tr");
      const idTd = el("td", { class: "mono" });
      idTd.appendChild(colorPips(c.colors));
      idTd.appendChild(document.createTextNode(` ${c.cardNumber}`));
      tr.append(
        idTd,
        el("td", {}, c.name),
        el("td", { class: "num" }, c.cost ?? "—"),
        el("td", { class: "num" }, c.power ?? "—"),
        el("td", { class: "num" }, c.counter || 0),
        el("td", { class: "num" }, c.copyLimit),
      );
      const actTd = el("td");
      const wrap = el("div", { class: "inline-row", style: "gap:4px;flex-wrap:nowrap" });
      const bMinus = el("button", { type: "button", class: "btn-xs" }, "−");
      const qSpan = el("span", { class: "mono", style: "min-width:18px;text-align:center" }, String(qty));
      const bPlus = el("button", { type: "button", class: "btn-xs" }, "+");
      const bLock = el("button", { type: "button", class: `btn-xs ${isLocked ? "active-lock" : ""}` }, "必放");
      const bBan = el("button", { type: "button", class: `btn-xs ${isBanned ? "active-ban" : ""}` }, "排除");

      bMinus.addEventListener("click", () => {
        const next = Math.max(0, (state.deckCards[c.cardNumber] || 0) - 1);
        if (next === 0) delete state.deckCards[c.cardNumber];
        else state.deckCards[c.cardNumber] = next;
        renderPoolTable(); renderCurrentDeck(); validateCurrentDeck();
      });
      bPlus.addEventListener("click", () => {
        const next = Math.min(c.copyLimit, (state.deckCards[c.cardNumber] || 0) + 1);
        state.deckCards[c.cardNumber] = next;
        renderPoolTable(); renderCurrentDeck(); validateCurrentDeck();
      });
      bLock.addEventListener("click", () => {
        if (state.lockedCards[c.cardNumber]) delete state.lockedCards[c.cardNumber];
        else {
          state.bannedCards.delete(c.cardNumber);
          state.lockedCards[c.cardNumber] = Math.max(1, state.deckCards[c.cardNumber] || 1);
        }
        renderPoolTable(); validateCurrentDeck(); updateCliPreview();
      });
      bBan.addEventListener("click", () => {
        if (state.bannedCards.has(c.cardNumber)) state.bannedCards.delete(c.cardNumber);
        else {
          delete state.lockedCards[c.cardNumber];
          state.bannedCards.add(c.cardNumber);
        }
        renderPoolTable(); validateCurrentDeck(); updateCliPreview();
      });
      wrap.append(bMinus, qSpan, bPlus, bLock, bBan);
      actTd.appendChild(wrap);
      tr.appendChild(actTd);
      frag.appendChild(tr);
    });
    tbody.appendChild(frag);
  }

  function renderCurrentDeck() {
    const tbody = $("current-deck-tbody");
    clear(tbody);
    const entries = Object.entries(state.deckCards).filter(([, q]) => q > 0).sort(([a], [b]) => a.localeCompare(b));
    let total = 0;
    entries.forEach(([cid, qty]) => {
      total += qty;
      const c = cardById(cid);
      const tr = el("tr");
      const st = state.lockedCards[cid] ? "必放" : (state.bannedCards.has(cid) ? "排除" : "—");
      tr.append(
        el("td", { class: "num mono" }, `${qty}×`),
        el("td", {}, `${cid} ${c ? c.name : ""}`),
        el("td", { class: "num" }, c?.cost ?? "—"),
        el("td", {}, st),
      );
      tbody.appendChild(tr);
    });
    $("deck-total-count").textContent = String(total);
  }

  async function validateCurrentDeck() {
    const p = buildRunPayload();
    try {
      const res = await apiPost("/api/validate-deck", {
        leader: state.selectedLeader,
        format: p.format_name,
        cards: state.deckCards,
        constraints: p.constraints,
      });
      const banner = $("deck-validation-banner");
      if (res.valid) {
        banner.className = "deck-status-banner valid";
        banner.textContent = `合法牌組 (${res.profile.total} 張 / ${res.profile.unique_cards} 種)`;
      } else {
        banner.className = "deck-status-banner invalid";
        banner.textContent = `不合法：${res.errors.slice(0, 3).join(" · ")}`;
      }
      const pr = res.profile;
      $("deck-profile-brief").textContent = `2k:${pr.counter_2k} · 1k:${pr.counter_1k} · 0:${pr.non_counter} · Trg:${pr.triggers}`;
      renderCostCurveSvg($("deck-curve-svg"), pr.curve, null);
    } catch (err) {
      $("deck-validation-banner").className = "deck-status-banner invalid";
      $("deck-validation-banner").textContent = `驗證失敗：${err.message}`;
    }
  }

  // Inline SVG charts
  function renderCostCurveSvg(container, champCurve, humanCurve) {
    clear(container);
    const costs = Array.from(new Set([...Object.keys(champCurve || {}), ...Object.keys(humanCurve || {})]))
      .sort((a, b) => (Number.isNaN(Number(a)) ? 99 : Number(a)) - (Number.isNaN(Number(b)) ? 99 : Number(b)));
    if (!costs.length) {
      container.appendChild(el("p", { class: "muted" }, "無費用分佈資料"));
      return;
    }
    const maxV = Math.max(1, ...costs.map((k) => Math.max((champCurve || {})[k] || 0, (humanCurve || {})[k] || 0)));
    const W = 460; const H = 150; const padL = 28; const padB = 26; const padT = 14; const padR = 12;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", height: H });
    const innerW = W - padL - padR; const innerH = H - padT - padB;
    const slotW = innerW / costs.length;
    costs.forEach((k, i) => {
      const cVal = (champCurve || {})[k] || 0;
      const hVal = humanCurve ? (humanCurve[k] || 0) : null;
      const cx = padL + i * slotW;
      const bw = hVal !== null ? slotW * 0.36 : slotW * 0.56;
      const cH = (cVal / maxV) * innerH;
      const cBar = svgEl("rect", {
        x: cx + (hVal !== null ? slotW * 0.12 : slotW * 0.22),
        y: padT + innerH - cH,
        width: bw,
        height: cH,
        rx: 3,
        fill: "var(--accent)",
      });
      cBar.appendChild(svgEl("title", {}, `Cost ${k}: AI ${cVal} 張`));
      svg.appendChild(cBar);
      if (hVal !== null) {
        const hH = (hVal / maxV) * innerH;
        const hBar = svgEl("rect", {
          x: cx + slotW * 0.52,
          y: padT + innerH - hH,
          width: bw,
          height: hH,
          rx: 3,
          fill: "var(--amber)",
          opacity: "0.85",
        });
        hBar.appendChild(svgEl("title", {}, `Cost ${k}: Human ${hVal} 張`));
        svg.appendChild(hBar);
      }
      svg.appendChild(svgEl("text", { x: cx + slotW / 2, y: H - 8, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 11 }, k));
      if (cVal > 0) {
        svg.appendChild(svgEl("text", { x: cx + (hVal !== null ? slotW * 0.3 : slotW * 0.5), y: padT + innerH - cH - 3, "text-anchor": "middle", fill: "var(--ink)", "font-size": 10 }, String(cVal)));
      }
    });
    container.appendChild(svg);
  }

  function renderEvolutionSvg(container, history, humanWr = null) {
    clear(container);
    if (!history || !history.length) {
      container.appendChild(el("p", { class: "muted", style: "padding:18px 0" }, "尚無演化世代紀錄。"));
      return;
    }
    const W = 580; const H = 260; const padL = 44; const padB = 34; const padT = 18; const padR = 16;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", height: H });
    const innerW = W - padL - padR; const innerH = H - padT - padB;
    const vals = history.flatMap((h) => [h.best_wr || 0, h.mean_wr || 0]);
    if (humanWr !== null && humanWr !== undefined) vals.push(humanWr);
    const lo = Math.max(0, Math.min(...vals) - 0.06);
    const hi = Math.min(1, Math.max(...vals) + 0.06);
    const span = Math.max(0.05, hi - lo);
    const xOf = (i) => padL + (history.length === 1 ? innerW / 2 : (i / (history.length - 1)) * innerW);
    const yOf = (v) => padT + innerH - ((v - lo) / span) * innerH;

    for (let g = 0; g <= 4; g += 1) {
      const val = lo + (span * g) / 4;
      const y = yOf(val);
      svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "var(--border)", "stroke-dasharray": "3 3" }));
      svg.appendChild(svgEl("text", { x: padL - 6, y: y + 4, "text-anchor": "end", fill: "var(--ink-muted)", "font-size": 10.5 }, `${(val * 100).toFixed(0)}%`));
    }
    if (humanWr !== null && humanWr !== undefined) {
      const hy = yOf(humanWr);
      svg.appendChild(svgEl("line", { x1: padL, y1: hy, x2: W - padR, y2: hy, stroke: "var(--amber)", "stroke-width": 1.6, "stroke-dasharray": "6 4" }));
      svg.appendChild(svgEl("text", { x: W - padR, y: hy - 5, "text-anchor": "end", fill: "var(--amber)", "font-size": 10.5 }, `Human ${fmtPct(humanWr)}`));
    }
    const bestPts = history.map((h, i) => `${xOf(i)},${yOf(h.best_wr || 0)}`).join(" ");
    const meanPts = history.map((h, i) => `${xOf(i)},${yOf(h.mean_wr || 0)}`).join(" ");
    svg.appendChild(svgEl("polyline", { fill: "none", stroke: "var(--ok)", "stroke-width": 1.8, "stroke-dasharray": "4 3", points: meanPts }));
    svg.appendChild(svgEl("polyline", { fill: "none", stroke: "var(--accent)", "stroke-width": 2.4, points: bestPts }));
    history.forEach((h, i) => {
      const cx = xOf(i); const cy = yOf(h.best_wr || 0);
      const dot = svgEl("circle", { cx, cy, r: 4, fill: "var(--accent)" });
      dot.appendChild(svgEl("title", {}, `${h.stage} G${h.gen}: Best ${fmtPct(h.best_wr)} / Mean ${fmtPct(h.mean_wr)}`));
      svg.appendChild(dot);
      if (i % Math.max(1, Math.ceil(history.length / 8)) === 0 || i === history.length - 1) {
        svg.appendChild(svgEl("text", { x: cx, y: H - 10, "text-anchor": "middle", fill: "var(--ink-muted)", "font-size": 10 }, `G${h.gen}`));
      }
    });
    container.appendChild(svg);
  }

  // Live monitor
  async function startRun() {
    try {
      const payload = buildRunPayload();
      const started = await apiPost("/api/runs/start", payload);
      state.lastRunStatus = "running";
      state.pollFailCount = 0;
      toast(`任務已啟動：${started.run_name || ""}`);
      switchTab("monitor");
      pollRunStatus();
    } catch (err) {
      toast(`啟動失敗：${err.message}`);
    }
  }

  async function stopRun() {
    try {
      await apiPost("/api/runs/stop", {});
      toast("已送出安全中止信號");
      pollRunStatus();
    } catch (err) {
      toast(`中止失敗：${err.message}`);
    }
  }

  function schedulePoll(delayMs = 2000) {
    clearTimeout(state.pollTimer);
    state.pollTimer = setTimeout(pollRunStatus, delayMs);
  }

  function fmtEta(sec) {
    if (sec === null || sec === undefined || Number.isNaN(Number(sec)) || !Number.isFinite(Number(sec))) return "—";
    const s = Math.max(0, Math.round(Number(sec)));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    const remS = s % 60;
    if (m < 60) return `${m}m ${String(remS).padStart(2, "0")}s`;
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m`;
  }

  function renderLiveProgress(live) {
    if (!live) {
      $("live-stage-label").textContent = "待機中";
      $("live-stage-pct").textContent = "—";
      $("live-progress-fill").style.width = "0%";
      $("live-detail-line").textContent = "啟動任務後會即時顯示對局計數、速度與預估剩餘時間。";
      $("live-kpi-total-games").textContent = "0";
      $("live-kpi-stage-games").textContent = "—";
      $("live-kpi-rate").textContent = "—";
      $("live-kpi-eta").textContent = "—";
      return;
    }
    const leaderTag = live.active_leader ? `[${live.active_leader}] ` : "";
    $("live-stage-label").textContent = `${leaderTag}${live.stage_label || live.stage_id || "執行中"}`;
    const hasPct = live.stage_pct !== null && live.stage_pct !== undefined && Number.isFinite(Number(live.stage_pct));
    const pct = hasPct ? Math.max(0, Math.min(100, Number(live.stage_pct))) : 0;
    $("live-stage-pct").textContent = hasPct ? `${pct.toFixed(1)}%` : "進行中";
    $("live-progress-fill").style.width = hasPct ? `${pct.toFixed(1)}%` : "15%";
    $("live-detail-line").textContent = live.detail || "批次模擬對局進行中…";

    const totalDone = Number(live.total_games_done || 0);
    $("live-kpi-total-games").textContent = totalDone.toLocaleString();
    const sDone = Number(live.stage_games_done || 0);
    const sTotal = live.stage_games_total;
    $("live-kpi-stage-games").textContent = (sTotal !== null && sTotal !== undefined && Number(sTotal) > 0)
      ? `${sDone.toLocaleString()} / ${Number(sTotal).toLocaleString()}`
      : (sDone > 0 ? sDone.toLocaleString() : "—");
    const rate = Number(live.games_per_sec || 0);
    $("live-kpi-rate").textContent = rate > 0 ? `${rate.toFixed(1)} 場/秒` : "—";
    $("live-kpi-eta").textContent = live.finished ? "完成" : fmtEta(live.stage_eta_s);
  }

  function renderLiveLeadingDeck(live) {
    const ld = live && live.leading_deck ? live.leading_deck : null;
    const meta = $("live-deck-meta");
    const diffBox = $("live-diff-chips");
    const deckBody = $("live-deck-tbody");
    const matchBody = $("live-matchup-tbody");
    const copyBtn = $("btn-copy-live-deck");
    clear(diffBox);
    clear(deckBody);
    clear(matchBody);
    if (!ld) {
      meta.textContent = "尚無世代紀錄";
      state.liveDeckSimText = "";
      copyBtn.disabled = true;
      return;
    }
    state.liveDeckSimText = ld.sim_text || "";
    copyBtn.disabled = !state.liveDeckSimText;
    const wrTxt = ld.weighted_wr !== null && ld.weighted_wr !== undefined
      ? ` · WR ${fmtPct(ld.weighted_wr, 2)}${ld.weighted_se !== null && ld.weighted_se !== undefined ? ` (±${(Number(ld.weighted_se) * 100).toFixed(1)}%)` : ""}`
      : "";
    const genTxt = ld.gen !== null && ld.gen !== undefined ? ` G${ld.gen}` : "";
    meta.textContent = `${ld.deck_id || ld.leader} · ${ld.stage || ""}${genTxt}${wrTxt}`;

    const diff = ld.diff_vs_human;
    if (diff && diff.has_baseline) {
      (diff.added || []).slice(0, 6).forEach((it) => {
        diffBox.appendChild(el("span", { class: "diff-chip add", title: it.name }, `+${it.delta} ${it.card_id}`));
      });
      (diff.changed || []).slice(0, 6).forEach((it) => {
        const sign = it.delta > 0 ? "+" : "";
        diffBox.appendChild(el("span", { class: "diff-chip chg", title: it.name }, `${it.card_id} ${it.from_qty}→${it.to_qty} (${sign}${it.delta})`));
      });
      (diff.removed || []).slice(0, 6).forEach((it) => {
        diffBox.appendChild(el("span", { class: "diff-chip rem", title: it.name }, `${it.delta} ${it.card_id}`));
      });
      if (!(diff.added || []).length && !(diff.changed || []).length && !(diff.removed || []).length) {
        diffBox.appendChild(el("span", { class: "chip" }, "與上位基準完全相同"));
      }
    }

    (ld.card_rows || []).forEach((r) => {
      const tr = el("tr");
      tr.append(
        el("td", { class: "num mono" }, `${r.qty}×`),
        el("td", {}, `${r.card_id} ${r.name}`),
        el("td", { class: "num" }, r.cost ?? "—"),
        el("td", { class: "num" }, r.counter !== null && r.counter !== undefined ? r.counter : "—"),
      );
      deckBody.appendChild(tr);
    });

    (ld.per_matchup || []).forEach((m) => {
      const tr = el("tr");
      const nameTd = el("td");
      nameTd.appendChild(document.createTextNode(`${m.opponent_name} `));
      if (m.is_mirror) nameTd.appendChild(el("span", { class: "chip warn" }, "Mirror"));
      tr.append(
        nameTd,
        el("td", { class: "num" }, fmtPct(m.weight)),
        el("td", { class: "num" }, String(m.games || 0)),
        el("td", { class: "num mono" }, fmtPct(m.win_rate)),
        el("td", { class: "num mono" }, m.p1_games ? fmtPct(m.p1_win_rate) : "—"),
        el("td", { class: "num mono" }, m.p2_games ? fmtPct(m.p2_win_rate) : "—"),
      );
      matchBody.appendChild(tr);
    });
  }

  const ACTION_LABELS = {
    play: "打出",
    attack: "攻擊",
    counter: "反擊",
    activate: "發動",
    block: "阻擋",
    attach: "貼 DON",
    effect: "效果",
    mulligan: "起手",
    pass: "過回合",
    other: "行動",
  };

  function renderReplayTimeline(container, metaBox, tl) {
    clear(metaBox);
    clear(container);
    container.classList.remove("hidden");
    const m = tl.meta || {};
    const outcome = m.won === true ? "勝" : (m.won === false ? "敗" : "—");
    metaBox.append(
      el("span", { class: m.won ? "chip ok" : "chip warn" }, `AI ${outcome} (${(m.cand_seat || "p1").toUpperCase()})`),
      el("span", { class: "chip" }, `P1: ${m.p1_leader || m.p1_deck || "?"}`),
      el("span", { class: "chip" }, `P2: ${m.p2_leader || m.p2_deck || "?"}`),
      el("span", { class: "chip" }, `共 ${m.total_turns || 0} 回合 / ${m.total_decisions || 0} 決策`),
    );
    const c = tl.counts || {};
    if (c.play || c.attack || c.counter) {
      metaBox.appendChild(el("span", { class: "chip" }, `打出 ${c.play || 0} · 攻擊 ${c.attack || 0} · 反擊 ${c.counter || 0} · 阻擋 ${c.block || 0}`));
    }
    if (m.truncated) {
      metaBox.appendChild(el("span", { class: "chip warn" }, "僅顯示前段動作"));
    }

    const turns = tl.turns || [];
    if (!turns.length) {
      container.appendChild(el("p", { class: "muted" }, "無動作紀錄。"));
      return;
    }
    turns.forEach((t) => {
      const blk = el("div", { class: "turn-block" });
      blk.appendChild(el("div", { class: "turn-header" }, `回合 ${t.turn}`));
      (t.actions || []).forEach((a) => {
        const row = el("div", { class: a.is_cand ? "action-row is-cand" : "action-row" });
        const seatTxt = `${(a.player || "?").toUpperCase()}${a.is_cand ? "*" : ""}`;
        const badgeLbl = ACTION_LABELS[a.kind] || a.kind || "行動";
        row.append(
          el("span", { class: "mono muted" }, seatTxt),
          el("span", { class: `act-badge ${a.kind || "other"}` }, badgeLbl),
          el("span", {}, a.text || ""),
        );
        blk.appendChild(row);
      });
      container.appendChild(blk);
    });
  }

  async function loadReplayTimeline(runName, scope, filename, leader, targetContainer, targetMeta) {
    if (!runName || !filename) return;
    clear(targetContainer);
    targetContainer.classList.remove("hidden");
    targetContainer.appendChild(el("p", { class: "muted" }, "載入戰報中…"));
    try {
      const qs = new URLSearchParams({ scope, file: filename });
      if (leader) qs.set("leader", leader);
      const tl = await apiJson(`/api/runs/${encodeURIComponent(runName)}/replay-timeline?${qs.toString()}`);
      renderReplayTimeline(targetContainer, targetMeta, tl);
    } catch (err) {
      clear(targetContainer);
      targetContainer.appendChild(el("p", { class: "muted" }, `載入戰報失敗：${err.message}`));
    }
  }

  function renderLiveReplays(st) {
    const live = st.live || {};
    const replays = Array.isArray(live.live_replays) ? live.live_replays : [];
    const runName = live.run_name || st.run_name || "";
    const activeLeader = live.active_leader || "";
    state.liveRunName = runName;
    state.liveActiveLeader = activeLeader;
    const sel = $("select-live-replay");
    const reloadBtn = $("btn-load-live-replay");
    const dlBtn = $("btn-download-live-replay");

    const key = `${runName}|${activeLeader}|${replays.map((r) => r.filename).join(",")}`;
    if (key !== state.liveReplayKey) {
      state.liveReplayKey = key;
      const prev = state.selectedLiveReplay;
      clear(sel);
      if (!replays.length) {
        sel.appendChild(el("option", { value: "" }, "尚無中途抽樣回放"));
        sel.disabled = true;
        reloadBtn.disabled = true;
        dlBtn.disabled = true;
        state.selectedLiveReplay = "";
        state.lastAutoReplay = "";
        clear($("live-replay-meta"));
        const tlBox = $("live-replay-timeline");
        clear(tlBox);
        tlBox.appendChild(el("p", { class: "muted" }, "等待 Stage 1 演化中途或階段完成後自動錄製抽樣對局…"));
        return;
      }
      sel.disabled = false;
      reloadBtn.disabled = false;
      dlBtn.disabled = false;
      replays.forEach((r) => {
        const resTxt = r.won ? "勝" : "敗";
        sel.appendChild(
          el("option", { value: r.filename }, `${r.label || r.stage} · vs ${r.opponent_name} (${(r.cand_seat || "p1").toUpperCase()} ${resTxt}, ${r.turns}T)`)
        );
      });
      const newest = replays[0].filename;
      const chosen = prev && replays.some((r) => r.filename === prev) ? prev : newest;
      sel.value = chosen;
      state.selectedLiveReplay = chosen;
      if (runName && newest !== state.lastAutoReplay && chosen === newest) {
        state.lastAutoReplay = newest;
        loadReplayTimeline(runName, "live", newest, activeLeader, $("live-replay-timeline"), $("live-replay-meta"));
      }
    }
  }

  async function pollRunStatus() {
    clearTimeout(state.pollTimer);
    if (state.pollInFlight) return;
    state.pollInFlight = true;
    try {
      const st = await apiJson("/api/runs/status");
      state.pollFailCount = 0;
      state.lastRunStatus = st.status || "idle";
      $("monitor-status-text").textContent = st.status || "idle";
      $("monitor-meta-line").textContent = st.run_name
        ? `${st.run_name} · ${st.mode || "single"} · 經過 ${Math.round(st.elapsed_s || 0)} 秒${st.exit_code !== null && st.exit_code !== undefined ? ` · exit ${st.exit_code}` : ""}`
        : "尚無進行中的任務";
      $("btn-stop-run").disabled = st.status !== "running";

      const strip = $("stage-strip");
      clear(strip);
      (st.stages || []).forEach((sg) => {
        const cls = sg.done ? "stage-pill done" : (sg.active ? "stage-pill active" : "stage-pill");
        const prefix = sg.done ? "✓ " : (sg.active ? "▶ " : "○ ");
        strip.appendChild(el("div", { class: cls }, `${prefix}${sg.label}`));
      });

      renderLiveProgress(st.live);
      renderLiveLeadingDeck(st.live);
      renderLiveReplays(st);
      renderEvolutionSvg($("live-evo-svg"), st.history || []);
      const logBox = $("monitor-log-box");
      logBox.textContent = (st.logs && st.logs.length) ? st.logs.join("\n") : "尚無日誌輸出...";
      logBox.scrollTop = logBox.scrollHeight;

      if (st.status === "running" || st.status === "stopping") schedulePoll(2000);
    } catch {
      state.pollFailCount += 1;
      if (state.lastRunStatus === "running" || state.lastRunStatus === "stopping") {
        if (state.pollFailCount >= 2) {
          $("live-detail-line").textContent = `連線暫時中斷，自動重試中（第 ${state.pollFailCount} 次）…`;
        }
        schedulePoll(Math.min(10000, 2000 * state.pollFailCount));
      }
    } finally {
      state.pollInFlight = false;
    }
  }

  // Results
  function fmtSignedPct(v, digits = 2) {
    if (v === null || v === undefined) return "—";
    const n = Number(v);
    if (!Number.isFinite(n)) return "—";
    const pct = n * 100;
    return `${pct >= 0 ? "+" : ""}${pct.toFixed(digits)}%`;
  }

  function populateCompareSelect(runs, activeRunName) {
    const cmpSel = $("select-compare-run");
    if (!cmpSel) return;
    const prev = cmpSel.value;
    clear(cmpSel);
    const eligible = runs.filter(
      (r) =>
        r.mode === "single"
        && r.has_summary !== false
        && (r.has_summary === true || r.has_dashboard || (r.heldout_wr !== null && r.heldout_wr !== undefined)),
    );
    eligible.forEach((r) => {
      const wr = r.heldout_wr !== null && r.heldout_wr !== undefined ? ` (${fmtPct(r.heldout_wr)})` : "";
      cmpSel.appendChild(el("option", { value: r.run_name }, `${r.run_name} · ${r.leader || "?"}${wr}`));
    });
    if (!eligible.length) {
      cmpSel.appendChild(el("option", { value: "" }, "（無已完成單領航實驗）"));
      cmpSel.disabled = true;
      return;
    }
    cmpSel.disabled = false;
    if (prev && eligible.some((r) => r.run_name === prev)) cmpSel.value = prev;
    else {
      const other = eligible.find((r) => r.run_name !== activeRunName);
      cmpSel.value = other ? other.run_name : eligible[0].run_name;
    }
  }

  async function refreshRunsList() {
    try {
      const data = await apiJson("/api/runs/list");
      const runs = data.runs || [];
      state.runsList = runs;
      const sel = $("select-saved-run");
      const prev = sel.value;
      clear(sel);
      runs.forEach((r) => {
        const wr = r.heldout_wr !== null && r.heldout_wr !== undefined ? ` (${fmtPct(r.heldout_wr)})` : "";
        sel.appendChild(el("option", { value: r.run_name }, `${r.run_name} · ${r.mode === "multi" ? "多領航" : (r.leader || "?")}${wr}`));
      });
      if (runs.length) {
        sel.value = runs.some((r) => r.run_name === prev) ? prev : runs[0].run_name;
        populateCompareSelect(runs, sel.value);
        await loadSavedRun(sel.value);
      } else {
        populateCompareSelect([], "");
      }
    } catch (err) {
      toast(`讀取實驗清單失敗：${err.message}`);
    }
  }

  async function loadSavedRun(runName) {
    if (!runName) return;
    try {
      const payload = await apiJson(`/api/runs/${encodeURIComponent(runName)}/summary`);
      renderResults(payload);
    } catch {
      $("results-empty").classList.remove("hidden");
      $("results-content").classList.add("hidden");
      $("btn-deepen-run").disabled = true;
    }
  }

  async function runCompareSelected() {
    const runA = $("select-compare-run").value;
    const runB = $("select-saved-run").value;
    if (!runA || !runB) {
      toast("請先選擇要對比的兩份實驗");
      return;
    }
    try {
      const qs = new URLSearchParams({ run_a: runA, run_b: runB });
      const data = await apiJson(`/api/runs/compare?${qs.toString()}`);
      renderCompareCard(data);
    } catch (err) {
      toast(`並排對比失敗：${err.message}`);
    }
  }

  function renderCompareCard(data) {
    const card = $("results-compare-card");
    card.classList.remove("hidden");
    $("btn-close-compare").classList.remove("hidden");
    $("compare-title-text").textContent = `${data.run_a} (A) vs ${data.run_b} (B)`;

    const warnBox = $("compare-result");
    if (warnBox) {
      clear(warnBox);
      if (data.leader_a && data.leader_b && data.leader_a !== data.leader_b) {
        warnBox.classList.remove("hidden");
        warnBox.appendChild(
          el("span", { class: "chip warn" }, `⚠ 注意：兩份實驗領航不同（${data.leader_a} vs ${data.leader_b}），勝率與牌表差異僅供參考。`),
        );
      } else {
        warnBox.classList.add("hidden");
      }
    }

    const kpis = $("compare-kpi-strip");
    clear(kpis);
    kpis.append(
      kpiCard(
        "Held-out WR Δ (B−A)",
        fmtSignedPct(data.heldout_wr_delta, 2),
        `${fmtPct(data.heldout_wr_a, 2)} → ${fmtPct(data.heldout_wr_b, 2)}`,
      ),
      kpiCard(
        "vs 人類基準 Δ",
        `${fmtSignedPct(data.human_delta_a, 2)} → ${fmtSignedPct(data.human_delta_b, 2)}`,
        "A / B 對上位基準表現",
      ),
      kpiCard(
        "卡種數 A → B",
        `${data.unique_cards_a ?? "—"} → ${data.unique_cards_b ?? "—"}`,
        `牌組重疊 ${fmtPct(data.overlap_pct, 1)} (${data.shared_cards ?? 0}/50)`,
      ),
      kpiCard(
        "盲測勝率 A → B",
        `${fmtPct(data.blind_wr_a, 2)} → ${fmtPct(data.blind_wr_b, 2)}`,
        "未見變體泛化能力",
      ),
    );

    const diffBox = $("compare-diff-chips");
    clear(diffBox);
    const added = data.added || [];
    const changed = data.changed || [];
    const removed = data.removed || [];
    added.forEach((it) => {
      diffBox.appendChild(el("span", { class: "diff-chip add", title: it.name }, `+${it.delta} ${it.card_id}`));
    });
    changed.forEach((it) => {
      const sign = it.delta > 0 ? "+" : "";
      diffBox.appendChild(el("span", { class: "diff-chip chg", title: it.name }, `${it.card_id} ${it.copies_a}→${it.copies_b} (${sign}${it.delta})`));
    });
    removed.forEach((it) => {
      diffBox.appendChild(el("span", { class: "diff-chip rem", title: it.name }, `${it.delta} ${it.card_id}`));
    });
    if (!added.length && !changed.length && !removed.length) {
      diffBox.appendChild(el("span", { class: "chip" }, "兩份冠軍牌表完全相同"));
    }

    const tbody = $("compare-matchup-tbody");
    clear(tbody);
    (data.matchup_deltas || []).forEach((m) => {
      const tr = el("tr");
      const d = m.delta_wr;
      const dCls = d === null || d === undefined ? "num mono" : (d > 0.0005 ? "num mono delta-pos" : (d < -0.0005 ? "num mono delta-neg" : "num mono"));
      tr.append(
        el("td", {}, m.opponent_name || m.opponent_id || "?"),
        el("td", { class: "num mono" }, fmtPct(m.wr_a)),
        el("td", { class: "num mono" }, fmtPct(m.wr_b)),
        el("td", { class: dCls }, fmtSignedPct(d, 2)),
      );
      tbody.appendChild(tr);
    });
  }

  const AUDIT_STATUS_META = {
    ok: { cls: "chip xs ok", label: "正常" },
    no_specialist: { cls: "chip xs warn", label: "無專精" },
    weak_opponent_warning: { cls: "chip xs bad", label: "弱對手警示" },
    hard_matchup: { cls: "chip xs warn", label: "劣勢對局" },
  };

  function renderOppAuditCard(s) {
    const card = $("res-opp-audit-card");
    const audit = s.validation?.opponent_audit || s.opponent_audit;
    const counter = s.validation?.counter_adaptation || s.counter_adaptation;
    const auditRows = Array.isArray(audit?.rows) ? audit.rows : [];
    const counterRows = Array.isArray(counter?.rows) ? counter.rows : [];
    if (!auditRows.length && !counterRows.length) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");

    const badge = $("res-opp-audit-badge");
    if (audit && audit.total_opponents) {
      badge.className = audit.all_specialists ? "chip ok" : "chip warn";
      badge.textContent = `${audit.specialist_count}/${audit.total_opponents} 專精`;
    } else {
      badge.className = "chip";
      badge.textContent = `反制測試 ${counterRows.length} 位`;
    }

    const auditWrap = $("res-opp-audit-wrap");
    const tbody = $("res-opp-audit-tbody");
    clear(tbody);
    if (auditRows.length) {
      auditWrap.classList.remove("hidden");
      auditRows.forEach((r) => {
        const tr = el("tr");
        const stMeta = AUDIT_STATUS_META[r.status] || { cls: "chip xs", label: r.status || "—" };
        const specTd = el("td");
        specTd.appendChild(el("span", { class: r.has_specialist ? "chip xs ok" : "chip xs warn" }, r.has_specialist ? "專精 v74" : "通用 AI"));
        const stTd = el("td");
        stTd.appendChild(el("span", { class: stMeta.cls }, stMeta.label));
        tr.append(
          el("td", {}, `${r.opponent_name || r.opponent_id} (${r.leader || ""})`),
          el("td", { class: "num" }, fmtPct(r.weight)),
          specTd,
          el("td", { class: "num mono" }, fmtPct(r.human_wr)),
          el("td", { class: "num mono" }, fmtPct(r.champ_wr)),
          el("td", { class: "num" }, String(r.games || 0)),
          stTd,
        );
        tbody.appendChild(tr);
      });
    } else {
      auditWrap.classList.add("hidden");
    }

    const counterWrap = $("res-counter-adapt-wrap");
    const cBody = $("res-counter-adapt-tbody");
    clear(cBody);
    if (counterRows.length) {
      counterWrap.classList.remove("hidden");
      counterRows.forEach((r) => {
        const tr = el("tr");
        const d = r.delta_wr;
        const dCls = d === null || d === undefined ? "num mono" : (d < -0.04 ? "num mono delta-neg" : (d > 0.005 ? "num mono delta-pos" : "num mono"));
        tr.append(
          el("td", {}, `${r.opponent_name || r.opponent_id} (${r.leader || ""})`),
          el("td", { class: "num mono" }, fmtPct(r.before_wr)),
          el("td", { class: "num mono" }, fmtPct(r.after_wr)),
          el("td", { class: dCls }, fmtSignedPct(d, 2)),
          el("td", { class: "num" }, String(r.games || 0)),
        );
        cBody.appendChild(tr);
      });
    } else {
      counterWrap.classList.add("hidden");
    }
  }

  function renderResults(payload) {
    state.resultsData = payload;
    $("results-empty").classList.add("hidden");
    $("results-content").classList.remove("hidden");

    const dashLink = $("link-open-dashboard");
    if (payload.has_dashboard && payload.run_name) {
      dashLink.href = `/api/runs/${encodeURIComponent(payload.run_name)}/dashboard`;
      dashLink.classList.remove("hidden");
    } else {
      dashLink.classList.add("hidden");
    }

    const isMulti = payload.mode === "multi" || Array.isArray(payload.summary?.leaders);
    $("btn-deepen-run").disabled = isMulti || !payload.run_name;
    $("results-single-charts").classList.toggle("hidden", isMulti);
    $("res-matchup-card").classList.toggle("hidden", isMulti);
    $("res-attr-card").classList.toggle("hidden", isMulti);
    $("res-replays-card").classList.toggle("hidden", isMulti);
    $("res-multi-card").classList.toggle("hidden", !isMulti);
    if (isMulti) $("res-opp-audit-card").classList.add("hidden");

    const kpis = $("results-kpi-strip");
    clear(kpis);
    if (isMulti) {
      const ms = payload.summary;
      const leaders = ms.leaders || [];
      kpis.append(
        kpiCard("領航數", String(leaders.length), `賽制: ${ms.format_name || "standard"}`),
        kpiCard("動態 Meta 輪次", String(ms.dynamic_meta_rounds || 1), `目標: ${ms.objective || "weighted"}`),
        kpiCard("Preset", ms.preset || "—", payload.run_name || "匯入報表"),
      );
      renderMultiTable(ms);
      return;
    }

    const s = payload.summary;
    const champVal = (s.validation || {}).champion || {};
    const vsH = (s.validation || {}).vs_human_paired;
    const tvb = (s.validation || {}).train_vs_blind || s.train_vs_blind;
    const tvbGap = tvb ? (tvb.gap ?? tvb.generalization_gap ?? tvb.delta_wr ?? (tvb.drop !== undefined ? -Number(tvb.drop) : null)) : null;
    const tvbGapNum = tvbGap !== null && tvbGap !== undefined ? Number(tvbGap) : NaN;
    const tvbOverfit = Boolean(tvb && (tvb.overfit_warning || tvb.warning || (Number.isFinite(tvbGapNum) && tvbGapNum >= 0.05)));
    const tvbVal = tvb
      ? (Number.isFinite(tvbGapNum) ? fmtSignedPct(tvbGapNum, 2) : fmtPct(tvb.blind_wr, 2))
      : "—";
    const tvbSub = tvb
      ? `訓練 ${fmtPct(tvb.train_wr, 1)} · 盲測 ${fmtPct(tvb.blind_wr, 1)}${tvbOverfit ? " · ⚠ 過擬合警示" : ""}`
      : "未啟用未見變體盲測";
    const audit = (s.validation || {}).opponent_audit || s.opponent_audit;
    const auditVal = audit && audit.total_opponents
      ? `${audit.specialist_count}/${audit.total_opponents} 專精`
      : "—";
    const auditSub = audit && audit.total_opponents
      ? (audit.all_specialists ? "全部對手具專精 v74 AI" : `含 ${audit.total_opponents - audit.specialist_count} 位通用 AI`)
      : "無對手體檢資料";

    kpis.append(
      kpiCard("領航 / 冠軍", s.leader_name || s.leader || "—", s.champion_id || "—"),
      kpiCard("Held-out Meta 勝率", fmtPct(champVal.weighted_wr, 2), `±${fmtPct(champVal.weighted_se, 2)} SE · n=${champVal.total_games || 0}`),
      kpiCard("vs 人類上位表", vsH ? fmtSignedPct(vsH.delta_wr, 2) : "—", vsH ? `z = ${fmtZ(vsH.z_score, 2)} (${vsH.n_pairs} 對局)` : "無基準表"),
      kpiCard("Stage-2 LoRA", s.promoted_adapter ? "已升級" : "保留基準", `模式: ${s.search_mode || "hybrid_bandit"} / ${s.objective || "weighted"}`),
      kpiCard("訓練 vs 盲測落差", tvbVal, tvbSub),
      kpiCard("專精對手覆蓋", auditVal, auditSub),
    );

    renderEvolutionSvg($("res-evo-svg"), s.history || [], (s.validation?.human_baseline || {}).weighted_wr ?? null);
    renderCostCurveSvg($("res-curve-svg"), s.champion_profile?.curve || {}, s.human_diff?.human_profile?.curve || null);
    $("res-deck-id").textContent = s.champion_id || "";
    const deckText = payload.champion_deck_text || formatDeckFallback(s.leader, s.champion_cards);
    $("res-deck-text").textContent = deckText;
    $("btn-copy-champion-deck").onclick = () => copyText(deckText, "已複製冠軍 50 張牌表");

    renderOppAuditCard(s);
    renderMatchupTable();
    renderAttrTable();

    const repList = $("res-replay-list");
    clear(repList);
    clear($("res-replay-meta"));
    clear($("results-replay-viewer"));
    $("results-replay-viewer").classList.add("hidden");
    const reps = (s.validation && s.validation.replays) || [];
    if (!reps.length) {
      repList.appendChild(el("p", { class: "muted" }, "此實驗未擷取回放檔。"));
    } else {
      reps.forEach((r) => {
        const item = el("div", { class: "replay-item" });
        const meta = el("div");
        meta.appendChild(el("span", { class: r.won ? "chip ok" : "chip bad" }, r.won ? "WIN" : "LOSS"));
        meta.appendChild(el("span", { style: "margin-left:8px;font-weight:600" }, `${r.opponent_name} (${(r.cand_seat || "").toUpperCase()}, ${r.turns}T)`));
        item.appendChild(meta);
        if (payload.run_name) {
          const btns = el("div", { class: "toolbar-buttons", style: "margin-top:0" });
          const viewBtn = el("button", { type: "button", class: "btn-xs" }, "查看戰報");
          viewBtn.addEventListener("click", () => {
            loadReplayTimeline(
              payload.run_name,
              "final",
              r.filename,
              "",
              $("results-replay-viewer"),
              $("res-replay-meta"),
            );
          });
          btns.append(
            viewBtn,
            el("a", {
              class: "btn-xs",
              href: `/api/runs/${encodeURIComponent(payload.run_name)}/replays/${encodeURIComponent(r.filename)}`,
              download: r.filename,
            }, "下載 .jsonl"),
          );
          item.appendChild(btns);
        }
        repList.appendChild(item);
      });
    }
  }

  function kpiCard(label, value, sub) {
    const c = el("div", { class: "kpi-card" });
    c.append(el("div", { class: "kpi-label" }, label), el("div", { class: "kpi-value" }, value), el("div", { class: "kpi-sub" }, sub));
    return c;
  }

  function formatDeckFallback(leader, cards) {
    if (!leader || !cards) return "";
    const lines = [`1x${leader}`];
    Object.entries(cards).sort(([a], [b]) => a.localeCompare(b)).forEach(([k, v]) => lines.push(`${v}x${k}`));
    return lines.join("\n");
  }

  function renderMatchupTable() {
    const rows = [...((state.resultsData?.summary?.validation?.champion?.per_matchup) || [])];
    const { key, dir } = state.matchupSort;
    rows.sort((a, b) => {
      if (key === "opponent_name") {
        return String(a[key] ?? "").localeCompare(String(b[key] ?? "")) * dir;
      }
      const av = a[key] !== null && a[key] !== undefined && Number.isFinite(Number(a[key])) ? Number(a[key]) : -999;
      const bv = b[key] !== null && b[key] !== undefined && Number.isFinite(Number(b[key])) ? Number(b[key]) : -999;
      return (av - bv) * dir;
    });
    const tbody = $("res-matchup-tbody");
    clear(tbody);
    rows.forEach((m) => {
      const tr = el("tr");
      const nameTd = el("td");
      nameTd.appendChild(document.createTextNode(`${m.opponent_name} `));
      if (m.is_mirror) nameTd.appendChild(el("span", { class: "chip warn" }, "Mirror"));
      const wrTd = el("td", { class: "num" });
      const barWrap = el("div", { class: "wr-bar-cell" });
      const bar = el("div", { class: "wr-bar" });
      bar.appendChild(el("span", { style: `width:${Math.max(0, Math.min(100, (m.win_rate || 0) * 100)).toFixed(1)}%` }));
      barWrap.append(bar, el("span", { class: "mono" }, fmtPct(m.win_rate)));
      wrTd.appendChild(barWrap);
      tr.append(
        nameTd,
        el("td", { class: "num" }, fmtPct(m.weight)),
        el("td", { class: "num" }, String(m.games || 0)),
        wrTd,
        el("td", { class: "num" }, `${fmtPct(m.p1_win_rate)} (${m.p1_wins || 0}/${m.p1_games || 0})`),
        el("td", { class: "num" }, `${fmtPct(m.p2_win_rate)} (${m.p2_wins || 0}/${m.p2_games || 0})`),
      );
      tbody.appendChild(tr);
    });
  }

  const ROLE_CHIP_CLASS = {
    core: "chip xs ok",
    tech: "chip xs accent",
    flex: "chip xs",
    weak: "chip xs bad",
  };
  const ROLE_FALLBACK_LABEL = {
    core: "核心主力",
    tech: "特定對局 Tech",
    flex: "彈性卡位",
    weak: "可優化／反效果",
  };

  function renderAttrTable() {
    const q = $("res-attr-search").value.trim().toLowerCase();
    const roleFilter = state.attrRoleFilter || "all";
    const rows = [...((state.resultsData?.summary?.attribution_rows) || [])].filter((r) => {
      if (roleFilter !== "all" && r.role !== roleFilter) return false;
      if (!q) return true;
      return String(r.card_id || "").toLowerCase().includes(q) || String(r.name || "").toLowerCase().includes(q);
    });
    const { key, dir } = state.attrSort;
    rows.sort((a, b) => {
      if (key === "card_id" || key === "name" || key === "role") {
        const av = String(a[key] ?? "");
        const bv = String(b[key] ?? "");
        return av.localeCompare(bv) * dir;
      }
      const av = a[key] !== null && a[key] !== undefined && Number.isFinite(Number(a[key])) ? Number(a[key]) : -999;
      const bv = b[key] !== null && b[key] !== undefined && Number.isFinite(Number(b[key])) ? Number(b[key]) : -999;
      return (av - bv) * dir;
    });
    const tbody = $("res-attr-tbody");
    clear(tbody);
    rows.forEach((r) => {
      const tr = el("tr");
      const d = r.ablation_delta_wr;
      const roleTd = el("td");
      if (r.role) {
        roleTd.appendChild(
          el("span", { class: ROLE_CHIP_CLASS[r.role] || "chip xs" }, r.role_label_zh || ROLE_FALLBACK_LABEL[r.role] || r.role),
        );
      } else {
        roleTd.textContent = "—";
      }
      const topTd = el("td", { class: "top-matchup-cell" });
      if (r.top_matchup) {
        topTd.appendChild(document.createTextNode(`${r.top_matchup} `));
        if (r.top_matchup_delta !== null && r.top_matchup_delta !== undefined) {
          const tdCls = r.top_matchup_delta > 0.002 ? "mono delta-pos" : (r.top_matchup_delta < -0.002 ? "mono delta-neg" : "mono");
          topTd.appendChild(el("span", { class: tdCls }, fmtSignedPct(r.top_matchup_delta, 1)));
        }
      } else {
        topTd.textContent = "—";
      }
      tr.append(
        el("td", { class: "mono" }, r.card_id),
        el("td", {}, r.name),
        el("td", { class: "num" }, r.copies),
        roleTd,
        el("td", { class: "num mono" }, fmtSignedPct(d, 2)),
        el("td", { class: "num mono" }, fmtZ(r.ablation_z, 2)),
        topTd,
        el("td", { class: "num" }, fmtPct(r.opening_wr)),
        el("td", { class: "num" }, fmtPct(r.drawn_wr)),
        el("td", { class: "num" }, fmtPct(r.played_wr)),
        el("td", { class: "num" }, fmtPct(r.play_rate)),
      );
      tbody.appendChild(tr);
    });
  }

  function renderMultiTable(ms) {
    const tbody = $("res-multi-tbody");
    clear(tbody);
    (ms.leaders || []).forEach((l) => {
      const tr = el("tr");
      tr.append(
        el("td", {}, `${l.leader} ${l.leader_name || ""}`),
        el("td", { class: "mono" }, l.champion_id || "—"),
        el("td", { class: "num" }, fmtPct(l.heldout_wr, 2)),
        el("td", { class: "num" }, l.vs_human_delta !== null && l.vs_human_delta !== undefined ? `${l.vs_human_delta >= 0 ? "+" : ""}${(l.vs_human_delta * 100).toFixed(2)}%` : "—"),
      );
      const act = el("td");
      const cp = el("button", { type: "button", class: "btn-xs" }, "複製牌表");
      cp.addEventListener("click", () => copyText(l.champion_deck_text || "", `已複製 ${l.leader}`));
      act.appendChild(cp);
      tr.appendChild(act);
      tbody.appendChild(tr);
    });
    const wrap = $("res-h2h-wrap");
    clear(wrap);
    const h2h = ms.head_to_head;
    if (!h2h || (Array.isArray(h2h) && !h2h.length)) return;
    const leaders = (ms.leaders || []).map((l) => l.leader);
    const lookup = {};
    if (Array.isArray(h2h)) {
      h2h.forEach((x) => {
        const r = x.row_leader || x.row; const c = x.col_leader || x.col;
        lookup[`${r}|${c}`] = Number(x.wr ?? x.win_rate);
      });
    } else {
      Object.entries(h2h).forEach(([r, cols]) => {
        Object.entries(cols || {}).forEach(([c, val]) => {
          lookup[`${r}|${c}`] = typeof val === "number" ? val : Number(val.wr ?? val.win_rate);
        });
      });
    }
    const tbl = el("table", { class: "data-table", style: "margin-top:14px" });
    const thead = el("thead"); const hr = el("tr"); hr.appendChild(el("th", {}, "vs"));
    leaders.forEach((c) => hr.appendChild(el("th", { class: "num mono" }, c)));
    thead.appendChild(hr); tbl.appendChild(thead);
    const tb = el("tbody");
    leaders.forEach((r) => {
      const tr = el("tr"); tr.appendChild(el("td", { class: "mono" }, r));
      leaders.forEach((c) => {
        const td = el("td", { class: "heat-cell" });
        if (r === c) { td.textContent = "—"; }
        else {
          const v = lookup[`${r}|${c}`];
          if (Number.isFinite(v)) {
            td.textContent = fmtPct(v);
            const alpha = Math.min(0.42, Math.abs(v - 0.5) * 1.1);
            td.style.background = v >= 0.5 ? `rgba(21,115,71,${alpha.toFixed(2)})` : `rgba(180,35,24,${alpha.toFixed(2)})`;
          } else td.textContent = "—";
        }
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    tbl.appendChild(tb); wrap.appendChild(tbl);
  }

  // Event wiring
  async function init() {
    initTheme();
    document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
    document.querySelectorAll(".seg-btn[data-mode]").forEach((b) => b.addEventListener("click", () => {
      state.mode = b.dataset.mode;
      document.querySelectorAll(".seg-btn[data-mode]").forEach((x) => x.classList.toggle("active", x === b));
      $("single-leader-box").classList.toggle("hidden", state.mode !== "single");
      $("multi-leader-box").classList.toggle("hidden", state.mode !== "multi");
      if (state.mode === "multi" && state.resumeFromRun) {
        setDeepenMode("");
        toast("多領航模式不支援接力深化，已自動取消");
      }
      renderMetaSliders();
      updateCliPreview();
    }));

    // Upstream update panel events
    $("btn-upstream-check").addEventListener("click", checkUpstreamUpdates);
    $("btn-upstream-close").addEventListener("click", () => $("upstream-panel").classList.add("hidden"));
    $("btn-upstream-sync").addEventListener("click", startUpstreamSync);

    try {
      state.boot = await apiJson("/api/bootstrap");
      $("device-status").textContent = state.boot.device.cuda
        ? `GPU 就緒：${state.boot.device.name}`
        : `CPU 模式 (${state.boot.device.name})`;
      renderLocalUpstreamBadge(state.boot.upstream);
      populateLeaderSelects("", "leader-select");
      populateLeaderSelects("", "multi-leader-select");
      if (state.boot.leaders.some((l) => l.cardNumber === "OP18-060")) {
        state.selectedLeader = "OP18-060";
        $("leader-select").value = "OP18-060";
      }
      syncSelectedLeaderFromSelect();
      renderLeaderMeta();
      renderMultiChips();
      resetMetaForFormat();
    } catch (err) {
      $("device-status").textContent = `初始化失敗：${err.message}`;
    }

    try {
      const syncSt = await apiJson("/api/upstream/sync-status");
      if (syncSt && syncSt.status === "running") {
        $("upstream-panel").classList.remove("hidden");
        state.upstreamPollFailCount = 0;
        pollUpstreamSyncStatus();
      }
    } catch {
      /* ignore optional sync-status check on init */
    }

    $("leader-search").addEventListener("input", (e) => {
      populateLeaderSelects(e.target.value, "leader-select");
      syncSelectedLeaderFromSelect();
    });
    $("leader-select").addEventListener("change", () => {
      syncSelectedLeaderFromSelect();
    });
    $("multi-leader-search").addEventListener("input", (e) => populateLeaderSelects(e.target.value, "multi-leader-select"));
    $("btn-add-leader").addEventListener("click", () => {
      const id = $("multi-leader-select").value;
      if (id && !state.multiLeaders.includes(id)) {
        state.multiLeaders.push(id);
        renderMultiChips();
        updateCliPreview();
      }
    });
    $("btn-fill-top-leaders").addEventListener("click", () => {
      state.multiLeaders = ["OP09-042", "OP17-039", "OP18-021", "OP18-060"];
      renderMultiChips();
      updateCliPreview();
    });
    $("btn-add-meta-opp").addEventListener("click", () => {
      const id = $("select-add-meta-opp").value;
      if (!id) return;
      const l = leaderObj(id);
      if (!l || state.metaWeights.some((o) => o.leader === id)) return;
      state.metaWeights.push({
        id: `${l.cardNumber}#0`,
        name: `${l.name} (${shortColors(l.colors)})`,
        leader: l.cardNumber,
        weight: 0.05,
        hasSpecialist: Boolean(l.hasAdapter),
      });
      renderMetaSliders();
      populateAddMetaSelect();
      updateCliPreview();
      toast(`已加入對手 ${l.cardNumber} ${l.name}`);
    });
    $("btn-toggle-custom-opp").addEventListener("click", () => $("custom-opp-box").classList.toggle("hidden"));
    $("btn-parse-add-opp").addEventListener("click", parseAndAddCustomOpponent);
    $("btn-cancel-deepen").addEventListener("click", () => {
      setDeepenMode("");
      toast("已取消接力深化模式");
    });

    $("select-format").addEventListener("change", () => {
      if (state.resumeFromRun) {
        setDeepenMode("");
        toast("已切換賽制，已自動取消接力深化模式");
      }
      populateLeaderSelects($("leader-search").value, "leader-select");
      populateLeaderSelects($("multi-leader-search").value, "multi-leader-select");
      resetMetaForFormat();
      state.poolLeader = null;
      syncSelectedLeaderFromSelect();
    });
    $("select-objective").addEventListener("change", () => {
      updateAlphaFieldLabel();
      updateCliPreview();
    });
    $("input-alpha").addEventListener("input", () => { $("val-alpha").textContent = Number($("input-alpha").value).toFixed(2); updateCliPreview(); });
    $("input-mirror-weight").addEventListener("input", () => {
      $("val-mirror-weight").textContent = `${Math.round(Number($("input-mirror-weight").value) * 100)}%`;
      updateMetaPcts(); updateCliPreview();
    });
    $("chk-mirror").addEventListener("change", () => { updateMetaPcts(); updateCliPreview(); });
    $("btn-reset-meta").addEventListener("click", resetMetaForFormat);
    [
      "select-search-mode",
      "select-preset",
      "input-run-name",
      "input-seed",
      "input-batch-size",
      "input-dynamic-rounds",
      "input-allowed-sets",
      "input-max-set",
      "input-min-2k",
      "input-max-nonctr",
      "input-max-unique",
      "chk-ban-one-ofs",
      "chk-multi-variant",
      "chk-use-compile",
      "chk-counter-adapt",
      "chk-rerun-screening",
    ].forEach((id) => {
      const node = $(id);
      if (!node) return;
      node.addEventListener("input", updateCliPreview);
      node.addEventListener("change", updateCliPreview);
    });
    $("btn-copy-cli").addEventListener("click", () => copyText($("cli-preview").textContent, "已複製 CLI 指令"));
    $("btn-start-run").addEventListener("click", startRun);

    // Deck Lab events
    let poolSearchTimer = null;
    $("pool-search").addEventListener("input", () => {
      clearTimeout(poolSearchTimer);
      poolSearchTimer = setTimeout(renderPoolTable, 100);
    });
    ["pool-set", "pool-category", "pool-counter", "pool-sort"].forEach((id) => {
      const node = $(id);
      if (node) node.addEventListener("change", renderPoolTable);
    });
    $("btn-load-human-deck").addEventListener("click", () => {
      const l = leaderObj(state.selectedLeader);
      if (l && l.hasCommunityDeck && Object.keys(l.defaultDeck || {}).length > 0) {
        state.deckCards = { ...l.defaultDeck };
        renderPoolTable(); renderCurrentDeck(); validateCurrentDeck();
        toast("已載入上位基準牌表");
      } else {
        toast("此領航無上位基準牌表");
      }
    });
    $("btn-clear-deck").addEventListener("click", () => {
      state.deckCards = {};
      renderPoolTable(); renderCurrentDeck(); validateCurrentDeck();
    });
    $("btn-copy-deck-lab").addEventListener("click", () => {
      const lines = [`1x${state.selectedLeader}`];
      Object.entries(state.deckCards).sort(([a], [b]) => a.localeCompare(b)).forEach(([k, v]) => lines.push(`${v}x${k}`));
      copyText(lines.join("\n") + "\n", "已複製 50 張牌表");
    });
    $("btn-import-deck-toggle").addEventListener("click", () => $("deck-import-box").classList.toggle("hidden"));
    $("btn-import-cancel").addEventListener("click", () => $("deck-import-box").classList.add("hidden"));
    $("btn-import-apply").addEventListener("click", () => {
      const raw = $("deck-import-textarea").value;
      const cards = {};
      let leader = null;
      raw.split(/\r?\n/).forEach((line) => {
        const m = line.trim().match(/^(\d+)\s*x?\s*([A-Z0-9]+-[A-Z0-9]+)$/i);
        if (!m) return;
        const qty = Number(m[1]); const cid = m[2].toUpperCase();
        if (!leader && qty === 1) leader = cid;
        else cards[cid] = (cards[cid] || 0) + qty;
      });
      if (leader) {
        $("leader-search").value = "";
        populateLeaderSelects("", "leader-select");
        const sel = $("leader-select");
        if (Array.from(sel.options).some((opt) => opt.value === leader)) sel.value = leader;
        state.selectedLeader = leader;
        if (state.resumeFromRun) {
          setDeepenMode("");
          toast("匯入牌表切換領航，已自動取消接力深化模式");
        }
        renderLeaderMeta();
        renderMetaSliders();
      }
      state.deckCards = cards;
      state.poolLeader = null;
      $("deck-import-box").classList.add("hidden");
      updateCliPreview();
      loadPoolIfNeeded(true);
      toast("已匯入牌表");
    });

    // Monitor events
    $("btn-refresh-status").addEventListener("click", pollRunStatus);
    $("btn-stop-run").addEventListener("click", stopRun);
    $("btn-copy-live-deck").addEventListener("click", () => {
      if (state.liveDeckSimText) copyText(state.liveDeckSimText, "已複製當前領先 50 張牌表");
    });
    $("select-live-replay").addEventListener("change", (e) => {
      state.selectedLiveReplay = e.target.value;
      if (state.liveRunName && state.selectedLiveReplay) {
        loadReplayTimeline(
          state.liveRunName,
          "live",
          state.selectedLiveReplay,
          state.liveActiveLeader,
          $("live-replay-timeline"),
          $("live-replay-meta"),
        );
      }
    });
    $("btn-load-live-replay").addEventListener("click", () => {
      if (state.liveRunName && state.selectedLiveReplay) {
        loadReplayTimeline(
          state.liveRunName,
          "live",
          state.selectedLiveReplay,
          state.liveActiveLeader,
          $("live-replay-timeline"),
          $("live-replay-meta"),
        );
      }
    });
    $("btn-download-live-replay").addEventListener("click", () => {
      if (!state.liveRunName || !state.selectedLiveReplay) return;
      const qs = state.liveActiveLeader ? `?leader=${encodeURIComponent(state.liveActiveLeader)}` : "";
      const a = document.createElement("a");
      a.href = `/api/runs/${encodeURIComponent(state.liveRunName)}/live-replays/${encodeURIComponent(state.selectedLiveReplay)}${qs}`;
      a.download = state.selectedLiveReplay;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    });

    // Results events
    $("btn-refresh-runs").addEventListener("click", refreshRunsList);
    $("select-saved-run").addEventListener("change", (e) => loadSavedRun(e.target.value));
    $("btn-deepen-run").addEventListener("click", () => {
      const p = state.resultsData;
      if (!p || !p.run_name || p.mode === "multi") return;
      const s = p.summary || {};
      setDeepenMode(p.run_name, s.leader || null, s.format_name || null);
      switchTab("config");
      toast(`已設定接力深化：${p.run_name}`);
    });
    $("btn-compare-runs").addEventListener("click", runCompareSelected);
    $("btn-close-compare").addEventListener("click", () => {
      $("results-compare-card").classList.add("hidden");
      $("btn-close-compare").classList.add("hidden");
    });
    document.querySelectorAll(".role-filter-btn").forEach((btn) => btn.addEventListener("click", () => {
      state.attrRoleFilter = btn.dataset.role || "all";
      document.querySelectorAll(".role-filter-btn").forEach((x) => x.classList.toggle("active", x === btn));
      renderAttrTable();
    }));
    $("res-attr-search").addEventListener("input", renderAttrTable);
    $("res-matchup-table").querySelectorAll("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
      const k = th.dataset.sort;
      state.matchupSort = { key: k, dir: state.matchupSort.key === k ? -state.matchupSort.dir : -1 };
      renderMatchupTable();
    }));
    $("res-attr-table").querySelectorAll("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
      const k = th.dataset.sort;
      state.attrSort = { key: k, dir: state.attrSort.key === k ? -state.attrSort.dir : -1 };
      renderAttrTable();
    }));
    $("input-load-summary-file").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text());
        renderResults({ run_name: "", mode: Array.isArray(parsed.leaders) ? "multi" : "single", summary: parsed, has_dashboard: false });
        toast(`已載入 ${file.name}`);
      } catch (err) {
        toast(`JSON 解析失敗：${err.message}`);
      }
    });

    updateAlphaFieldLabel();
  }

  init();
})();
