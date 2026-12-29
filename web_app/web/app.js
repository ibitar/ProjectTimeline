/* ProjectTimeline — Frontend Jalon 2 (Plotly.js + API Python FastAPI)
 * Aucun calcul métier en JavaScript : les durées ouvrées, filtres, KPIs,
 * couleurs stables et dépendances proviennent de POST /api/compute.
 */

(function () {
  "use strict";

  const MARKER_MAP = {
    v: "triangle-down",
    "^": "triangle-up",
    o: "circle",
    s: "square",
    d: "diamond",
    D: "diamond",
    "*": "star",
    p: "pentagon",
    P: "pentagon",
    x: "x",
    X: "x",
    "+": "cross",
  };

  const MARKER_OPTIONS = [
    { value: "v", label: "v (Triangle bas)" },
    { value: "^", label: "^ (Triangle haut)" },
    { value: "o", label: "o (Cercle)" },
    { value: "s", label: "s (Carré)" },
    { value: "D", label: "D (Losange)" },
    { value: "*", label: "* (Étoile)" },
    { value: "P", label: "P (Pentagone)" },
    { value: "X", label: "X (Croix)" },
  ];

  const MS_PER_DAY = 86400000;
  const COMPUTE_DEBOUNCE_MS = 250;

  const state = {
    raw: {
      tasks: [],
      milestones: [],
      inputs: [],
      leave_zones: [],
      holidays: [],
      group_colors: {},
      meta: { source_name: "—" },
    },
    options: {
      inclusive_duration: true,
      selected_groups: [],
      search_query: "",
      show_today_line: true,
      today_date: todayIso(),
      today_label: "Aujourd'hui",
      today_color: "#dc2626",
      title: "Planning projet",
    },
    ui: {
      show_dependencies: true,
      show_inputs: true,
      ms_labels: "auto",
      dpi: 200,
      theme: loadSavedTheme(),
    },
    computed: null,
    computeController: null,
    computeTimer: null,
    activeRequests: 0,
  };

  /* ==================== Utilities ==================== */

  function todayIso() {
    const now = new Date();
    const y = now.getFullYear();
    const m = String(now.getMonth() + 1).padStart(2, "0");
    const d = String(now.getDate()).padStart(2, "0");
    return `${y}-${m}-${d}`;
  }

  function loadSavedTheme() {
    try {
      const saved = localStorage.getItem("pt_theme");
      return saved === "dark" ? "dark" : "light";
    } catch (_err) {
      return "light";
    }
  }

  function escapeText(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function hexToRgba(hex, alpha) {
    if (!hex || typeof hex !== "string") return `rgba(37,99,235,${alpha})`;
    const clean = hex.trim().replace("#", "");
    if (clean.length === 3) {
      const r = parseInt(clean[0] + clean[0], 16);
      const g = parseInt(clean[1] + clean[1], 16);
      const b = parseInt(clean[2] + clean[2], 16);
      return `rgba(${r},${g},${b},${alpha})`;
    }
    if (clean.length === 6) {
      const r = parseInt(clean.slice(0, 2), 16);
      const g = parseInt(clean.slice(2, 4), 16);
      const b = parseInt(clean.slice(4, 6), 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        return `rgba(${r},${g},${b},${alpha})`;
      }
    }
    return `rgba(37,99,235,${alpha})`;
  }

  function parseIsoDateMs(iso) {
    if (!iso) return NaN;
    const str = String(iso).slice(0, 10);
    const parsed = Date.parse(`${str}T00:00:00Z`);
    return Number.isFinite(parsed) ? parsed : NaN;
  }

  function formatDateFr(iso) {
    if (!iso) return "—";
    const s = String(iso).slice(0, 10);
    const parts = s.split("-");
    if (parts.length !== 3) return s;
    return `${parts[2]}/${parts[1]}/${parts[0]}`;
  }

  function byId(id) {
    return document.getElementById(id);
  }

  function setLoading(delta) {
    state.activeRequests = Math.max(0, state.activeRequests + delta);
    const bar = byId("loading-bar");
    if (bar) bar.hidden = state.activeRequests === 0;
  }

  function showToast(message, kind) {
    const container = byId("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = `toast ${kind === "error" ? "toast-error" : kind === "success" ? "toast-success" : ""}`;
    el.textContent = message;
    container.appendChild(el);
    window.setTimeout(() => {
      if (el.parentNode) el.parentNode.removeChild(el);
    }, 3200);
  }

  function renderAlerts(errors, warnings, infoMessage) {
    const container = byId("alert-container");
    if (!container) return;
    container.textContent = "";

    const addAlert = (text, cls) => {
      const div = document.createElement("div");
      div.className = `alert ${cls}`;
      div.textContent = text;
      container.appendChild(div);
    };

    if (infoMessage) addAlert(infoMessage, "alert-info");
    (errors || []).forEach((err) => addAlert(String(err), "alert-error"));
    (warnings || []).forEach((warn) => addAlert(String(warn), "alert-warning"));
  }

  function getThemeColors() {
    const dark = state.ui.theme === "dark";
    return {
      paperBg: dark ? "#1e293b" : "#ffffff",
      plotBg: dark ? "#162033" : "#ffffff",
      text: dark ? "#f1f5f9" : "#0f172a",
      muted: dark ? "#94a3b8" : "#64748b",
      grid: dark ? "rgba(148,163,184,0.18)" : "rgba(100,116,139,0.2)",
      line: dark ? "#334155" : "#cbd5e1",
      leaveFill: dark ? "rgba(148,163,184,0.18)" : "rgba(148,163,184,0.24)",
      leaveEdge: dark ? "rgba(148,163,184,0.5)" : "rgba(100,116,139,0.45)",
      depArrow: dark ? "#cbd5e1" : "#334155",
      inputColor: dark ? "#93c5fd" : "#1d4ed8",
    };
  }

  function applyTheme(theme) {
    state.ui.theme = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", state.ui.theme);
    const icon = byId("theme-icon");
    if (icon) icon.textContent = state.ui.theme === "dark" ? "☀️" : "🌙";
    try {
      localStorage.setItem("pt_theme", state.ui.theme);
    } catch (_err) {
      /* ignore storage errors */
    }
    if (state.computed) renderGantt(state.computed);
  }

  function buildPayload(extra) {
    return Object.assign(
      {
        tasks: state.raw.tasks,
        milestones: state.raw.milestones,
        inputs: state.raw.inputs,
        leave_zones: state.raw.leave_zones,
        holidays: state.raw.holidays,
        group_colors: state.raw.group_colors,
        options: {
          inclusive_duration: Boolean(state.options.inclusive_duration),
          selected_groups: Array.isArray(state.options.selected_groups) ? state.options.selected_groups : [],
          search_query: state.options.search_query || "",
          show_today_line: Boolean(state.options.show_today_line),
          today_date: state.options.today_date || todayIso(),
          today_label: state.options.today_label || "Aujourd'hui",
          today_color: state.options.today_color || "#dc2626",
          title: state.options.title || "Planning",
        },
      },
      extra || {}
    );
  }

  /* ==================== API Calls ==================== */

  async function apiFetchJson(url, options) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
      let detail = `Erreur serveur (${resp.status})`;
      try {
        const body = await resp.json();
        if (body && body.detail) detail = String(body.detail);
        else if (body && Array.isArray(body.errors) && body.errors.length) detail = body.errors.join(" • ");
      } catch (_err) {
        /* fallback message */
      }
      throw new Error(detail);
    }
    return resp.json();
  }

  function applyLoadedProject(data, fallbackLabel) {
    state.raw = {
      tasks: Array.isArray(data.tasks) ? data.tasks : [],
      milestones: Array.isArray(data.milestones) ? data.milestones : [],
      inputs: Array.isArray(data.inputs) ? data.inputs : [],
      leave_zones: Array.isArray(data.leave_zones) ? data.leave_zones : [],
      holidays: Array.isArray(data.holidays) ? data.holidays : [],
      group_colors: data.group_colors && typeof data.group_colors === "object" ? Object.assign({}, data.group_colors) : {},
      meta: data.meta && typeof data.meta === "object" ? data.meta : { source_name: fallbackLabel || "import" },
    };
    state.options.selected_groups = [];
    state.options.search_query = "";
    const searchEl = byId("opt-search");
    if (searchEl) searchEl.value = "";
    const srcBadge = byId("source-badge");
    if (srcBadge) srcBadge.textContent = `Source : ${state.raw.meta.source_name || fallbackLabel || "projet"}`;

    renderAllDataTables();
    renderAlerts([], data.warnings || []);
    scheduleCompute(true);
  }

  async function loadDemo() {
    setLoading(1);
    try {
      const data = await apiFetchJson("/api/demo");
      applyLoadedProject(data, "demo");
      showToast("Planning de démonstration chargé.", "success");
    } catch (err) {
      renderAlerts([`Impossible de charger la démonstration : ${err.message}`], []);
      showEmptyState("Backend indisponible", "Vérifiez que l'API Python est démarrée puis réessayez.");
    } finally {
      setLoading(-1);
    }
  }

  async function uploadFile(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    setLoading(1);
    try {
      const data = await apiFetchJson("/api/parse", { method: "POST", body: formData });
      applyLoadedProject(data, file.name);
      showToast(`Fichier importé : ${file.name}`, "success");
    } catch (err) {
      renderAlerts([`Échec de l'import : ${err.message}`], []);
      showToast("Échec de l'import.", "error");
    } finally {
      setLoading(-1);
      const input = byId("file-import");
      if (input) input.value = "";
    }
  }

  function scheduleCompute(immediate) {
    if (state.computeTimer) {
      window.clearTimeout(state.computeTimer);
      state.computeTimer = null;
    }
    if (immediate) {
      runCompute();
    } else {
      state.computeTimer = window.setTimeout(runCompute, COMPUTE_DEBOUNCE_MS);
    }
  }

  async function runCompute() {
    if (state.computeController) {
      state.computeController.abort();
    }
    const controller = new AbortController();
    state.computeController = controller;
    setLoading(1);

    try {
      const result = await apiFetchJson("/api/compute", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload()),
        signal: controller.signal,
      });

      if (controller.signal.aborted) return;
      state.computed = result;

      if (result.group_colors && typeof result.group_colors === "object") {
        Object.keys(result.group_colors).forEach((g) => {
          if (!(g in state.raw.group_colors)) {
            state.raw.group_colors[g] = result.group_colors[g];
          }
        });
      }

      renderAlerts(result.errors || [], result.warnings || []);
      renderKpis(result.kpis || {});
      renderGroupMultiselect(result.available_groups || [], result.group_colors || state.raw.group_colors);
      renderGroupColorsPanel(result.available_groups || [], result.group_colors || state.raw.group_colors);
      updateComputedDurationsInTable(result.tasks || []);
      renderGantt(result);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      renderAlerts([`Erreur de calcul : ${err.message}`], []);
    } finally {
      if (state.computeController === controller) {
        state.computeController = null;
      }
      setLoading(-1);
    }
  }

  async function exportFile(kind) {
    let url = "";
    let bodyObj = buildPayload();
    let fallbackName = "export";

    if (kind === "excel") {
      url = "/api/export/excel";
      fallbackName = "donnees.xlsx";
    } else if (kind === "csv") {
      url = "/api/export/csv";
      fallbackName = "planning.csv";
    } else if (kind === "png" || kind === "svg" || kind === "pdf") {
      url = "/api/export/image";
      bodyObj = buildPayload({ format: kind, dpi: Number(state.ui.dpi) || 200 });
      fallbackName = `planning.${kind}`;
    } else {
      return;
    }

    setLoading(1);
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyObj),
      });
      if (!resp.ok) {
        let msg = `Erreur export (${resp.status})`;
        try {
          const data = await resp.json();
          if (data && data.detail) msg = String(data.detail);
        } catch (_err) {
          /* ignore */
        }
        throw new Error(msg);
      }

      const blob = await resp.blob();
      const cd = resp.headers.get("Content-Disposition") || "";
      const match = cd.match(/filename="?([^"]+)"?/i);
      const filename = match ? match[1] : fallbackName;

      const objectUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objectUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);

      showToast(`Export prêt : ${filename}`, "success");
    } catch (err) {
      renderAlerts([`Échec de l'export ${kind.toUpperCase()} : ${err.message}`], []);
      showToast("Échec de l'export.", "error");
    } finally {
      setLoading(-1);
    }
  }

  /* ==================== KPIs & Filters ==================== */

  function renderKpis(kpis) {
    byId("kpi-tasks").textContent = kpis.n_tasks != null ? String(kpis.n_tasks) : "—";
    byId("kpi-milestones").textContent = kpis.n_ms != null ? String(kpis.n_ms) : "—";
    byId("kpi-leaves").textContent = kpis.n_leaves != null ? String(kpis.n_leaves) : "—";
    byId("kpi-period-label").textContent = kpis.period_label || "Période";
    byId("kpi-period").textContent = kpis.period_str || "—";
    byId("kpi-duration").textContent = kpis.total_workdays != null ? `${kpis.total_workdays} j.o.` : "—";
    byId("kpi-progress").textContent =
      kpis.weighted_progress != null && Number.isFinite(Number(kpis.weighted_progress))
        ? `${Math.round(Number(kpis.weighted_progress))} %`
        : "—";
  }

  function renderGroupMultiselect(availableGroups, groupColors) {
    const menu = byId("opt-groups-menu");
    const summary = byId("opt-groups-summary");
    if (!menu || !summary) return;

    const selected = state.options.selected_groups;
    summary.textContent =
      selected.length === 0
        ? "Tous les groupes"
        : selected.length === 1
        ? selected[0]
        : `${selected.length} groupes`;

    menu.textContent = "";
    if (!availableGroups.length) {
      const empty = document.createElement("div");
      empty.className = "multiselect-option";
      empty.textContent = "Aucun groupe";
      menu.appendChild(empty);
      return;
    }

    availableGroups.forEach((group) => {
      const label = document.createElement("label");
      label.className = "multiselect-option";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = selected.includes(group);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) {
          if (!state.options.selected_groups.includes(group)) {
            state.options.selected_groups.push(group);
          }
        } else {
          state.options.selected_groups = state.options.selected_groups.filter((g) => g !== group);
        }
        renderGroupMultiselect(availableGroups, groupColors);
        scheduleCompute(true);
      });

      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.backgroundColor = groupColors[group] || "#2563eb";

      const text = document.createElement("span");
      text.textContent = group;

      label.appendChild(checkbox);
      label.appendChild(swatch);
      label.appendChild(text);
      menu.appendChild(label);
    });
  }

  function renderGroupColorsPanel(availableGroups, groupColors) {
    const container = byId("group-colors-list");
    if (!container) return;
    container.textContent = "";

    const groups = Array.isArray(availableGroups) && availableGroups.length
      ? availableGroups
      : Object.keys(state.raw.group_colors || {});

    if (!groups.length) {
      const p = document.createElement("p");
      p.className = "card-desc";
      p.textContent = "Aucun groupe détecté dans les activités actuelles.";
      container.appendChild(p);
      return;
    }

    groups.forEach((group) => {
      const colorVal = state.raw.group_colors[group] || groupColors[group] || "#2563eb";

      const row = document.createElement("div");
      row.className = "color-row";

      const name = document.createElement("span");
      name.textContent = group;

      const controls = document.createElement("div");
      controls.className = "color-row-controls";

      const hexLabel = document.createElement("span");
      hexLabel.className = "color-hex";
      hexLabel.textContent = colorVal;

      const picker = document.createElement("input");
      picker.type = "color";
      picker.value = /^#[0-9a-fA-F]{6}$/.test(colorVal) ? colorVal : "#2563eb";
      picker.setAttribute("aria-label", `Couleur du groupe ${group}`);
      picker.addEventListener("input", () => {
        state.raw.group_colors[group] = picker.value;
        hexLabel.textContent = picker.value;
        scheduleCompute(false);
      });

      controls.appendChild(hexLabel);
      controls.appendChild(picker);
      row.appendChild(name);
      row.appendChild(controls);
      container.appendChild(row);
    });
  }

  /* ==================== Plotly Gantt Rendering ==================== */

  function truncateLabel(text, maxLen) {
    const s = String(text == null ? "" : text).trim();
    if (!s || s.length <= maxLen) return s;
    return `${s.slice(0, Math.max(1, maxLen - 1)).trimEnd()}…`;
  }

  function parseHexRgb(hex) {
    if (!hex || typeof hex !== "string") return null;
    const clean = hex.trim().replace("#", "");
    if (clean.length === 3) {
      const r = parseInt(clean[0] + clean[0], 16);
      const g = parseInt(clean[1] + clean[1], 16);
      const b = parseInt(clean[2] + clean[2], 16);
      return Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b) ? [r, g, b] : null;
    }
    if (clean.length === 6) {
      const r = parseInt(clean.slice(0, 2), 16);
      const g = parseInt(clean.slice(2, 4), 16);
      const b = parseInt(clean.slice(4, 6), 16);
      return Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b) ? [r, g, b] : null;
    }
    return null;
  }

  function darkenHex(hex, factor) {
    const rgb = parseHexRgb(hex);
    if (!rgb) return "#334155";
    const [r, g, b] = rgb;
    // Relative luminance: darken light colors (like yellow) more aggressively for crisp borders
    const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    const f = lum > 0.72 ? Math.min(factor, 0.58) : factor;
    const dr = Math.max(0, Math.min(255, Math.round(r * f)));
    const dg = Math.max(0, Math.min(255, Math.round(g * f)));
    const db = Math.max(0, Math.min(255, Math.round(b * f)));
    return `rgb(${dr},${dg},${db})`;
  }

  function renderGanttLegend(data, inputs, leaveZones, milestones) {
    const legendEl = byId("gantt-legend");
    if (!legendEl) return;
    legendEl.textContent = "";

    const groupColors = (data && data.group_colors) || state.raw.group_colors || {};
    const groupNames =
      Array.isArray(data && data.available_groups) && data.available_groups.length
        ? data.available_groups
        : Object.keys(groupColors);

    const addItem = (swatchClass, label, styleFn) => {
      const item = document.createElement("span");
      item.className = "legend-item";
      const sw = document.createElement("span");
      sw.className = swatchClass;
      if (styleFn) styleFn(sw);
      const txt = document.createElement("span");
      txt.textContent = label;
      item.appendChild(sw);
      item.appendChild(txt);
      legendEl.appendChild(item);
    };

    const addSep = () => {
      const sep = document.createElement("span");
      sep.className = "legend-sep";
      sep.setAttribute("aria-hidden", "true");
      legendEl.appendChild(sep);
    };

    let hasGroupItems = false;
    groupNames.forEach((g) => {
      const color = groupColors[g] || "#2563eb";
      addItem("legend-swatch", g, (sw) => {
        sw.style.backgroundColor = color;
        sw.style.borderColor = darkenHex(color, 0.72);
      });
      hasGroupItems = true;
    });

    const hasMetaItems =
      (milestones && milestones.length > 0) ||
      (inputs && inputs.length > 0) ||
      (leaveZones && leaveZones.length > 0) ||
      Boolean(data && data.today && data.today.visible);

    if (hasGroupItems && hasMetaItems) addSep();

    if (milestones && milestones.length > 0) {
      addItem("legend-swatch-milestone", "Jalons");
    }
    if (inputs && inputs.length > 0) {
      addItem("legend-swatch-input", "Inputs");
    }
    if (leaveZones && leaveZones.length > 0) {
      addItem("legend-swatch-leave", "Congés");
    }
    if (data && data.today && data.today.visible) {
      const todayColor = data.today.color || "#dc2626";
      const todayLabel = data.today.label || "Aujourd'hui";
      addItem("legend-swatch-today", todayLabel, (sw) => {
        sw.style.borderTopColor = todayColor;
      });
    }

    legendEl.hidden = !hasGroupItems && !hasMetaItems;
  }

  function resolveMilestoneLabelMode(msCount) {
    const mode = state.ui.ms_labels || "auto";
    if (mode === "auto") {
      return msCount > 6 ? "ids" : "short";
    }
    return mode;
  }

  function computeMilestoneLanes(milestones, xMinMs, xMaxMs) {
    const numLanes = milestones.length > 8 ? 4 : milestones.length > 4 ? 3 : 2;
    const span = Number.isFinite(xMaxMs - xMinMs) && xMaxMs > xMinMs ? xMaxMs - xMinMs : MS_PER_DAY * 30;
    const minGapMs = span * 0.085;
    const laneLastX = new Array(numLanes).fill(-Infinity);

    const indexed = milestones.map((ms, idx) => ({
      idx,
      ms,
      xMs: parseIsoDateMs(ms.start),
    }));
    indexed.sort((a, b) => {
      const ax = Number.isFinite(a.xMs) ? a.xMs : 0;
      const bx = Number.isFinite(b.xMs) ? b.xMs : 0;
      return ax - bx;
    });

    const lanes = new Array(milestones.length).fill(0);
    indexed.forEach((entry) => {
      let chosen = 0;
      let bestGap = -Infinity;
      for (let l = 0; l < numLanes; l++) {
        const gap = (Number.isFinite(entry.xMs) ? entry.xMs : 0) - laneLastX[l];
        if (gap >= minGapMs) {
          chosen = l;
          break;
        }
        if (gap > bestGap) {
          bestGap = gap;
          chosen = l;
        }
      }
      lanes[entry.idx] = chosen;
      laneLastX[chosen] = Number.isFinite(entry.xMs) ? entry.xMs : 0;
    });

    return { lanes, numLanes };
  }

  function showEmptyState(title, desc) {
    const chartEl = byId("gantt-chart");
    const emptyEl = byId("gantt-empty");
    const legendEl = byId("gantt-legend");
    const msLegendEl = byId("milestone-legend");
    if (legendEl) legendEl.hidden = true;
    if (msLegendEl) msLegendEl.hidden = true;
    if (chartEl) {
      chartEl.textContent = "";
      chartEl.hidden = true;
    }
    if (emptyEl) {
      emptyEl.hidden = false;
      const t = byId("empty-title");
      const d = byId("empty-desc");
      if (t) t.textContent = title;
      if (d) d.textContent = desc;
    }
  }

  function renderMilestoneLegend(milestones) {
    const container = byId("milestone-legend");
    if (!container) return;
    container.textContent = "";

    if (!Array.isArray(milestones) || milestones.length === 0) {
      container.hidden = true;
      return;
    }

    const sorted = milestones.slice().sort((a, b) => {
      const ax = parseIsoDateMs(a.start);
      const bx = parseIsoDateMs(b.start);
      if (Number.isFinite(ax) && Number.isFinite(bx) && ax !== bx) return ax - bx;
      return String(a.id || "").localeCompare(String(b.id || ""));
    });

    const heading = document.createElement("h3");
    heading.className = "milestone-legend-title";
    heading.textContent = `Jalons (${sorted.length})`;
    container.appendChild(heading);

    const grid = document.createElement("div");
    grid.className = "milestone-legend-grid";

    sorted.forEach((ms) => {
      const color = ms.color || "#f59e0b";
      const borderColor = darkenHex(color, 0.65);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "milestone-item";
      btn.title = "Afficher la fiche du jalon";
      btn.addEventListener("click", () => showInspector({ kind: "milestone", item: ms }));

      const marker = document.createElement("span");
      const m = String(ms.marker || "v").toLowerCase();
      let shapeClass = "ms-marker-diamond";
      if (m === "o") shapeClass = "ms-marker-circle";
      else if (m === "s") shapeClass = "ms-marker-square";
      marker.className = `ms-marker ${shapeClass}`;
      marker.style.backgroundColor = color;
      marker.style.borderColor = borderColor;

      const textWrap = document.createElement("span");
      textWrap.className = "ms-item-text";

      const code = document.createElement("span");
      code.className = "ms-item-code";
      code.textContent = ms.id || "—";

      const sep1 = document.createTextNode(" — ");

      const dateSpan = document.createElement("span");
      dateSpan.className = "ms-item-date";
      dateSpan.textContent = formatDateFr(ms.start);

      const sep2 = document.createTextNode(" — ");

      const titleSpan = document.createElement("span");
      titleSpan.textContent = ms.title || "Sans titre";

      textWrap.appendChild(code);
      textWrap.appendChild(sep1);
      textWrap.appendChild(dateSpan);
      textWrap.appendChild(sep2);
      textWrap.appendChild(titleSpan);

      if (ms.group) {
        const grp = document.createElement("span");
        grp.className = "ms-item-group";
        grp.textContent = ` (${ms.group})`;
        textWrap.appendChild(grp);
      }

      btn.appendChild(marker);
      btn.appendChild(textWrap);
      grid.appendChild(btn);
    });

    container.appendChild(grid);
    container.hidden = false;
  }

  function renderGantt(data) {
    const chartEl = byId("gantt-chart");
    const emptyEl = byId("gantt-empty");
    if (!chartEl || !emptyEl) return;

    const tasks = Array.isArray(data.tasks) ? data.tasks : [];
    const milestones = Array.isArray(data.milestones) ? data.milestones : [];
    const inputs = state.ui.show_inputs && Array.isArray(data.inputs) ? data.inputs : [];
    const leaveZones = Array.isArray(data.leave_zones) ? data.leave_zones : [];
    const dependencies = state.ui.show_dependencies && Array.isArray(data.dependencies) ? data.dependencies : [];

    if (!tasks.length && !milestones.length && !inputs.length) {
      showEmptyState(
        "Aucun élément ne correspond à la vue",
        "Modifiez vos filtres, ajoutez une activité dans l'onglet Données ou rechargez la démonstration."
      );
      return;
    }

    if (typeof window.Plotly === "undefined") {
      showEmptyState(
        "Plotly.js non chargé (mode hors ligne)",
        "La bibliothèque graphique CDN est inaccessible. Vos données restent éditables et les exports Excel, CSV, PNG, SVG et PDF fonctionnent via le serveur."
      );
      return;
    }

    chartEl.hidden = false;
    emptyEl.hidden = true;

    renderGanttLegend(data, inputs, leaveZones, milestones);
    renderMilestoneLegend(milestones);

    const theme = getThemeColors();
    const traces = [];
    const shapes = [];
    const annotations = [];

    // 1. Zones de congés (en arrière-plan)
    leaveZones.forEach((zone) => {
      const startMs = parseIsoDateMs(zone.start);
      const endMs = parseIsoDateMs(zone.end);
      if (!Number.isFinite(startMs) || !Number.isFinite(endMs)) return;
      const x1 = new Date(endMs + MS_PER_DAY).toISOString().slice(0, 10);
      shapes.push({
        type: "rect",
        xref: "x",
        yref: "paper",
        x0: String(zone.start).slice(0, 10),
        x1: x1,
        y0: 0,
        y1: 1,
        fillcolor: theme.leaveFill,
        line: { color: theme.leaveEdge, width: 1, dash: "dot" },
        layer: "below",
      });
      if (zone.label) {
        const midMs = startMs + (endMs + MS_PER_DAY - startMs) / 2;
        annotations.push({
          x: new Date(midMs).toISOString().slice(0, 10),
          y: 0.99,
          xref: "x",
          yref: "paper",
          text: escapeText(zone.label),
          showarrow: false,
          yanchor: "top",
          font: { size: 11, color: theme.muted },
        });
      }
    });

    // 2. Barres de tâches (fond translucide + superposition avancement)
    const yTickVals = [];
    const yTickText = [];
    let maxYLabelLen = 10;

    if (tasks.length) {
      const bgBases = [];
      const bgWidths = [];
      const bgYs = [];
      const bgColors = [];
      const bgLineColors = [];
      const bgHovers = [];
      const bgCustom = [];

      const progBases = [];
      const progWidths = [];
      const progYs = [];
      const progColors = [];
      const progLineColors = [];

      tasks.forEach((task, idx) => {
        const y = idx + 1;
        const startMs = parseIsoDateMs(task.start);
        const endMs = parseIsoDateMs(task.end);
        const spanMs = Number.isFinite(startMs) && Number.isFinite(endMs)
          ? Math.max(endMs - startMs, MS_PER_DAY * 0.5)
          : MS_PER_DAY;
        const progress = Math.max(0, Math.min(100, Number(task.progress) || 0));
        const color = task.color || "#2563eb";
        const borderColor = darkenHex(color, 0.72);
        const durText = task.duration_workdays != null ? `${task.duration_workdays} j.o.` : "—";
        const depsText = task.depends_on ? escapeText(task.depends_on) : "Aucune";
        const shortYLabel = truncateLabel(task.title || task.id, 38);

        maxYLabelLen = Math.max(maxYLabelLen, shortYLabel.length);
        yTickVals.push(y);
        yTickText.push(escapeText(shortYLabel));

        bgBases.push(String(task.start).slice(0, 10));
        bgWidths.push(spanMs);
        bgYs.push(y);
        bgColors.push(hexToRgba(color, 0.3));
        bgLineColors.push(borderColor);
        bgCustom.push({ kind: "task", item: task });
        bgHovers.push(
          `<b>${escapeText(task.title)}</b><br>` +
          `ID : ${escapeText(task.id)}<br>` +
          `Groupe : ${escapeText(task.group || "—")}<br>` +
          `Dates : ${formatDateFr(task.start)} → ${formatDateFr(task.end)}<br>` +
          `Durée ouvrée : ${durText}<br>` +
          `Avancement : ${Math.round(progress)} %<br>` +
          `Dépend de : ${depsText}`
        );

        if (progress > 0) {
          progBases.push(String(task.start).slice(0, 10));
          progWidths.push(spanMs * (progress / 100));
          progYs.push(y);
          progColors.push(color);
          progLineColors.push(borderColor);
        }

        // Étiquette durée à droite de la barre
        annotations.push({
          x: new Date(startMs + spanMs).toISOString().slice(0, 10),
          y: y,
          xref: "x",
          yref: "y",
          text: ` ${durText}`,
          xanchor: "left",
          yanchor: "middle",
          showarrow: false,
          font: { size: 10, color: theme.muted },
        });
      });

      traces.push({
        type: "bar",
        orientation: "h",
        name: "Activités",
        x: bgWidths,
        base: bgBases,
        y: bgYs,
        width: 0.56,
        marker: { color: bgColors, line: { color: bgLineColors, width: 1.25 } },
        hovertext: bgHovers,
        hoverinfo: "text",
        customdata: bgCustom,
        showlegend: false,
      });

      if (progWidths.length) {
        traces.push({
          type: "bar",
          orientation: "h",
          name: "Avancement",
          x: progWidths,
          base: progBases,
          y: progYs,
          width: 0.56,
          marker: { color: progColors, line: { color: progLineColors, width: 1 } },
          hoverinfo: "skip",
          showlegend: false,
        });
      }
    }

    // 3. Jalons (bande inférieure dédiée, tiges lollipops + sous-niveaux espacés)
    const xMin = data.x_range && data.x_range.min ? String(data.x_range.min).slice(0, 10) : undefined;
    const xMax = data.x_range && data.x_range.max ? String(data.x_range.max).slice(0, 10) : undefined;
    let msBottomY = 0.25;
    let msNumLanes = 0;

    if (milestones.length) {
      const xMinMs = parseIsoDateMs(xMin);
      const xMaxMs = parseIsoDateMs(xMax);
      const { lanes, numLanes } = computeMilestoneLanes(milestones, xMinMs, xMaxMs);
      msNumLanes = numLanes;
      const labelMode = resolveMilestoneLabelMode(milestones.length);
      const laneStep = 0.62;
      const topMsY = -0.2;
      const lowestMsY = topMsY - (numLanes - 1) * laneStep;
      const msCenterY = (topMsY + lowestMsY) / 2;
      msBottomY = lowestMsY - 0.58;

      const msX = [];
      const msY = [];
      const msSymbols = [];
      const msColors = [];
      const msLineColors = [];
      const msTexts = [];
      const msHovers = [];
      const msCustom = [];
      const msPos = [];

      milestones.forEach((ms, idx) => {
        const lane = lanes[idx];
        const xStr = String(ms.start).slice(0, 10);
        const y = topMsY - lane * laneStep;
        const msColor = ms.color || "#f59e0b";
        const msBorder = darkenHex(msColor, 0.65);
        const stemColor = darkenHex(msColor, 0.72);

        // Tige verticale d'ancrage vers la base de l'axe des dates
        shapes.push({
          type: "line",
          xref: "x",
          yref: "y",
          x0: xStr,
          x1: xStr,
          y0: msBottomY,
          y1: y,
          line: {
            dash: "dot",
            width: 1.2,
            color: stemColor,
          },
          opacity: 0.65,
          layer: "below",
        });

        msX.push(xStr);
        msY.push(y);
        msSymbols.push(MARKER_MAP[ms.marker] || "triangle-down");
        msColors.push(msColor);
        msLineColors.push(msBorder);

        let displayLabel = "";
        if (labelMode === "ids") {
          displayLabel = ms.id || truncateLabel(ms.title, 10);
        } else if (labelMode === "short") {
          displayLabel = truncateLabel(ms.title || ms.id, 20);
        } else if (labelMode === "full") {
          displayLabel = ms.title || ms.id;
        }
        msTexts.push(escapeText(displayLabel));
        msPos.push("top center");
        msCustom.push({ kind: "milestone", item: ms });
        msHovers.push(
          `<b>Jalon : ${escapeText(ms.title)}</b><br>` +
          `ID : ${escapeText(ms.id)}<br>` +
          `Groupe : ${escapeText(ms.group || "—")}<br>` +
          `Date : ${formatDateFr(ms.start)}<br>` +
          `Dépend de : ${ms.depends_on ? escapeText(ms.depends_on) : "Aucune"}`
        );
      });

      const msMode = labelMode === "none" ? "markers" : "markers+text";
      traces.push({
        type: "scatter",
        mode: msMode,
        name: "Jalons",
        x: msX,
        y: msY,
        marker: {
          size: 12,
          symbol: msSymbols,
          color: msColors,
          line: { width: 1.4, color: msLineColors },
        },
        text: msTexts,
        textposition: msPos,
        textfont: { size: 10, color: theme.text },
        hovertext: msHovers,
        hoverinfo: "text",
        customdata: msCustom,
        showlegend: false,
      });

      yTickVals.unshift(msCenterY);
      yTickText.unshift("Jalons");
    }

    // 4. Inputs (bande supérieure dédiée)
    const inputsY = tasks.length + 1.0;
    if (inputs.length) {
      const inX = [];
      const inY = [];
      const inTexts = [];
      const inHovers = [];
      const inCustom = [];

      inputs.forEach((inp, idx) => {
        const yOffset = idx % 2 === 0 ? 0 : 0.35;
        inX.push(String(inp.date).slice(0, 10));
        inY.push(inputsY + yOffset);
        inTexts.push(escapeText(truncateLabel(inp.label || "Input", 24)));
        inCustom.push({ kind: "input", item: inp });
        inHovers.push(`<b>Input : ${escapeText(inp.label)}</b><br>Date : ${formatDateFr(inp.date)}`);
      });

      traces.push({
        type: "scatter",
        mode: "markers+text",
        name: "Inputs",
        x: inX,
        y: inY,
        marker: { size: 10, symbol: "triangle-down", color: theme.inputColor },
        text: inTexts,
        textposition: "top center",
        textfont: { size: 10, color: theme.inputColor },
        hovertext: inHovers,
        hoverinfo: "text",
        customdata: inCustom,
        showlegend: false,
      });

      yTickVals.push(inputsY);
      yTickText.push("Inputs");
    }

    // 5. Flèches de dépendances fournies par l'API
    dependencies.forEach((dep) => {
      if (dep.from_date == null || dep.to_date == null) return;
      annotations.push({
        x: String(dep.to_date).slice(0, 10),
        y: Number(dep.to_y),
        ax: String(dep.from_date).slice(0, 10),
        ay: Number(dep.from_y),
        xref: "x",
        yref: "y",
        axref: "x",
        ayref: "y",
        showarrow: true,
        arrowhead: 2,
        arrowsize: 0.9,
        arrowwidth: 1.4,
        arrowcolor: theme.depArrow,
        opacity: 0.72,
      });
    });

    // 6. Ligne « Aujourd'hui »
    const today = data.today;
    if (today && today.visible && today.date) {
      const tDate = String(today.date).slice(0, 10);
      const tColor = today.color || "#dc2626";
      shapes.push({
        type: "line",
        xref: "x",
        yref: "paper",
        x0: tDate,
        x1: tDate,
        y0: 0,
        y1: 1,
        line: { color: tColor, width: 2, dash: "dash" },
      });
      if (today.label) {
        annotations.push({
          x: tDate,
          y: 1.02,
          xref: "x",
          yref: "paper",
          text: escapeText(today.label),
          showarrow: false,
          yanchor: "bottom",
          font: { size: 11, color: tColor },
        });
      }
    }

    const yMin = milestones.length ? msBottomY : 0.25;
    const yMax = inputs.length ? inputsY + 0.95 : Math.max(tasks.length, 1) + 0.75;
    const leftMargin = Math.min(290, Math.max(150, Math.round(maxYLabelLen * 6.8 + 26)));
    const chartHeight = Math.max(460, tasks.length * 38 + 150 + (msNumLanes > 1 ? (msNumLanes - 1) * 18 : 0));

    const layout = {
      title: {
        text: escapeText(state.options.title || "Planning projet"),
        font: { size: 18, color: theme.text },
        x: 0.01,
        xanchor: "left",
      },
      barmode: "overlay",
      height: chartHeight,
      margin: { l: leftMargin, r: 64, t: 58, b: 52 },
      paper_bgcolor: theme.paperBg,
      plot_bgcolor: theme.plotBg,
      font: { color: theme.text, family: "inherit" },
      hovermode: "closest",
      xaxis: {
        type: "date",
        range: xMin && xMax ? [xMin, xMax] : undefined,
        gridcolor: theme.grid,
        linecolor: theme.line,
        tickformat: "%d %b",
        showgrid: true,
      },
      yaxis: {
        range: [yMin, yMax],
        tickmode: "array",
        tickvals: yTickVals,
        ticktext: yTickText,
        gridcolor: theme.grid,
        zeroline: false,
        automargin: false,
      },
      shapes: shapes,
      annotations: annotations,
      showlegend: false,
    };

    const config = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d"],
    };

    window.Plotly.react(chartEl, traces, layout, config);

    chartEl.removeAllListeners && chartEl.removeAllListeners("plotly_click");
    if (typeof chartEl.on === "function") {
      chartEl.on("plotly_click", (evt) => {
        const pt = evt && evt.points && evt.points[0];
        if (!pt || !pt.customdata) return;
        showInspector(pt.customdata);
      });
    }
  }

  function showInspector(payload) {
    const card = byId("selection-inspector");
    const typeEl = byId("inspector-type");
    const titleEl = byId("inspector-title");
    const grid = byId("inspector-details");
    if (!card || !typeEl || !titleEl || !grid) return;

    const { kind, item } = payload;
    grid.textContent = "";

    const addField = (label, value) => {
      const div = document.createElement("div");
      div.className = "inspector-item";
      const sp = document.createElement("span");
      sp.textContent = label;
      const st = document.createElement("strong");
      st.textContent = value == null || value === "" ? "—" : String(value);
      div.appendChild(sp);
      div.appendChild(st);
      grid.appendChild(div);
    };

    if (kind === "task") {
      typeEl.textContent = "Activité";
      titleEl.textContent = item.title || item.id;
      addField("ID", item.id);
      addField("Groupe", item.group);
      addField("Début", formatDateFr(item.start));
      addField("Fin", formatDateFr(item.end));
      addField("Durée ouvrée", item.duration_workdays != null ? `${item.duration_workdays} j.o.` : "—");
      addField("Avancement", `${Math.round(Number(item.progress) || 0)} %`);
      addField("Dépend de", item.depends_on);
    } else if (kind === "milestone") {
      typeEl.textContent = "Jalon";
      titleEl.textContent = item.title || item.id;
      addField("ID", item.id);
      addField("Date", formatDateFr(item.start));
      addField("Groupe", item.group);
      addField("Marqueur", item.marker);
      addField("Dépend de", item.depends_on);
    } else if (kind === "input") {
      typeEl.textContent = "Input";
      titleEl.textContent = item.label || "Input";
      addField("Date", formatDateFr(item.date));
    }

    card.hidden = false;
  }

  /* ==================== Data Tables (Editable) ==================== */

  function makeInputCell(type, value, onChange, attrs) {
    const td = document.createElement("td");
    const input = document.createElement("input");
    input.type = type;
    input.value = value == null ? "" : String(value);
    if (attrs) {
      Object.keys(attrs).forEach((k) => input.setAttribute(k, String(attrs[k])));
    }
    const eventName = type === "date" || type === "number" ? "change" : "input";
    input.addEventListener(eventName, () => onChange(input.value));
    td.appendChild(input);
    return td;
  }

  function makeSelectCell(value, options, onChange) {
    const td = document.createElement("td");
    const sel = document.createElement("select");
    options.forEach((opt) => {
      const o = document.createElement("option");
      o.value = opt.value;
      o.textContent = opt.label;
      if (opt.value === value) o.selected = true;
      sel.appendChild(o);
    });
    sel.addEventListener("change", () => onChange(sel.value));
    td.appendChild(sel);
    return td;
  }

  function makeDeleteCell(onDelete, label) {
    const td = document.createElement("td");
    td.className = "col-action";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-danger-ghost";
    btn.setAttribute("aria-label", label);
    btn.title = label;
    btn.textContent = "🗑";
    btn.addEventListener("click", onDelete);
    td.appendChild(btn);
    return td;
  }

  function updateCounts() {
    ["tasks", "milestones", "inputs", "leave_zones", "holidays"].forEach((key) => {
      const badge = byId(`count-${key}`);
      if (badge) badge.textContent = String((state.raw[key] || []).length);
    });
  }

  function renderAllDataTables() {
    renderTasksTable();
    renderMilestonesTable();
    renderInputsTable();
    renderLeaveZonesTable();
    renderHolidaysTable();
    updateCounts();
  }

  function renderTasksTable() {
    const tbody = byId("tbody-tasks");
    if (!tbody) return;
    tbody.textContent = "";

    state.raw.tasks.forEach((row, idx) => {
      const tr = document.createElement("tr");
      tr.dataset.taskId = row.id || "";

      tr.appendChild(makeInputCell("text", row.id, (v) => { row.id = v; tr.dataset.taskId = v; scheduleCompute(false); }));
      tr.appendChild(makeInputCell("text", row.title, (v) => { row.title = v; scheduleCompute(false); }));
      tr.appendChild(makeInputCell("date", String(row.start || "").slice(0, 10), (v) => { row.start = v; scheduleCompute(true); }));
      tr.appendChild(makeInputCell("date", String(row.end || "").slice(0, 10), (v) => { row.end = v; scheduleCompute(true); }));
      tr.appendChild(makeInputCell("text", row.group, (v) => { row.group = v; scheduleCompute(false); }));
      tr.appendChild(makeInputCell("number", row.progress != null ? row.progress : 0, (v) => {
        row.progress = Math.max(0, Math.min(100, Number(v) || 0));
        scheduleCompute(true);
      }, { min: 0, max: 100, step: 1 }));
      tr.appendChild(makeInputCell("text", row.depends_on, (v) => { row.depends_on = v; scheduleCompute(false); }, { placeholder: "ex. T1,T2" }));

      const durTd = document.createElement("td");
      durTd.className = "col-num js-task-dur";
      durTd.textContent = "—";
      tr.appendChild(durTd);

      tr.appendChild(makeDeleteCell(() => {
        state.raw.tasks.splice(idx, 1);
        renderTasksTable();
        updateCounts();
        scheduleCompute(true);
      }, `Supprimer l'activité ${row.id || idx + 1}`));

      tbody.appendChild(tr);
    });
  }

  function updateComputedDurationsInTable(computedTasks) {
    const map = {};
    computedTasks.forEach((t) => {
      if (t.id != null) map[String(t.id)] = t.duration_workdays;
    });
    const rows = document.querySelectorAll("#tbody-tasks tr");
    rows.forEach((tr) => {
      const cell = tr.querySelector(".js-task-dur");
      if (!cell) return;
      const val = map[tr.dataset.taskId];
      cell.textContent = val != null ? String(val) : "—";
    });
  }

  function renderMilestonesTable() {
    const tbody = byId("tbody-milestones");
    if (!tbody) return;
    tbody.textContent = "";

    state.raw.milestones.forEach((row, idx) => {
      const tr = document.createElement("tr");
      tr.appendChild(makeInputCell("text", row.id, (v) => { row.id = v; scheduleCompute(false); }));
      tr.appendChild(makeInputCell("text", row.title, (v) => { row.title = v; scheduleCompute(false); }));
      tr.appendChild(makeInputCell("date", String(row.start || "").slice(0, 10), (v) => { row.start = v; scheduleCompute(true); }));
      tr.appendChild(makeInputCell("text", row.group, (v) => { row.group = v; scheduleCompute(false); }));
      tr.appendChild(makeInputCell("text", row.depends_on, (v) => { row.depends_on = v; scheduleCompute(false); }));
      tr.appendChild(makeSelectCell(row.marker || "v", MARKER_OPTIONS, (v) => { row.marker = v; scheduleCompute(true); }));
      tr.appendChild(makeDeleteCell(() => {
        state.raw.milestones.splice(idx, 1);
        renderMilestonesTable();
        updateCounts();
        scheduleCompute(true);
      }, `Supprimer le jalon ${row.id || idx + 1}`));
      tbody.appendChild(tr);
    });
  }

  function renderInputsTable() {
    const tbody = byId("tbody-inputs");
    if (!tbody) return;
    tbody.textContent = "";

    state.raw.inputs.forEach((row, idx) => {
      const tr = document.createElement("tr");
      tr.appendChild(makeInputCell("date", String(row.date || "").slice(0, 10), (v) => { row.date = v; scheduleCompute(true); }));
      tr.appendChild(makeInputCell("text", row.label, (v) => { row.label = v; scheduleCompute(false); }));
      tr.appendChild(makeDeleteCell(() => {
        state.raw.inputs.splice(idx, 1);
        renderInputsTable();
        updateCounts();
        scheduleCompute(true);
      }, `Supprimer l'input ${idx + 1}`));
      tbody.appendChild(tr);
    });
  }

  function renderLeaveZonesTable() {
    const tbody = byId("tbody-leave_zones");
    if (!tbody) return;
    tbody.textContent = "";

    state.raw.leave_zones.forEach((row, idx) => {
      const tr = document.createElement("tr");
      tr.appendChild(makeInputCell("date", String(row.start || "").slice(0, 10), (v) => { row.start = v; scheduleCompute(true); }));
      tr.appendChild(makeInputCell("date", String(row.end || "").slice(0, 10), (v) => { row.end = v; scheduleCompute(true); }));
      tr.appendChild(makeInputCell("text", row.label, (v) => { row.label = v; scheduleCompute(false); }));
      tr.appendChild(makeDeleteCell(() => {
        state.raw.leave_zones.splice(idx, 1);
        renderLeaveZonesTable();
        updateCounts();
        scheduleCompute(true);
      }, `Supprimer la période de congés ${idx + 1}`));
      tbody.appendChild(tr);
    });
  }

  function renderHolidaysTable() {
    const tbody = byId("tbody-holidays");
    if (!tbody) return;
    tbody.textContent = "";

    state.raw.holidays.forEach((row, idx) => {
      const tr = document.createElement("tr");
      tr.appendChild(makeInputCell("date", String(row.date || "").slice(0, 10), (v) => { row.date = v; scheduleCompute(true); }));
      tr.appendChild(makeDeleteCell(() => {
        state.raw.holidays.splice(idx, 1);
        renderHolidaysTable();
        updateCounts();
        scheduleCompute(true);
      }, `Supprimer le jour férié ${idx + 1}`));
      tbody.appendChild(tr);
    });
  }

  function addRow(kind) {
    const today = todayIso();
    if (kind === "tasks") {
      const nextNum = state.raw.tasks.length + 1;
      state.raw.tasks.push({
        id: `T${nextNum}`,
        title: `Nouvelle activité ${nextNum}`,
        start: today,
        end: today,
        group: "",
        progress: 0,
        depends_on: "",
      });
    } else if (kind === "milestones") {
      const nextNum = state.raw.milestones.length + 1;
      state.raw.milestones.push({
        id: `M${nextNum}`,
        title: `Jalon ${nextNum}`,
        start: today,
        group: "Jalons",
        depends_on: "",
        marker: "v",
      });
    } else if (kind === "inputs") {
      state.raw.inputs.push({ date: today, label: "Nouvel input" });
    } else if (kind === "leave_zones") {
      state.raw.leave_zones.push({ start: today, end: today, label: "Congés" });
    } else if (kind === "holidays") {
      state.raw.holidays.push({ date: today });
    }
    renderAllDataTables();
    scheduleCompute(true);
  }

  /* ==================== Tabs & Keyboard Navigation ==================== */

  function setupTabGroup(buttonSelector, panelAttr, dataAttr, onActivate) {
    const buttons = Array.from(document.querySelectorAll(buttonSelector));
    const activate = (targetBtn, focusBtn) => {
      const key = targetBtn.getAttribute(dataAttr);
      buttons.forEach((btn) => {
        const active = btn === targetBtn;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
        btn.setAttribute("tabindex", active ? "0" : "-1");
        const panel = byId(`${panelAttr}-${btn.getAttribute(dataAttr)}`);
        if (panel) {
          panel.hidden = !active;
          panel.classList.toggle("active", active);
        }
      });
      if (focusBtn) targetBtn.focus();
      if (typeof onActivate === "function") onActivate(key);
    };

    buttons.forEach((btn, idx) => {
      btn.addEventListener("click", () => activate(btn, false));
      btn.addEventListener("keydown", (evt) => {
        let nextIdx = null;
        if (evt.key === "ArrowRight") nextIdx = (idx + 1) % buttons.length;
        else if (evt.key === "ArrowLeft") nextIdx = (idx - 1 + buttons.length) % buttons.length;
        else if (evt.key === "Home") nextIdx = 0;
        else if (evt.key === "End") nextIdx = buttons.length - 1;
        if (nextIdx !== null) {
          evt.preventDefault();
          activate(buttons[nextIdx], true);
        }
      });
    });
  }

  /* ==================== Event Binding ==================== */

  function bindEvents() {
    // Tabs
    setupTabGroup(".tab-btn", "panel", "data-tab", (key) => {
      if (key === "planning" && state.computed) {
        window.requestAnimationFrame(() => renderGantt(state.computed));
      }
    });
    setupTabGroup(".subtab-btn", "subpanel", "data-subtab");

    // Topbar
    byId("btn-demo").addEventListener("click", loadDemo);
    byId("btn-empty-demo").addEventListener("click", loadDemo);

    const fileInput = byId("file-import");
    byId("btn-import").addEventListener("click", () => fileInput.click());
    byId("btn-empty-import").addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        uploadFile(fileInput.files[0]);
      }
    });

    byId("btn-theme").addEventListener("click", () => {
      applyTheme(state.ui.theme === "dark" ? "light" : "dark");
    });

    document.querySelectorAll("[data-set-theme]").forEach((btn) => {
      btn.addEventListener("click", () => applyTheme(btn.getAttribute("data-set-theme")));
    });

    document.querySelectorAll("[data-export]").forEach((btn) => {
      btn.addEventListener("click", () => exportFile(btn.getAttribute("data-export")));
    });

    // Planning options
    const titleEl = byId("opt-title");
    titleEl.value = state.options.title;
    titleEl.addEventListener("input", () => {
      state.options.title = titleEl.value;
      scheduleCompute(false);
    });

    const searchEl = byId("opt-search");
    searchEl.addEventListener("input", () => {
      state.options.search_query = searchEl.value;
      scheduleCompute(false);
    });

    const todayToggle = byId("opt-show-today");
    todayToggle.addEventListener("change", () => {
      state.options.show_today_line = todayToggle.checked;
      scheduleCompute(true);
    });

    const todayDate = byId("opt-today-date");
    todayDate.value = state.options.today_date;
    todayDate.addEventListener("change", () => {
      state.options.today_date = todayDate.value;
      scheduleCompute(true);
    });

    const todayLabel = byId("opt-today-label");
    todayLabel.value = state.options.today_label;
    todayLabel.addEventListener("input", () => {
      state.options.today_label = todayLabel.value;
      scheduleCompute(false);
    });

    const todayColor = byId("opt-today-color");
    todayColor.value = state.options.today_color;
    todayColor.addEventListener("input", () => {
      state.options.today_color = todayColor.value;
      scheduleCompute(false);
    });

    const depsToggle = byId("opt-show-deps");
    depsToggle.addEventListener("change", () => {
      state.ui.show_dependencies = depsToggle.checked;
      if (state.computed) renderGantt(state.computed);
    });

    const inputsToggle = byId("opt-show-inputs");
    inputsToggle.addEventListener("change", () => {
      state.ui.show_inputs = inputsToggle.checked;
      if (state.computed) renderGantt(state.computed);
    });

    const msLabelsSel = byId("opt-ms-labels");
    msLabelsSel.value = state.ui.ms_labels;
    msLabelsSel.addEventListener("change", () => {
      state.ui.ms_labels = msLabelsSel.value;
      if (state.computed) renderGantt(state.computed);
    });

    const inclusiveToggle = byId("opt-inclusive-duration");
    inclusiveToggle.checked = state.options.inclusive_duration;
    inclusiveToggle.addEventListener("change", () => {
      state.options.inclusive_duration = inclusiveToggle.checked;
      scheduleCompute(true);
    });

    const dpiSel = byId("opt-export-dpi");
    dpiSel.addEventListener("change", () => {
      state.ui.dpi = Number(dpiSel.value) || 200;
    });

    byId("btn-reset-filters").addEventListener("click", () => {
      state.options.selected_groups = [];
      state.options.search_query = "";
      searchEl.value = "";
      scheduleCompute(true);
    });

    byId("btn-reset-zoom").addEventListener("click", () => {
      const chartEl = byId("gantt-chart");
      if (state.computed && window.Plotly && chartEl) {
        renderGantt(state.computed);
      }
    });

    byId("btn-close-inspector").addEventListener("click", () => {
      byId("selection-inspector").hidden = true;
    });

    // Multiselect toggle & outside click close
    const multiBtn = byId("opt-groups-toggle");
    const multiMenu = byId("opt-groups-menu");
    multiBtn.addEventListener("click", (evt) => {
      evt.stopPropagation();
      const willOpen = multiMenu.hidden;
      multiMenu.hidden = !willOpen;
      multiBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    });
    document.addEventListener("click", (evt) => {
      if (!byId("group-multiselect").contains(evt.target)) {
        multiMenu.hidden = true;
        multiBtn.setAttribute("aria-expanded", "false");
      }
    });

    // Add row buttons
    document.querySelectorAll("[data-add-row]").forEach((btn) => {
      btn.addEventListener("click", () => addRow(btn.getAttribute("data-add-row")));
    });
  }

  /* ==================== Init ==================== */

  document.addEventListener("DOMContentLoaded", () => {
    applyTheme(state.ui.theme);
    bindEvents();
    loadDemo();
  });
})();
