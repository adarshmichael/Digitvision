/* Shared UI utilities: theming, toasts, accessible band badges, mini grids, and guided tour. */

window.DigitVision = (() => {
  const THEME_KEY = "digitvision-theme";
  const TOUR_KEY = "digitvision-tour-dismissed";

  const BAND_ICONS = {
    High: '<svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path fill-rule="evenodd" d="M16.707 5.293a1 1 0 010 1.414l-7.5 7.5a1 1 0 01-1.414 0l-3.5-3.5a1 1 0 011.414-1.414L8.5 12.086l6.793-6.793a1 1 0 011.414 0z" clip-rule="evenodd"/></svg>',
    Medium: '<svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path fill-rule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l6.518 11.591c.75 1.334-.213 2.98-1.742 2.98H3.48c-1.53 0-2.492-1.646-1.742-2.98L8.257 3.1zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-6a1 1 0 00-1 1v3a1 1 0 102 0V8a1 1 0 00-1-1z" clip-rule="evenodd"/></svg>',
    Low: '<svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clip-rule="evenodd"/></svg>',
  };

  function getPreferredTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") return saved;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const toggleBtn = document.getElementById("theme-toggle");
    if (toggleBtn) {
      const label = theme === "dark" ? "Light" : "Dark";
      toggleBtn.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
      toggleBtn.setAttribute("aria-label", `Switch to ${label.toLowerCase()} theme`);
      const textEl = toggleBtn.querySelector(".theme-label");
      if (textEl) textEl.textContent = label;
    }
  }

  function initTheme() {
    applyTheme(getPreferredTheme());
    const toggleBtn = document.getElementById("theme-toggle");
    if (!toggleBtn) return;
    toggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      const next = current === "dark" ? "light" : "dark";
      localStorage.setItem(THEME_KEY, next);
      applyTheme(next);
      showToast(`Switched to ${next} theme.`);
    });
  }

  function showToast(message, isError = false) {
    const region = document.getElementById("toast-region");
    if (!region) return;
    const item = document.createElement("div");
    item.className = `toast${isError ? " toast-error" : ""}`;
    item.setAttribute("role", "status");
    item.textContent = message;
    region.appendChild(item);
    setTimeout(() => {
      item.remove();
    }, 3200);
  }

  function bandBadgeHtml(band) {
    const safeBand = band === "High" || band === "Medium" ? band : "Low";
    const cls = `badge badge-${safeBand.toLowerCase()}`;
    return `<span class="${cls}">${BAND_ICONS[safeBand]}<span>${safeBand}</span></span>`;
  }

  function renderMiniGrid(container, pixels) {
    if (!container || !Array.isArray(pixels) || pixels.length !== 64) return;
    container.innerHTML = "";
    for (let i = 0; i < 64; i += 1) {
      const val = Math.max(0, Math.min(16, Number(pixels[i]) || 0));
      const shade = Math.round(255 - (val / 16) * 235);
      const cell = document.createElement("span");
      cell.className = "mini-cell";
      cell.style.backgroundColor = `rgb(${shade}, ${shade}, ${Math.min(255, shade + 12)})`;
      container.appendChild(cell);
    }
  }

  function initMiniGrids(root = document) {
    root.querySelectorAll("[data-pixels]").forEach((el) => {
      try {
        const pixels = JSON.parse(el.getAttribute("data-pixels"));
        renderMiniGrid(el, pixels);
      } catch (_) {
        // Ignore invalid data attributes
      }
    });
  }

  function friendlyError(errOrMessage, fallback = "Something went wrong. Please try again.") {
    if (!errOrMessage) return fallback;
    const msg = typeof errOrMessage === "string" ? errOrMessage : errOrMessage.message || fallback;
    if (msg.startsWith("{") || msg.includes("Unexpected token")) {
      return fallback;
    }
    return msg;
  }

  function initGuidedTour() {
    const modal = document.getElementById("tour-modal");
    const openBtn = document.getElementById("tour-open-btn");
    if (!modal) return;

    const steps = [
      {
        title: "1. Draw or Load Real Digits",
        body: "Use the Recognise canvas to sketch any digit freehand. DigitVision crops, centres, and downsamples your ink into the exact 8x8 matrix the SVM sees.",
      },
      {
        title: "2. Confidence-Band Routing",
        body: "Every prediction is scored via calibrated probabilities: High (>=90%) auto-accepts, Medium (60-90%) gets a quick check, and Low (<60%) routes to manual review.",
      },
      {
        title: "3. Human Review & Analytics",
        body: "Filter uncertain items in the Review Queue, confirm or correct digits to SQLite, and test threshold trade-offs on the Models page.",
      },
    ];

    let stepIdx = 0;
    const titleEl = document.getElementById("tour-title");
    const bodyEl = document.getElementById("tour-body");
    const dotsEl = document.getElementById("tour-dots");
    const nextBtn = document.getElementById("tour-next-btn");
    const skipBtn = document.getElementById("tour-skip-btn");
    const neverBtn = document.getElementById("tour-never-btn");

    function renderStep() {
      const current = steps[stepIdx];
      titleEl.textContent = current.title;
      bodyEl.textContent = current.body;
      nextBtn.textContent = stepIdx === steps.length - 1 ? "Done" : "Next";
      dotsEl.innerHTML = steps
        .map((_, idx) => `<span class="tour-dot ${idx === stepIdx ? "active" : ""}"></span>`)
        .join("");
    }

    function openTour() {
      stepIdx = 0;
      renderStep();
      modal.classList.remove("hidden");
      nextBtn.focus();
    }

    function closeTour(persistDismissal = false) {
      modal.classList.add("hidden");
      if (persistDismissal) {
        localStorage.setItem(TOUR_KEY, "1");
      }
    }

    nextBtn.addEventListener("click", () => {
      if (stepIdx < steps.length - 1) {
        stepIdx += 1;
        renderStep();
      } else {
        closeTour(true);
      }
    });

    skipBtn.addEventListener("click", () => closeTour(false));
    neverBtn.addEventListener("click", () => closeTour(true));
    if (openBtn) openBtn.addEventListener("click", openTour);

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !modal.classList.contains("hidden")) {
        closeTour(false);
      }
    });

    if (localStorage.getItem(TOUR_KEY) !== "1") {
      openTour();
    }
  }

  function escapeCsvCell(value) {
    const str = value === null || value === undefined ? "" : String(value);
    if (/[",\n]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  }

  function downloadCsv(filename, headers, rows) {
    const lines = [
      headers.map(escapeCsvCell).join(","),
      ...rows.map((r) => r.map(escapeCsvCell).join(",")),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initMiniGrids();
    initGuidedTour();
  });

  return {
    showToast,
    bandBadgeHtml,
    renderMiniGrid,
    initMiniGrids,
    friendlyError,
    downloadCsv,
  };
})();
