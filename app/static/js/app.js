/* DigitVision page controllers: Dashboard, Recognise, Batch, Review, Models. */

document.addEventListener("DOMContentLoaded", () => {
  initDashboardPage();
  initRecognisePage();
  initBatchPage();
  initReviewPage();
  initModelsPage();
});

/* ==================== 1. HOME / DASHBOARD ==================== */
function initDashboardPage() {
  const doughnut = document.getElementById("band-doughnut");
  if (!doughnut) return;

  const DV = window.DigitVision;
  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Animated count-up cards
  document.querySelectorAll("[data-countup]").forEach((el) => {
    const target = Number(el.getAttribute("data-countup")) || 0;
    if (reducedMotion || target === 0) {
      el.textContent = String(target);
      return;
    }
    const duration = 280;
    const start = performance.now();
    function tick(now) {
      const progress = Math.min(1, (now - start) / duration);
      el.textContent = String(Math.round(target * progress));
      if (progress < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  });

  // Interactive doughnut filtering of review list
  const bandItems = window.DASHBOARD_BAND_ITEMS || { High: [], Medium: [], Low: [] };
  const bandCounts = window.DASHBOARD_BAND_COUNTS || { High: 311, Medium: 37, Low: 12 };
  const listBody = document.getElementById("dashboard-review-body");
  const filterTitle = document.getElementById("dashboard-filter-title");
  const filterChips = document.querySelectorAll("[data-filter-band]");

  function buildDoughnutArcs() {
    const cx = 110;
    const cy = 110;
    const r = 74;
    const total = Math.max(1, (bandCounts.High || 0) + (bandCounts.Medium || 0) + (bandCounts.Low || 0));
    const segments = [
      { band: "High", count: bandCounts.High || 0, color: "var(--high-accent)" },
      { band: "Medium", count: bandCounts.Medium || 0, color: "var(--med-accent)" },
      { band: "Low", count: bandCounts.Low || 0, color: "var(--low-accent)" },
    ];
    let angle = -Math.PI / 2;
    let html = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--surface-alt)" stroke-width="28"/>`;
    segments.forEach((seg) => {
      if (seg.count <= 0) return;
      const sweep = (seg.count / total) * Math.PI * 2;
      const a0 = angle;
      const a1 = angle + sweep;
      angle = a1;
      const x1 = cx + r * Math.cos(a0);
      const y1 = cy + r * Math.sin(a0);
      const x2 = cx + r * Math.cos(a1);
      const y2 = cy + r * Math.sin(a1);
      const largeArc = sweep > Math.PI ? 1 : 0;
      html += `<path class="doughnut-seg" data-band="${seg.band}" tabindex="0" role="button" aria-label="Filter ${seg.band} confidence band (${seg.count} images)" d="M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 ${largeArc} 1 ${x2.toFixed(2)} ${y2.toFixed(2)}" fill="none" stroke="${seg.color}" stroke-width="28"/>`;
    });
    doughnut.innerHTML = html;
  }

  buildDoughnutArcs();
  const segs = doughnut.querySelectorAll(".doughnut-seg");

  function getFilteredItems(band) {
    if (band === "All") {
      return [...(bandItems.Low || []), ...(bandItems.Medium || [])].slice(0, 10);
    }
    return (bandItems[band] || []).slice(0, 10);
  }

  function renderDashboardList(band) {
    filterChips.forEach((btn) => {
      const active = btn.getAttribute("data-filter-band") === band;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    segs.forEach((seg) => {
      seg.classList.toggle("active", seg.getAttribute("data-band") === band);
    });

    if (filterTitle) {
      filterTitle.textContent =
        band === "All"
          ? "Items Needing Attention (Low & Medium Bands)"
          : `${band} Confidence Band Items`;
    }

    const items = getFilteredItems(band);
    if (!listBody) return;
    if (items.length === 0) {
      listBody.innerHTML =
        '<tr><td colspan="5">No items matched this confidence band.</td></tr>';
      return;
    }

    listBody.innerHTML = "";
    items.forEach((item) => {
      const tr = document.createElement("tr");
      const confPct = (item.confidence * 100).toFixed(1);
      const queryPixels = encodeURIComponent((item.pixels || []).join(","));
      tr.innerHTML = `
        <td><div class="mini-grid"></div></td>
        <td><strong>${item.digit}</strong>${item.true_label !== undefined ? ` <span class="page-subtitle">(true ${item.true_label})</span>` : ""}</td>
        <td>${confPct}%</td>
        <td>${DV.bandBadgeHtml(item.band)}</td>
        <td><a class="btn btn-secondary btn-sm" href="/predict?pixels=${queryPixels}&image_id=test-row-${item.row_index}">Inspect</a></td>
      `;
      DV.renderMiniGrid(tr.querySelector(".mini-grid"), item.pixels);
      listBody.appendChild(tr);
    });
  }

  filterChips.forEach((btn) => {
    btn.addEventListener("click", () => {
      renderDashboardList(btn.getAttribute("data-filter-band"));
    });
  });

  segs.forEach((seg) => {
    const band = seg.getAttribute("data-band");
    seg.addEventListener("click", () => renderDashboardList(band));
    seg.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        renderDashboardList(band);
      }
    });
  });

  renderDashboardList("All");
}

/* ==================== 2. RECOGNISE PAGE ==================== */
function initRecognisePage() {
  const drawCanvas = document.getElementById("draw-canvas");
  if (!drawCanvas) return;

  const DV = window.DigitVision;
  const ctx = drawCanvas.getContext("2d", { willReadFrequently: true });
  const previewCanvas = document.getElementById("preview-8x8");
  const previewCtx = previewCanvas.getContext("2d");

  const tabFreehand = document.getElementById("tab-freehand");
  const tabGrid = document.getElementById("tab-grid");
  const panelFreehand = document.getElementById("panel-freehand");
  const panelGrid = document.getElementById("panel-grid");

  const brushSlider = document.getElementById("brush-size");
  const brushLabel = document.getElementById("brush-size-label");
  const undoBtn = document.getElementById("undo-btn");
  const clearBtn = document.getElementById("clear-btn");
  const recogniseNowBtn = document.getElementById("recognise-btn");
  const randomSampleBtn = document.getElementById("random-sample-btn");

  const gridEl = document.getElementById("digit-grid");
  const gridBrushSelect = document.getElementById("grid-brush");
  const gridRecogniseBtn = document.getElementById("grid-recognise-btn");
  const imageIdInput = document.getElementById("image-id-input");

  const errorBox = document.getElementById("predict-error");
  const resultSkeleton = document.getElementById("result-skeleton");
  const resultContent = document.getElementById("result-content");
  const resultDigit = document.getElementById("result-digit");
  const gaugeArc = document.getElementById("gauge-arc");
  const gaugePct = document.getElementById("gauge-pct");
  const resultBand = document.getElementById("result-band");
  const resultAction = document.getElementById("result-action");
  const resultMeta = document.getElementById("result-meta");
  const lowConfHint = document.getElementById("low-conf-hint");
  const trueLabelBanner = document.getElementById("true-label-banner");
  const top3Container = document.getElementById("top3-bars");

  const feedbackPanel = document.getElementById("feedback-panel");
  const feedbackYesBtn = document.getElementById("feedback-yes");
  const feedbackNoBtn = document.getElementById("feedback-no");
  const feedbackFixBox = document.getElementById("feedback-fix-box");
  const feedbackDigitSelect = document.getElementById("feedback-digit-select");
  const feedbackFixSaveBtn = document.getElementById("feedback-fix-save");

  const GAUGE_LEN = 251.33;
  let currentPixels = new Array(64).fill(0);
  let gridPixels = new Array(64).fill(0);
  let gridBrushVal = 16;
  let gridDrawing = false;

  let isDrawing = false;
  let lastPoint = null;
  let undoStack = [];
  let debounceTimer = null;
  let pendingTrueLabel = null;
  let lastPrediction = null;

  function resetCanvasWhite() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  }

  resetCanvasWhite();
  undoStack.push(ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height));

  function updatePreview8x8(pixels) {
    currentPixels = pixels.slice();
    const cell = previewCanvas.width / 8;
    previewCtx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
    for (let i = 0; i < 64; i += 1) {
      const val = Math.max(0, Math.min(16, Number(pixels[i]) || 0));
      const shade = Math.round(255 - (val / 16) * 240);
      previewCtx.fillStyle = `rgb(${shade}, ${shade}, ${shade})`;
      const r = Math.floor(i / 8);
      const c = i % 8;
      previewCtx.fillRect(c * cell, r * cell, cell, cell);
    }
  }

  function extract8x8FromCanvas() {
    const w = drawCanvas.width;
    const h = drawCanvas.height;
    const img = ctx.getImageData(0, 0, w, h).data;
    const ink = new Float32Array(w * h);

    let minX = w;
    let minY = h;
    let maxX = -1;
    let maxY = -1;

    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const idx = (y * w + x) * 4;
        const gray = (img[idx] + img[idx + 1] + img[idx + 2]) / 3;
        const strength = 255 - gray;
        if (strength > 14) {
          ink[y * w + x] = strength;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX < minX) {
      return { blank: true, pixels: new Array(64).fill(0) };
    }

    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const side = Math.max(bw, bh);
    const pad = Math.max(8, Math.round(side * 0.24));
    const boxSize = side + 2 * pad;

    const offsetX = Math.round((boxSize - bw) / 2);
    const offsetY = Math.round((boxSize - bh) / 2);

    const raw8 = new Array(64).fill(0);
    for (let gy = 0; gy < 8; gy += 1) {
      const by0 = (gy * boxSize) / 8;
      const by1 = ((gy + 1) * boxSize) / 8;
      for (let gx = 0; gx < 8; gx += 1) {
        const bx0 = (gx * boxSize) / 8;
        const bx1 = ((gx + 1) * boxSize) / 8;

        let sum = 0;
        let count = 0;
        const iy0 = Math.floor(by0);
        const iy1 = Math.ceil(by1);
        const ix0 = Math.floor(bx0);
        const ix1 = Math.ceil(bx1);

        for (let py = iy0; py < iy1; py += 1) {
          for (let px = ix0; px < ix1; px += 1) {
            const sx = minX + (px - offsetX);
            const sy = minY + (py - offsetY);
            if (sx >= minX && sx <= maxX && sy >= minY && sy <= maxY) {
              sum += ink[sy * w + sx];
            }
            count += 1;
          }
        }
        raw8[gy * 8 + gx] = count > 0 ? sum / count : 0;
      }
    }

    const peak = Math.max(...raw8);
    if (peak <= 0) {
      return { blank: true, pixels: new Array(64).fill(0) };
    }

    const scaled = raw8.map((v) => {
      const norm = Math.round((v / peak) * 16);
      return Math.max(0, Math.min(16, norm));
    });
    return { blank: false, pixels: scaled };
  }

  function renderPixelsToFreehandCanvas(pixels) {
    resetCanvasWhite();
    const cell = drawCanvas.width / 8;
    for (let i = 0; i < 64; i += 1) {
      const val = Math.max(0, Math.min(16, Number(pixels[i]) || 0));
      const shade = Math.round(255 - (val / 16) * 240);
      ctx.fillStyle = `rgb(${shade}, ${shade}, ${shade})`;
      const r = Math.floor(i / 8);
      const c = i % 8;
      ctx.fillRect(c * cell, r * cell, cell, cell);
    }
    undoStack = [ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height)];
  }

  function showError(msg) {
    errorBox.textContent = DV.friendlyError(msg);
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function resetResultPanel() {
    clearError();
    lastPrediction = null;
    resultDigit.textContent = "-";
    gaugePct.textContent = "0%";
    gaugeArc.style.strokeDashoffset = String(GAUGE_LEN);
    gaugeArc.style.stroke = "var(--primary)";
    resultBand.innerHTML = '<span class="badge badge-neutral">Waiting</span>';
    resultAction.textContent = "Draw a digit on the canvas or load a random sample to run recognition.";
    resultMeta.textContent = "Auto-predict runs 400ms after each stroke.";
    lowConfHint.classList.add("hidden");
    trueLabelBanner.classList.add("hidden");
    feedbackPanel.classList.add("hidden");
    feedbackFixBox.classList.add("hidden");
    top3Container.innerHTML = "";
  }

  function renderPredictionResult(data, trueLabel = null) {
    clearError();
    lastPrediction = data;
    resultDigit.textContent = String(data.digit);

    const conf = Math.max(0, Math.min(1, Number(data.confidence) || 0));
    const pct = (conf * 100).toFixed(1);
    gaugePct.textContent = `${pct}%`;
    gaugeArc.style.strokeDashoffset = String(GAUGE_LEN * (1 - conf));
    gaugeArc.style.stroke =
      data.band === "High"
        ? "var(--high-accent)"
        : data.band === "Medium"
          ? "var(--med-accent)"
          : "var(--low-accent)";

    resultBand.innerHTML = DV.bandBadgeHtml(data.band);
    resultAction.textContent = data.action;
    resultMeta.textContent = `Logged #${data.id} (${data.status})${data.image_id ? ` • ${data.image_id}` : ""}`;

    if (data.band === "Low" || conf < 0.6) {
      lowConfHint.classList.remove("hidden");
    } else {
      lowConfHint.classList.add("hidden");
    }

    if (trueLabel !== null && trueLabel !== undefined) {
      const matched = Number(trueLabel) === Number(data.digit);
      trueLabelBanner.textContent = matched
        ? `Sample ground truth: Digit ${trueLabel} (Exact match)`
        : `Sample ground truth: Digit ${trueLabel} (Model predicted ${data.digit})`;
      trueLabelBanner.className = `alert ${matched ? "alert-info" : "alert-warn"}`;
      trueLabelBanner.classList.remove("hidden");
    } else {
      trueLabelBanner.classList.add("hidden");
    }

    top3Container.innerHTML = "";
    (data.top3 || []).forEach((item) => {
      const barPct = (item.probability * 100).toFixed(1);
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <div class="bar-meta">
          <strong>Digit ${item.digit}</strong>
          <span>${barPct}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill primary" style="width: ${Math.max(2, Number(barPct))}%"></div>
        </div>
      `;
      top3Container.appendChild(row);
    });

    feedbackPanel.classList.remove("hidden");
    feedbackFixBox.classList.add("hidden");
    feedbackYesBtn.disabled = false;
    feedbackNoBtn.disabled = false;
  }

  async function runPredict(pixelsToSend, trueLabel = null) {
    clearError();
    resultSkeleton.classList.remove("hidden");
    resultContent.classList.add("hidden");
    try {
      const payload = { pixels: pixelsToSend };
      const imageId = imageIdInput ? imageIdInput.value.trim() : "";
      if (imageId) payload.image_id = imageId;

      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.error || "Unable to score this digit.");
        return;
      }
      renderPredictionResult(data, trueLabel);
    } catch (err) {
      showError(DV.friendlyError(err, "Connection issue while predicting. Please try again."));
    } finally {
      resultSkeleton.classList.add("hidden");
      resultContent.classList.remove("hidden");
    }
  }

  function scheduleLivePredict() {
    if (debounceTimer) clearTimeout(debounceTimer);
    pendingTrueLabel = null;
    const extracted = extract8x8FromCanvas();
    updatePreview8x8(extracted.pixels);
    if (extracted.blank) return;

    debounceTimer = setTimeout(() => {
      runPredict(extracted.pixels, null);
    }, 400);
  }

  function canvasPoint(ev) {
    const rect = drawCanvas.getBoundingClientRect();
    const scaleX = drawCanvas.width / rect.width;
    const scaleY = drawCanvas.height / rect.height;
    return {
      x: (ev.clientX - rect.left) * scaleX,
      y: (ev.clientY - rect.top) * scaleY,
    };
  }

  drawCanvas.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    if (debounceTimer) clearTimeout(debounceTimer);
    drawCanvas.setPointerCapture(ev.pointerId);
    undoStack.push(ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height));
    if (undoStack.length > 25) undoStack.shift();

    isDrawing = true;
    const pt = canvasPoint(ev);
    lastPoint = pt;
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, Number(brushSlider.value) / 2, 0, Math.PI * 2);
    ctx.fill();
  });

  drawCanvas.addEventListener("pointermove", (ev) => {
    if (!isDrawing) return;
    ev.preventDefault();
    if (debounceTimer) clearTimeout(debounceTimer);
    const pt = canvasPoint(ev);
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = Number(brushSlider.value);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(lastPoint.x, lastPoint.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
    lastPoint = pt;
  });

  function finishStroke() {
    if (!isDrawing) return;
    isDrawing = false;
    lastPoint = null;
    scheduleLivePredict();
  }

  drawCanvas.addEventListener("pointerup", finishStroke);
  drawCanvas.addEventListener("pointercancel", finishStroke);

  brushSlider.addEventListener("input", () => {
    brushLabel.textContent = `${brushSlider.value}px`;
  });

  undoBtn.addEventListener("click", () => {
    if (debounceTimer) clearTimeout(debounceTimer);
    if (undoStack.length <= 1) {
      resetCanvasWhite();
      updatePreview8x8(new Array(64).fill(0));
      resetResultPanel();
      return;
    }
    const prev = undoStack.pop();
    ctx.putImageData(prev, 0, 0);
    const extracted = extract8x8FromCanvas();
    updatePreview8x8(extracted.pixels);
    if (extracted.blank) {
      resetResultPanel();
    } else {
      runPredict(extracted.pixels, null);
    }
  });

  clearBtn.addEventListener("click", () => {
    if (debounceTimer) clearTimeout(debounceTimer);
    resetCanvasWhite();
    undoStack = [ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height)];
    gridPixels = new Array(64).fill(0);
    renderGridCells();
    updatePreview8x8(new Array(64).fill(0));
    if (imageIdInput) imageIdInput.value = "";
    resetResultPanel();
  });

  recogniseNowBtn.addEventListener("click", () => {
    if (debounceTimer) clearTimeout(debounceTimer);
    const extracted = extract8x8FromCanvas();
    updatePreview8x8(extracted.pixels);
    runPredict(extracted.pixels, pendingTrueLabel);
  });

  // Grid mode setup
  function renderGridCells() {
    const cells = gridEl.querySelectorAll(".pixel-cell");
    cells.forEach((cell, idx) => {
      const v = gridPixels[idx];
      const shade = Math.round(255 - (v / 16) * 235);
      cell.style.backgroundColor = v === 0 ? "#ffffff" : `rgb(${shade}, ${shade}, ${Math.min(255, shade + 12)})`;
      cell.setAttribute("aria-label", `Row ${Math.floor(idx / 8) + 1} Col ${(idx % 8) + 1}, intensity ${v}`);
    });
  }

  function paintGridCell(idx, toggle = false) {
    if (toggle && gridBrushVal > 0 && gridPixels[idx] === gridBrushVal) {
      gridPixels[idx] = 0;
    } else {
      gridPixels[idx] = gridBrushVal;
    }
    renderGridCells();
    updatePreview8x8(gridPixels);
  }

  gridEl.innerHTML = "";
  for (let i = 0; i < 64; i += 1) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pixel-cell";
    btn.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      gridDrawing = true;
      paintGridCell(i, true);
    });
    btn.addEventListener("pointerenter", () => {
      if (gridDrawing) paintGridCell(i, false);
    });
    btn.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        paintGridCell(i, true);
      }
    });
    gridEl.appendChild(btn);
  }
  window.addEventListener("pointerup", () => {
    gridDrawing = false;
  });

  gridBrushSelect.addEventListener("change", () => {
    gridBrushVal = Number(gridBrushSelect.value);
  });

  gridRecogniseBtn.addEventListener("click", () => {
    updatePreview8x8(gridPixels);
    runPredict(gridPixels.slice(), pendingTrueLabel);
  });

  // Tab switching
  function selectModeTab(mode) {
    const isFree = mode === "freehand";
    tabFreehand.setAttribute("aria-selected", isFree ? "true" : "false");
    tabGrid.setAttribute("aria-selected", isFree ? "false" : "true");
    panelFreehand.classList.toggle("hidden", !isFree);
    panelGrid.classList.toggle("hidden", isFree);
  }
  tabFreehand.addEventListener("click", () => selectModeTab("freehand"));
  tabGrid.addEventListener("click", () => selectModeTab("grid"));

  // Random sample loader (/api/sample)
  randomSampleBtn.addEventListener("click", async () => {
    if (debounceTimer) clearTimeout(debounceTimer);
    randomSampleBtn.disabled = true;
    try {
      const resp = await fetch("/api/sample");
      const sample = await resp.json();
      if (!resp.ok) {
        showError(sample.error || "Could not load a sample digit.");
        return;
      }
      pendingTrueLabel = sample.true_label;
      gridPixels = sample.pixels.map((v) => Number(v) || 0);
      renderGridCells();
      renderPixelsToFreehandCanvas(gridPixels);
      updatePreview8x8(gridPixels);
      if (imageIdInput) imageIdInput.value = sample.image_id || "";
      await runPredict(gridPixels, sample.true_label);
    } catch (err) {
      showError(DV.friendlyError(err, "Unable to fetch random sample."));
    } finally {
      randomSampleBtn.disabled = false;
    }
  });

  // Curated preset sample chips
  document.querySelectorAll("[data-sample-pixels]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (debounceTimer) clearTimeout(debounceTimer);
      const px = JSON.parse(btn.getAttribute("data-sample-pixels"));
      const sid = btn.getAttribute("data-sample-id") || "";
      const truth = btn.getAttribute("data-sample-true");
      pendingTrueLabel = truth !== null ? Number(truth) : null;
      gridPixels = px.slice();
      renderGridCells();
      renderPixelsToFreehandCanvas(gridPixels);
      updatePreview8x8(gridPixels);
      if (imageIdInput && sid) imageIdInput.value = sid;
      runPredict(gridPixels, pendingTrueLabel);
    });
  });

  // Feedback Yes / No -> POST /api/feedback
  async function submitFeedback(isCorrect, correctedDigit = null) {
    if (!lastPrediction) return;
    try {
      const resp = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prediction_id: lastPrediction.id,
          image_id: lastPrediction.image_id,
          predicted_digit: lastPrediction.digit,
          is_correct: isCorrect,
          correct_digit: correctedDigit,
        }),
      });
      const saved = await resp.json();
      if (!resp.ok) {
        DV.showToast(saved.error || "Could not save feedback.", true);
        return;
      }
      feedbackYesBtn.disabled = true;
      feedbackNoBtn.disabled = true;
      feedbackFixBox.classList.add("hidden");
      DV.showToast(
        isCorrect
          ? "Thanks! Confirmed prediction feedback saved."
          : `Saved correction (${saved.correct_digit}). Thank you!`
      );
    } catch (err) {
      DV.showToast(DV.friendlyError(err), true);
    }
  }

  feedbackYesBtn.addEventListener("click", () => submitFeedback(true, lastPrediction ? lastPrediction.digit : null));
  feedbackNoBtn.addEventListener("click", () => {
    feedbackFixBox.classList.remove("hidden");
  });
  feedbackFixSaveBtn.addEventListener("click", () => {
    submitFeedback(false, Number(feedbackDigitSelect.value));
  });

  // Check URL query ?pixels=... from Dashboard or Review Queue
  const params = new URLSearchParams(window.location.search);
  const queryPixels = params.get("pixels");
  if (queryPixels) {
    const parsed = queryPixels.split(",").map(Number);
    if (parsed.length === 64 && parsed.every((n) => Number.isFinite(n))) {
      gridPixels = parsed;
      renderGridCells();
      renderPixelsToFreehandCanvas(gridPixels);
      updatePreview8x8(gridPixels);
      const qId = params.get("image_id");
      if (imageIdInput && qId) imageIdInput.value = qId;
      runPredict(gridPixels, null);
      return;
    }
  }
  updatePreview8x8(new Array(64).fill(0));
  renderGridCells();
  resetResultPanel();
}

/* ==================== 3. BATCH PAGE ==================== */
function initBatchPage() {
  const dropzone = document.getElementById("csv-dropzone");
  if (!dropzone) return;

  const DV = window.DigitVision;
  const fileInput = document.getElementById("batch-file-input");
  const fileLabel = document.getElementById("batch-file-label");
  const sampleBtn = document.getElementById("score-sample-batch-btn");
  const errorBox = document.getElementById("batch-error");
  const progressWrap = document.getElementById("batch-progress-wrap");
  const progressBar = document.getElementById("batch-progress-bar");
  const skeletonBox = document.getElementById("batch-skeleton");
  const resultsSection = document.getElementById("batch-results");
  const bandFilter = document.getElementById("batch-band-filter");
  const sortSelect = document.getElementById("batch-sort-select");
  const downloadBtn = document.getElementById("batch-download-results");
  const tbody = document.getElementById("batch-least-body");

  let lastBatchData = null;

  function showError(msg) {
    errorBox.textContent = DV.friendlyError(msg);
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function renderTable() {
    if (!lastBatchData) return;
    const filterVal = bandFilter.value;
    const sortVal = sortSelect.value;

    // Combine least_confident pixel previews with full results if needed
    const pixelMap = new Map();
    (lastBatchData.least_confident || []).forEach((item) => {
      pixelMap.set(item.row_index, item.pixels);
    });

    let rows = (lastBatchData.least_confident || []).slice();
    if (filterVal !== "All") {
      rows = (lastBatchData.results || rows)
        .filter((r) => r.band === filterVal)
        .slice(0, 50)
        .map((r) => ({ ...r, pixels: pixelMap.get(r.row_index) || null }));
    }

    if (sortVal === "conf_asc") {
      rows.sort((a, b) => a.confidence - b.confidence);
    } else if (sortVal === "conf_desc") {
      rows.sort((a, b) => b.confidence - a.confidence);
    } else if (sortVal === "row_asc") {
      rows.sort((a, b) => a.row_index - b.row_index);
    }

    tbody.innerHTML = "";
    if (rows.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7">No rows match the selected confidence filter.</td></tr>';
      return;
    }

    rows.forEach((row) => {
      const tr = document.createElement("tr");
      const labelText =
        row.true_label !== undefined && row.true_label !== null
          ? `${row.true_label} (${row.correct ? "Match" : "Mismatch"})`
          : "Unlabeled";
      const previewCell = row.pixels
        ? '<div class="mini-grid"></div>'
        : '<span class="badge badge-neutral">CSV</span>';
      tr.innerHTML = `
        <td>#${row.row_index}</td>
        <td>${previewCell}</td>
        <td><strong>${row.digit}</strong></td>
        <td>${labelText}</td>
        <td>${(row.confidence * 100).toFixed(1)}%</td>
        <td>${DV.bandBadgeHtml(row.band)}</td>
        <td>${row.action}</td>
      `;
      if (row.pixels) {
        DV.renderMiniGrid(tr.querySelector(".mini-grid"), row.pixels);
      }
      tbody.appendChild(tr);
    });
  }

  async function uploadCsvFile(file) {
    clearError();
    if (!file) {
      showError("Please choose a CSV file first.");
      return;
    }
    if (!file.name.toLowerCase().endsWith(".csv")) {
      showError("Only .csv files are supported. Please upload a valid CSV file with columns p0..p63.");
      return;
    }
    if (file.size === 0) {
      showError("That CSV file is empty.");
      return;
    }

    fileLabel.textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    progressWrap.classList.remove("hidden");
    progressBar.style.width = "35%";
    skeletonBox.classList.remove("hidden");
    resultsSection.classList.add("hidden");

    const fd = new FormData();
    fd.append("file", file);

    try {
      progressBar.style.width = "70%";
      const resp = await fetch("/api/predict_batch", {
        method: "POST",
        body: fd,
      });
      const data = await resp.json();
      progressBar.style.width = "100%";

      if (!resp.ok) {
        showError(data.error || "Unable to score that CSV file.");
        return;
      }

      lastBatchData = data;
      const total = data.total || 0;
      const bands = data.band_summary || { High: 0, Medium: 0, Low: 0 };

      document.getElementById("batch-total").textContent = String(total);
      document.getElementById("batch-high").textContent = String(bands.High || 0);
      document.getElementById("batch-medium").textContent = String(bands.Medium || 0);
      document.getElementById("batch-low").textContent = String(bands.Low || 0);
      document.getElementById("batch-accuracy").textContent =
        data.accuracy !== null && data.accuracy !== undefined
          ? `${(data.accuracy * 100).toFixed(2)}%`
          : "Unlabeled";

      resultsSection.classList.remove("hidden");
      renderTable();
      DV.showToast(`Scored ${total} rows successfully.`);
    } catch (err) {
      showError(DV.friendlyError(err, "Upload failed. Check your connection and try again."));
    } finally {
      skeletonBox.classList.add("hidden");
      setTimeout(() => {
        progressWrap.classList.add("hidden");
        progressBar.style.width = "0%";
      }, 300);
    }
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (ev) => {
    const file = ev.dataTransfer && ev.dataTransfer.files[0];
    if (file) uploadCsvFile(file);
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      uploadCsvFile(fileInput.files[0]);
    }
  });

  if (sampleBtn) {
    sampleBtn.addEventListener("click", async () => {
      sampleBtn.disabled = true;
      try {
        const resp = await fetch("/api/sample_batch");
        const blob = await resp.blob();
        const file = new File([blob], "digits_batch.csv", { type: "text/csv" });
        await uploadCsvFile(file);
      } catch (err) {
        showError(DV.friendlyError(err, "Could not fetch sample CSV."));
      } finally {
        sampleBtn.disabled = false;
      }
    });
  }

  bandFilter.addEventListener("change", renderTable);
  sortSelect.addEventListener("change", renderTable);

  downloadBtn.addEventListener("click", () => {
    if (!lastBatchData || !lastBatchData.results) return;
    const headers = ["row_index", "predicted_digit", "true_label", "correct", "confidence", "band", "action"];
    const rows = lastBatchData.results.map((r) => [
      r.row_index,
      r.digit,
      r.true_label !== undefined && r.true_label !== null ? r.true_label : "",
      r.correct !== undefined && r.correct !== null ? r.correct : "",
      r.confidence,
      r.band,
      r.action,
    ]);
    DV.downloadCsv("digitvision_batch_results.csv", headers, rows);
    DV.showToast("Downloaded batch results CSV.");
  });
}

/* ==================== 4. REVIEW QUEUE PAGE ==================== */
function initReviewPage() {
  const queueContainer = document.getElementById("sqlite-review-body");
  if (!queueContainer) return;

  const DV = window.DigitVision;
  const bandFilter = document.getElementById("review-band-filter");
  const statusFilter = document.getElementById("review-status-filter");
  const countOpen = document.getElementById("count-open");
  const countChecked = document.getElementById("count-checked");
  const countClosed = document.getElementById("count-closed");
  const candidatesBody = document.getElementById("batch-candidates-body");

  function statusBadgeHtml(status) {
    const cls =
      status === "Closed"
        ? "badge-high"
        : status === "Checked"
          ? "badge-primary"
          : "badge-medium";
    return `<span class="badge ${cls}">${status}</span>`;
  }

  function renderSQLiteReviews(data) {
    const counts = data.counts || { Open: 0, Checked: 0, Closed: 0 };
    countOpen.textContent = String(counts.Open || 0);
    countChecked.textContent = String(counts.Checked || 0);
    countClosed.textContent = String(counts.Closed || 0);

    const rows = data.reviews || [];
    queueContainer.innerHTML = "";
    if (rows.length === 0) {
      queueContainer.innerHTML =
        '<tr><td colspan="7"><p class="page-subtitle" style="margin: 8px 0;">No items in the SQLite review queue for this filter yet. Draw a low-confidence digit on Recognise or review a test-batch candidate below.</p></td></tr>';
      return;
    }

    rows.forEach((row) => {
      const tr = document.createElement("tr");
      const confPct = (row.confidence * 100).toFixed(1);
      const activeDigit = row.corrected_digit !== null ? row.corrected_digit : row.predicted_digit;
      tr.innerHTML = `
        <td><div class="mini-grid"></div></td>
        <td>
          <strong>#${row.id}</strong> ${row.image_id || ""}<br>
          <span class="page-subtitle">Pred: <strong>${row.predicted_digit}</strong></span>
        </td>
        <td>
          <div style="min-width: 90px;">
            <div>${confPct}%</div>
            <div class="bar-track"><div class="bar-fill ${row.band.toLowerCase()}" style="width: ${confPct}%"></div></div>
          </div>
        </td>
        <td>${DV.bandBadgeHtml(row.band)}</td>
        <td>${statusBadgeHtml(row.status)}</td>
        <td>
          <div class="controls-row" style="margin: 0; gap: 6px;">
            <input id="rev-digit-${row.id}" class="input-text review-digit-input" type="number" min="0" max="9" value="${activeDigit}" aria-label="Correct digit for review ${row.id}" style="width: 72px;">
            <button class="btn btn-secondary btn-sm" type="button" data-action="confirm" data-id="${row.id}">Confirm</button>
            <button class="btn btn-primary btn-sm" type="button" data-action="correct" data-id="${row.id}">Save Digit</button>
          </div>
        </td>
        <td>
          <div class="controls-row" style="margin: 0; gap: 4px;">
            <button class="btn-chip ${row.status === "Open" ? "active" : ""}" type="button" data-status-btn="Open" data-id="${row.id}">Open</button>
            <button class="btn-chip ${row.status === "Checked" ? "active" : ""}" type="button" data-status-btn="Checked" data-id="${row.id}">Checked</button>
            <button class="btn-chip ${row.status === "Closed" ? "active" : ""}" type="button" data-status-btn="Closed" data-id="${row.id}">Closed</button>
          </div>
        </td>
      `;
      if (row.pixels) {
        DV.renderMiniGrid(tr.querySelector(".mini-grid"), row.pixels);
      }
      queueContainer.appendChild(tr);
    });
  }

  async function refreshReviews() {
    const params = new URLSearchParams();
    if (bandFilter.value) params.set("band", bandFilter.value);
    if (statusFilter.value) params.set("status", statusFilter.value);
    const resp = await fetch(`/api/review?${params.toString()}`);
    if (resp.ok) {
      renderSQLiteReviews(await resp.json());
    }
  }

  async function postReviewUpdate(payload) {
    try {
      const resp = await fetch("/api/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        DV.showToast(data.error || "Could not update review.", true);
        return false;
      }
      await refreshReviews();
      DV.showToast(`Review #${data.id} saved (${data.status}).`);
      return true;
    } catch (err) {
      DV.showToast(DV.friendlyError(err), true);
      return false;
    }
  }

  queueContainer.addEventListener("click", (ev) => {
    const actionBtn = ev.target.closest("[data-action]");
    const statusBtn = ev.target.closest("[data-status-btn]");
    const tr = ev.target.closest("tr");
    if (!tr) return;

    if (actionBtn) {
      const reviewId = Number(actionBtn.getAttribute("data-id"));
      const action = actionBtn.getAttribute("data-action");
      const digitInput = tr.querySelector(".review-digit-input");
      const digitVal = Number(digitInput.value);
      if (!Number.isInteger(digitVal) || digitVal < 0 || digitVal > 9) {
        DV.showToast("Please enter a digit between 0 and 9.", true);
        return;
      }
      postReviewUpdate({
        review_id: reviewId,
        corrected_digit: digitVal,
        status: action === "confirm" ? "Closed" : "Checked",
      });
    } else if (statusBtn) {
      const reviewId = Number(statusBtn.getAttribute("data-id"));
      const nextStatus = statusBtn.getAttribute("data-status-btn");
      postReviewUpdate({ review_id: reviewId, status: nextStatus });
    }
  });

  if (candidatesBody) {
    candidatesBody.addEventListener("click", async (ev) => {
      const btn = ev.target.closest("[data-send-review]");
      if (!btn) return;
      const tr = btn.closest("tr");
      const input = tr.querySelector(".cand-digit-input");
      const digitVal = Number(input.value);
      if (!Number.isInteger(digitVal) || digitVal < 0 || digitVal > 9) {
        DV.showToast("Please enter a digit from 0 to 9.", true);
        return;
      }
      await postReviewUpdate({
        image_id: btn.getAttribute("data-image-id"),
        predicted_digit: Number(btn.getAttribute("data-pred")),
        corrected_digit: digitVal,
        confidence: Number(btn.getAttribute("data-conf")),
        band: btn.getAttribute("data-band"),
        pixels: JSON.parse(btn.getAttribute("data-cand-pixels")),
        status: "Checked",
      });
    });
  }

  bandFilter.addEventListener("change", refreshReviews);
  statusFilter.addEventListener("change", refreshReviews);
  refreshReviews();
}

/* ==================== 5. MODELS PAGE (INTERACTIVE CHARTS) ==================== */
function initModelsPage() {
  const modelSvg = document.getElementById("model-chart-svg");
  if (!modelSvg) return;

  const DV = window.DigitVision;

  async function loadAndRender() {
    let metrics = window.DIGITVISION_METRICS || null;
    try {
      const resp = await fetch("/api/metrics");
      if (resp.ok) metrics = await resp.json();
    } catch (_) {
      // Fall back to inline metrics JSON
    }
    if (!metrics) return;

    renderModelComparisonChart(metrics.models || []);
    renderNoiseChart(metrics.noise_robustness || []);
    renderConfusionMatrix((metrics.test_evaluation && metrics.test_evaluation.confusion_matrix) || []);
    initThresholdSlider(metrics.threshold_tradeoff || []);
  }

  function renderModelComparisonChart(models) {
    const tooltip = document.getElementById("model-chart-tooltip");
    const width = 620;
    const rowH = 42;
    const padL = 175;
    const padR = 72;
    const padT = 18;
    const height = padT + models.length * rowH + 22;
    modelSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const minPct = 92;
    const maxPct = 100;
    const plotW = width - padL - padR;

    const toX = (pct) => padL + ((Math.max(minPct, pct) - minPct) / (maxPct - minPct)) * plotW;

    let svgHtml = "";
    [92, 94, 96, 98, 100].forEach((tick) => {
      const x = toX(tick);
      svgHtml += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${height - 20}" stroke="var(--border)" stroke-dasharray="3 3"/>`;
      svgHtml += `<text x="${x}" y="${height - 5}" text-anchor="middle" fill="var(--text-muted)" font-size="11">${tick}%</text>`;
    });

    models.forEach((m, idx) => {
      const y = padT + idx * rowH;
      const cvPct = m.cv_mean * 100;
      const testPct = m.test_accuracy * 100;
      const wCv = Math.max(4, toX(cvPct) - padL);
      const fill = m.selected ? "var(--primary)" : "#94a3b8";

      svgHtml += `
        <g class="model-bar-group" tabindex="0" role="button"
           aria-label="${m.name}: CV ${cvPct.toFixed(2)} percent, Test ${testPct.toFixed(2)} percent"
           data-info="${m.name} — CV: ${cvPct.toFixed(2)}% (±${(m.cv_std * 100).toFixed(2)}%), Test: ${testPct.toFixed(2)}%, Macro F1: ${m.test_macro_f1.toFixed(4)}, Errors: ${m.test_errors}${m.selected ? " [Selected]" : ""}">
          <text x="${padL - 8}" y="${y + 20}" text-anchor="end" fill="var(--text)" font-size="12" font-weight="${m.selected ? "700" : "500"}">${m.name}</text>
          <rect x="${padL}" y="${y + 6}" width="${wCv}" height="22" rx="6" fill="${fill}" opacity="${m.selected ? "1" : "0.8"}"/>
          <text x="${padL + wCv + 6}" y="${y + 21}" fill="var(--text)" font-size="11" font-weight="700">${cvPct.toFixed(2)}%${m.selected ? " *" : ""}</text>
        </g>
      `;
    });

    modelSvg.innerHTML = svgHtml;
    modelSvg.querySelectorAll(".model-bar-group").forEach((grp) => {
      const show = () => {
        tooltip.textContent = grp.getAttribute("data-info");
      };
      grp.addEventListener("mouseenter", show);
      grp.addEventListener("focus", show);
      grp.addEventListener("click", show);
    });
  }

  function renderNoiseChart(rows) {
    const noiseSvg = document.getElementById("noise-chart-svg");
    const slider = document.getElementById("noise-slider");
    const readout = document.getElementById("noise-readout");
    if (!noiseSvg || rows.length === 0) return;

    const w = 620;
    const h = 250;
    const padL = 46;
    const padR = 20;
    const padT = 18;
    const padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    noiseSvg.setAttribute("viewBox", `0 0 ${w} ${h}`);

    const maxSigma = rows[rows.length - 1].sigma || 5;
    const xOf = (sigma) => padL + (sigma / maxSigma) * plotW;
    const yOf = (pct) => padT + ((100 - pct) / 100) * plotH;

    const pathFunc = rows
      .map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(r.sigma).toFixed(1)} ${yOf(r.function_scaler_accuracy * 100).toFixed(1)}`)
      .join(" ");
    const pathStd = rows
      .map((r, i) => `${i === 0 ? "M" : "L"} ${xOf(r.sigma).toFixed(1)} ${yOf(r.standard_scaler_accuracy * 100).toFixed(1)}`)
      .join(" ");

    function drawNoise(activeSigma) {
      let grid = "";
      [0, 25, 50, 75, 100].forEach((tick) => {
        const y = yOf(tick);
        grid += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="3 3"/>`;
        grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--text-muted)" font-size="11">${tick}%</text>`;
      });
      [0, 1, 2, 3, 4, 5].forEach((s) => {
        const x = xOf(s);
        grid += `<text x="${x}" y="${h - 8}" text-anchor="middle" fill="var(--text-muted)" font-size="11">σ=${s}</text>`;
      });

      const activeRow = rows.reduce((best, r) =>
        Math.abs(r.sigma - activeSigma) < Math.abs(best.sigma - activeSigma) ? r : best
      );
      const ax = xOf(activeRow.sigma);
      const ayFunc = yOf(activeRow.function_scaler_accuracy * 100);
      const ayStd = yOf(activeRow.standard_scaler_accuracy * 100);

      noiseSvg.innerHTML = `
        ${grid}
        <path d="${pathFunc}" fill="none" stroke="var(--primary)" stroke-width="3"/>
        <path d="${pathStd}" fill="none" stroke="var(--low-accent)" stroke-width="2.5" stroke-dasharray="6 4"/>
        <line x1="${ax}" y1="${padT}" x2="${ax}" y2="${h - padB}" stroke="var(--text-muted)" stroke-width="1.5"/>
        <circle cx="${ax}" cy="${ayFunc}" r="6" fill="var(--primary)"/>
        <circle cx="${ax}" cy="${ayStd}" r="6" fill="var(--low-accent)"/>
      `;

      readout.innerHTML = `
        At noise <strong>σ = ${activeRow.sigma.toFixed(1)}</strong>:
        <strong>/16 Scaler: ${(activeRow.function_scaler_accuracy * 100).toFixed(1)}%</strong>
        (mean conf ${(activeRow.function_scaler_mean_confidence * 100).toFixed(1)}%) vs
        <span style="color: var(--low-text); font-weight: 700;">StandardScaler: ${(activeRow.standard_scaler_accuracy * 100).toFixed(1)}%</span>
      `;
    }

    slider.addEventListener("input", () => drawNoise(Number(slider.value)));
    drawNoise(Number(slider.value));
  }

  function renderConfusionMatrix(cm) {
    const cmContainer = document.getElementById("cm-grid");
    const cmTooltip = document.getElementById("cm-tooltip");
    if (!cmContainer || cm.length !== 10) return;

    const maxVal = Math.max(1, ...cm.flat());
    let html = '<div class="cm-head">T\\P</div>';
    for (let c = 0; c < 10; c += 1) {
      html += `<div class="cm-head">${c}</div>`;
    }

    for (let r = 0; r < 10; r += 1) {
      html += `<div class="cm-head">${r}</div>`;
      for (let c = 0; c < 10; c += 1) {
        const val = cm[r][c];
        const ratio = val / maxVal;
        let bg = "var(--surface-alt)";
        let fg = "var(--text)";
        if (val > 0 && r === c) {
          bg = `rgba(79, 70, 229, ${(0.35 + ratio * 0.65).toFixed(2)})`;
          fg = ratio > 0.35 ? "#ffffff" : "var(--text)";
        } else if (val > 0 && r !== c) {
          bg = "var(--low-bg)";
          fg = "var(--low-text)";
        }
        html += `<button type="button" class="cm-cell" style="background:${bg};color:${fg}" data-cm-msg="True ${r} -> Predicted ${c}: ${val} test image(s)">${val}</button>`;
      }
    }
    cmContainer.innerHTML = html;

    cmContainer.querySelectorAll(".cm-cell").forEach((cell) => {
      const update = () => {
        cmTooltip.textContent = cell.getAttribute("data-cm-msg");
      };
      cell.addEventListener("mouseenter", update);
      cell.addEventListener("focus", update);
      cell.addEventListener("click", update);
    });
  }

  function initThresholdSlider(tradeoff) {
    const slider = document.getElementById("threshold-slider");
    const thrLabel = document.getElementById("thr-value-label");
    const autoPctEl = document.getElementById("thr-auto-pct");
    const errEl = document.getElementById("thr-errors");
    const accEl = document.getElementById("thr-acc");
    const revEl = document.getElementById("thr-review");
    if (!slider || tradeoff.length === 0) return;

    function updateThreshold(val) {
      const row = tradeoff.reduce((best, item) =>
        Math.abs(item.threshold - val) < Math.abs(best.threshold - val) ? item : best
      );
      thrLabel.textContent = `${row.threshold.toFixed(2)}`;
      autoPctEl.textContent = `${row.auto_accepted_pct.toFixed(1)}% (${row.auto_accepted_count}/360)`;
      errEl.textContent = String(row.errors_let_through);
      accEl.textContent = `${(row.accepted_accuracy * 100).toFixed(2)}%`;
      revEl.textContent = `${row.review_count} images`;
    }

    slider.addEventListener("input", () => updateThreshold(Number(slider.value)));
    updateThreshold(Number(slider.value));
  }

  const retrainBtn = document.getElementById("retrain-btn");
  const modalBox = document.getElementById("retrain-prototype-banner");
  const closeBtn = document.getElementById("close-retrain-banner");
  if (retrainBtn && modalBox) {
    retrainBtn.addEventListener("click", () => {
      modalBox.classList.remove("hidden");
      DV.showToast("Prototype control: offline training via python -m ml.train.");
    });
  }
  if (closeBtn && modalBox) {
    closeBtn.addEventListener("click", () => modalBox.classList.add("hidden"));
  }

  loadAndRender();
}
