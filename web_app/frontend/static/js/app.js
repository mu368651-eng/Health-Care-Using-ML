/**
 * Clinical Suite Frontend Application Logic
 */

let allDiseases = [];
let currentDisease = null;
let currentPresets = {};
let riskChart = null;
let currentMode = "single"; // "single" or "batch"

// Lucide icon mapping
const ICON_MAP = {
    "heart": "heart-pulse",
    "kidney": "activity",
    "diabetes": "shield-alert",
    "liver": "droplet",
    "stroke": "zap",
    "hypertension": "gauge",
    "copd": "wind"
};

// ============================================================================
// Initialization
// ============================================================================

document.addEventListener("DOMContentLoaded", async () => {
    await fetchDiseases();
    setupEventListeners();
});

function setupEventListeners() {
    // Mode switcher
    document.getElementById("mode-single-btn").addEventListener("click", () => switchMode("single"));
    document.getElementById("mode-batch-btn").addEventListener("click", () => switchMode("batch"));

    // Single Form Submit
    document.getElementById("clinical-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        await evaluatePatientRisk();
    });

    // Reset Form
    document.getElementById("reset-form-btn").addEventListener("click", () => resetForm());

    // Batch Upload
    const batchInput = document.getElementById("batch-csv-input");
    const dropZone = document.getElementById("batch-drop-zone");

    dropZone.addEventListener("click", () => batchInput.click());
    batchInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleBatchFile(e.target.files[0]);
        }
    });

    // Drag and drop
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("border-sky-400", "bg-sky-950/20");
    });
    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("border-sky-400", "bg-sky-950/20");
    });
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("border-sky-400", "bg-sky-950/20");
        if (e.dataTransfer.files.length > 0) {
            handleBatchFile(e.dataTransfer.files[0]);
        }
    });

    // Template Download
    document.getElementById("download-template-btn").addEventListener("click", () => {
        if (!currentDisease) return;
        window.location.href = `/api/download-template/${currentDisease.id}`;
    });
}

// ============================================================================
// Disease Navigation & Data Fetching
// ============================================================================

async function fetchDiseases() {
    try {
        const res = await fetch("/api/diseases");
        allDiseases = await res.json();
        renderSidebar();
        if (allDiseases.length > 0) {
            await selectDisease(allDiseases[0].id);
        }
    } catch (err) {
        console.error("Failed to load diseases:", err);
    }
}

function renderSidebar() {
    const list = document.getElementById("disease-nav-list");
    list.innerHTML = "";

    allDiseases.forEach(d => {
        const item = document.createElement("button");
        item.id = `nav-${d.id}`;
        item.className = "w-full text-left p-3.5 rounded-xl transition flex items-center justify-between tab-inactive";
        item.innerHTML = `
            <div class="flex items-center space-x-3 truncate">
                <div class="w-9 h-9 rounded-lg bg-slate-800/80 flex items-center justify-center text-sky-400 border border-slate-700">
                    <i data-lucide="${d.icon || 'activity'}" class="w-4 h-4"></i>
                </div>
                <div class="truncate">
                    <div class="font-medium text-sm text-slate-200">${d.name}</div>
                    <div class="text-xs text-slate-400">${d.badge}</div>
                </div>
            </div>
            <span class="text-[10px] px-2 py-0.5 rounded-full bg-slate-800 text-sky-300 font-mono border border-slate-700">${d.category}</span>
        `;
        item.addEventListener("click", () => selectDisease(d.id));
        list.appendChild(item);
    });

    if (window.lucide) lucide.createIcons();
}

async function selectDisease(diseaseId) {
    currentDisease = allDiseases.find(d => d.id === diseaseId);
    if (!currentDisease) return;

    // Update active sidebar tab
    allDiseases.forEach(d => {
        const el = document.getElementById(`nav-${d.id}`);
        if (el) {
            el.className = (d.id === diseaseId)
                ? "w-full text-left p-3.5 rounded-xl transition flex items-center justify-between tab-active shadow-lg"
                : "w-full text-left p-3.5 rounded-xl transition flex items-center justify-between tab-inactive";
        }
    });

    // Update header info
    document.getElementById("current-disease-title").textContent = currentDisease.name;
    document.getElementById("current-disease-desc").textContent = currentDisease.description;
    document.getElementById("current-disease-benchmark").textContent = currentDisease.benchmark;
    document.getElementById("current-disease-badge").textContent = currentDisease.badge;

    // Fetch presets
    try {
        const res = await fetch(`/api/presets/${diseaseId}`);
        currentPresets = await res.json();
        renderPresetButtons();
    } catch (e) {
        currentPresets = {};
        renderPresetButtons();
    }

    // Build form fields
    buildDynamicForm();

    // Reset results panel
    resetResultsCard();

    // Refresh lucide icons
    if (window.lucide) lucide.createIcons();
}

// ============================================================================
// Form Construction & Presets
// ============================================================================

function renderPresetButtons() {
    const container = document.getElementById("preset-buttons-container");
    container.innerHTML = "";

    const presetConfigs = [
        { key: "healthy", label: "Healthy Patient", color: "bg-emerald-950/40 text-emerald-300 border-emerald-600/40 hover:bg-emerald-900/50" },
        { key: "moderate", label: "Moderate Risk", color: "bg-amber-950/40 text-amber-300 border-amber-600/40 hover:bg-amber-900/50" },
        { key: "high_risk", label: "High Risk Profile", color: "bg-rose-950/40 text-rose-300 border-rose-600/40 hover:bg-rose-900/50" }
    ];

    presetConfigs.forEach(cfg => {
        if (currentPresets[cfg.key]) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = `px-3 py-1.5 text-xs font-medium rounded-lg border transition shadow-sm ${cfg.color}`;
            btn.innerHTML = `<span class="inline-block w-2 h-2 rounded-full mr-1.5 ${cfg.key === 'healthy' ? 'bg-emerald-400' : cfg.key === 'moderate' ? 'bg-amber-400' : 'bg-rose-400'}"></span>${cfg.label}`;
            btn.title = currentPresets[cfg.key].description;
            btn.addEventListener("click", () => applyPreset(cfg.key));
            container.appendChild(btn);
        }
    });
}

function buildDynamicForm() {
    const container = document.getElementById("form-fields-container");
    container.innerHTML = "";

    if (!currentDisease || !currentDisease.fields) return;

    // Group fields by category
    const categories = {};
    currentDisease.fields.forEach(f => {
        const cat = f.category || "General Clinical Parameters";
        if (!categories[cat]) categories[cat] = [];
        categories[cat].push(f);
    });

    Object.keys(categories).forEach(catName => {
        const section = document.createElement("div");
        section.className = "mb-6";

        section.innerHTML = `
            <div class="flex items-center space-x-2 mb-3 pb-1 border-b border-slate-700/60">
                <span class="text-xs font-semibold tracking-wider uppercase text-sky-400">${catName}</span>
            </div>
            <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4" id="cat-grid-${catName.replace(/\s+/g, '-')}"></div>
        `;

        container.appendChild(section);
        const grid = section.querySelector(`#cat-grid-${catName.replace(/\s+/g, '-')}`);

        categories[catName].forEach(field => {
            const fieldWrapper = document.createElement("div");
            fieldWrapper.className = "flex flex-col space-y-1.5";

            let inputHtml = "";
            if (field.type === "select") {
                const optionsHtml = field.options.map(opt => `
                    <option value="${opt.value}" ${opt.value === field.default ? 'selected' : ''}>${opt.label}</option>
                `).join("");
                inputHtml = `
                    <select name="${field.name}" id="field-${field.name}" class="bg-slate-900 border border-slate-700 text-slate-100 rounded-lg px-3 py-2 text-sm focus:border-sky-400 focus:ring-1 focus:ring-sky-400 transition">
                        ${optionsHtml}
                    </select>
                `;
            } else {
                const step = field.step ? `step="${field.step}"` : 'step="any"';
                const min = field.min !== undefined ? `min="${field.min}"` : "";
                const max = field.max !== undefined ? `max="${field.max}"` : "";
                inputHtml = `
                    <input type="number" name="${field.name}" id="field-${field.name}" value="${field.default}" ${step} ${min} ${max} class="bg-slate-900 border border-slate-700 text-slate-100 rounded-lg px-3 py-2 text-sm focus:border-sky-400 focus:ring-1 focus:ring-sky-400 transition">
                `;
            }

            fieldWrapper.innerHTML = `
                <div class="flex items-center justify-between text-xs">
                    <label for="field-${field.name}" class="text-slate-300 font-medium">${field.label}</label>
                    ${field.unit ? `<span class="text-slate-500 font-mono text-[11px]">${field.unit}</span>` : ''}
                </div>
                ${inputHtml}
            `;

            grid.appendChild(fieldWrapper);
        });
    });
}

function applyPreset(presetKey) {
    const preset = currentPresets[presetKey];
    if (!preset || !preset.data) return;

    Object.keys(preset.data).forEach(fieldKey => {
        const input = document.getElementById(`field-${fieldKey}`);
        if (input) {
            input.value = preset.data[fieldKey];
            // Brief visual highlight
            input.classList.add("border-sky-400", "bg-sky-950/30");
            setTimeout(() => {
                input.classList.remove("border-sky-400", "bg-sky-950/30");
            }, 600);
        }
    });

    // Automatically evaluate preset for instant response
    evaluatePatientRisk();
}

function resetForm() {
    if (!currentDisease) return;
    currentDisease.fields.forEach(f => {
        const input = document.getElementById(`field-${f.name}`);
        if (input) input.value = f.default;
    });
    resetResultsCard();
}

// ============================================================================
// Single Risk Evaluation
// ============================================================================

async function evaluatePatientRisk() {
    if (!currentDisease) return;

    const form = document.getElementById("clinical-form");
    const formData = new FormData(form);
    const payload = {};

    formData.forEach((val, key) => {
        // Detect number conversion
        const fieldMeta = currentDisease.fields.find(f => f.name === key);
        if (fieldMeta && fieldMeta.type === "number") {
            payload[key] = parseFloat(val);
        } else if (fieldMeta && fieldMeta.type === "select") {
            // Check if option value was numeric
            const isNumeric = fieldMeta.options.some(o => typeof o.value === "number");
            payload[key] = isNumeric ? parseFloat(val) : val;
        } else {
            payload[key] = val;
        }
    });

    const submitBtn = document.getElementById("evaluate-btn");
    const originalBtnText = submitBtn.innerHTML;
    submitBtn.disabled = true;
    submitBtn.innerHTML = `<svg class="animate-spin -ml-1 mr-2 h-4 w-4 text-white inline" fill="none" viewBox="0 0 24 24"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg> Computing Probabilities...`;

    try {
        const res = await fetch(`/api/predict/${currentDisease.id}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Inference failed");
        }

        const result = await res.json();
        renderPredictionResults(result);
    } catch (err) {
        alert("Prediction Error: " + err.message);
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerHTML = originalBtnText;
    }
}

function renderPredictionResults(res) {
    const resultsContainer = document.getElementById("results-card");
    resultsContainer.classList.remove("opacity-50");

    // Risk level banner
    const badge = document.getElementById("result-risk-badge");
    badge.textContent = `${res.risk_level.toUpperCase()} RISK`;

    // Colors
    let colorClass = "bg-emerald-950/70 text-emerald-300 border-emerald-500/50 risk-glow-green";
    let strokeColor = "#10b981"; // Emerald

    if (res.risk_color === "amber" || res.risk_level === "Moderate") {
        colorClass = "bg-amber-950/70 text-amber-300 border-amber-500/50 risk-glow-amber";
        strokeColor = "#f59e0b"; // Amber
    } else if (res.risk_color === "red" || res.risk_level === "High") {
        colorClass = "bg-rose-950/70 text-rose-300 border-rose-500/50 risk-glow-red";
        strokeColor = "#f43f5e"; // Rose
    }

    badge.className = `px-3.5 py-1 text-xs font-bold rounded-full border transition ${colorClass}`;

    // Prediction label
    document.getElementById("result-prediction-label").textContent = res.prediction_label;

    // Animated Circle Gauge (circumference = 2 * pi * 40 = ~251.2)
    const circumference = 251.2;
    const offset = circumference - (res.percentage / 100) * circumference;
    const circle = document.getElementById("gauge-progress-circle");
    circle.style.strokeDashoffset = offset;
    circle.style.stroke = strokeColor;

    // Percentage number text
    document.getElementById("gauge-percentage-text").textContent = `${res.percentage}%`;

    // Advice / guidance
    document.getElementById("result-advice-text").textContent = res.advice;

    // Key indicators list
    const indicatorsList = document.getElementById("result-indicators-list");
    indicatorsList.innerHTML = "";
    (res.key_indicators || []).forEach(ind => {
        const li = document.createElement("li");
        li.className = "flex items-start space-x-2 text-xs text-slate-300";
        li.innerHTML = `
            <span class="w-1.5 h-1.5 rounded-full mt-1.5 flex-shrink-0" style="background-color: ${strokeColor}"></span>
            <span>${ind}</span>
        `;
        indicatorsList.appendChild(li);
    });

    // Update Chart.js breakdown
    updateBreakdownChart(res.breakdown, strokeColor);
}

function resetResultsCard() {
    const resultsContainer = document.getElementById("results-card");
    resultsContainer.classList.add("opacity-50");

    document.getElementById("result-risk-badge").textContent = "PENDING EVALUATION";
    document.getElementById("result-risk-badge").className = "px-3.5 py-1 text-xs font-bold rounded-full border bg-slate-800 text-slate-400 border-slate-700";
    document.getElementById("result-prediction-label").textContent = "Awaiting patient input data";
    document.getElementById("gauge-progress-circle").style.strokeDashoffset = "251.2";
    document.getElementById("gauge-percentage-text").textContent = "0.0%";
    document.getElementById("result-advice-text").textContent = "Submit the clinical form or click any preset profile above to evaluate risk.";
    document.getElementById("result-indicators-list").innerHTML = "<li class='text-xs text-slate-500'>Awaiting assessment</li>";

    if (riskChart) {
        riskChart.destroy();
        riskChart = null;
    }
}

function updateBreakdownChart(breakdown, accentColor) {
    const ctx = document.getElementById("breakdown-chart").getContext("2d");
    if (riskChart) riskChart.destroy();

    const labels = Object.keys(breakdown);
    const dataValues = Object.values(breakdown).map(v => (v * 100).toFixed(1));

    riskChart = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: labels,
            datasets: [{
                data: dataValues,
                backgroundColor: [
                    accentColor,
                    "#3b82f6",
                    "#6366f1",
                    "#10b981",
                    "#94a3b8"
                ],
                borderWidth: 2,
                borderColor: "#0f172a"
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        color: "#94a3b8",
                        font: { size: 11 }
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            return ` ${context.label}: ${context.raw}%`;
                        }
                    }
                }
            },
            cutout: "65%"
        }
    });
}

// ============================================================================
// Mode Switcher (Single vs Batch)
// ============================================================================

function switchMode(mode) {
    currentMode = mode;
    const singleContainer = document.getElementById("single-mode-view");
    const batchContainer = document.getElementById("batch-mode-view");
    const singleBtn = document.getElementById("mode-single-btn");
    const batchBtn = document.getElementById("mode-batch-btn");

    if (mode === "single") {
        singleContainer.classList.remove("hidden");
        batchContainer.classList.add("hidden");
        singleBtn.className = "px-4 py-2 text-xs font-semibold rounded-lg bg-sky-500 text-white shadow-md shadow-sky-500/20";
        batchBtn.className = "px-4 py-2 text-xs font-semibold rounded-lg text-slate-400 hover:text-white";
    } else {
        singleContainer.classList.add("hidden");
        batchContainer.classList.remove("hidden");
        singleBtn.className = "px-4 py-2 text-xs font-semibold rounded-lg text-slate-400 hover:text-white";
        batchBtn.className = "px-4 py-2 text-xs font-semibold rounded-lg bg-sky-500 text-white shadow-md shadow-sky-500/20";
    }
}

// ============================================================================
// Batch File Processing
// ============================================================================

async function handleBatchFile(file) {
    if (!currentDisease) return;

    const summaryEl = document.getElementById("batch-summary-stats");
    const tableContainer = document.getElementById("batch-results-table-container");
    const tableBody = document.getElementById("batch-table-body");

    const formData = new FormData();
    formData.append("file", file);

    const statusEl = document.getElementById("batch-status-text");
    statusEl.textContent = `Scoring ${file.name} against ${currentDisease.name} model...`;

    try {
        const res = await fetch(`/api/predict-batch/${currentDisease.id}`, {
            method: "POST",
            body: formData
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Batch processing failed.");
        }

        const data = await res.json();
        statusEl.textContent = `Completed! Scored ${data.total_records} patients successfully.`;

        // Render summary cards
        document.getElementById("batch-total-count").textContent = data.total_records;
        document.getElementById("batch-high-risk-count").textContent = data.high_risk_count;
        document.getElementById("batch-mod-risk-count").textContent = data.moderate_risk_count;
        document.getElementById("batch-low-risk-count").textContent = data.low_risk_count;
        document.getElementById("batch-avg-prob").textContent = `${data.average_probability}%`;

        summaryEl.classList.remove("hidden");
        tableContainer.classList.remove("hidden");

        // Populate table
        tableBody.innerHTML = "";
        data.patients.forEach(p => {
            const tr = document.createElement("tr");
            tr.className = "border-b border-slate-800 hover:bg-slate-800/40 transition text-xs";

            let pillClass = "bg-emerald-950/50 text-emerald-400 border border-emerald-500/30";
            if (p.risk_level === "Moderate") pillClass = "bg-amber-950/50 text-amber-400 border border-amber-500/30";
            if (p.risk_level === "High") pillClass = "bg-rose-950/50 text-rose-400 border border-rose-500/30";

            tr.innerHTML = `
                <td class="p-3 font-mono text-slate-400">#${p.row_index}</td>
                <td class="p-3">
                    <span class="px-2.5 py-1 rounded-full text-[11px] font-semibold ${pillClass}">${p.risk_level}</span>
                </td>
                <td class="p-3 font-mono font-medium ${p.risk_color === 'red' ? 'text-rose-400' : p.risk_color === 'amber' ? 'text-amber-400' : 'text-emerald-400'}">${p.probability}%</td>
                <td class="p-3 text-slate-200">${p.prediction_label}</td>
                <td class="p-3 text-slate-400 max-w-xs truncate" title="${p.advice}">${p.advice}</td>
            `;
            tableBody.appendChild(tr);
        });
    } catch (err) {
        statusEl.textContent = "Error: " + err.message;
        alert("Batch Scoring Error: " + err.message);
    }
}
