/**
 * MedPredict AI — Bio-Glass Clinical Suite Frontend Logic
 * Integrates specialty-accented palettes, reactive Three.js Risk Bio-Orb,
 * synchronized count-up animations, and batch CSV scoring.
 */

let allDiseases = [];
let currentDisease = null;
let currentPresets = {};
let riskChart = null;
let bioOrb = null;
let currentMode = "single"; // "single" or "batch"
let countUpRaf = null;
let roomTransitionToken = 0;
let currentDiseaseIndex = -1;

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
    if (window.RiskBioOrb) {
        bioOrb = new window.RiskBioOrb("bio-orb-canvas", "bio-orb-fallback");
    }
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

    // Keep gliding sidebar pill aligned on viewport resize
    window.addEventListener("resize", () => {
        if (currentDisease) moveSidebarPill(currentDisease.id, true);
        closeAllCustomSelects();
    });

    // Close open custom dropdowns on outside click
    document.addEventListener("click", (e) => {
        if (!e.target.closest(".custom-select-wrap")) {
            closeAllCustomSelects();
        }
    });
}

// ============================================================================
// Disease Navigation & Spatial Specialty Switching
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
        item.type = "button";
        item.className = "w-full text-left p-3 rounded-xl transition flex items-start gap-3 tab-inactive";
        item.innerHTML = `
            <div class="nav-icon-wrap w-9 h-9 rounded-lg bg-slate-800/80 flex items-center justify-center text-slate-300 border border-slate-700/80 shrink-0 mt-0.5">
                <i data-lucide="${d.icon || ICON_MAP[d.id] || 'activity'}" class="w-4 h-4"></i>
            </div>
            <div class="min-w-0 flex-1">
                <div class="font-semibold text-sm text-slate-100 leading-tight">${d.name}</div>
                <div class="flex items-center flex-wrap gap-1.5 mt-1">
                    <span class="text-[11px] text-slate-400 leading-none">${d.badge}</span>
                    <span class="nav-category-badge text-[10px] px-1.5 py-0.5 rounded-md bg-slate-800/90 text-slate-300 font-mono border border-slate-700/80 leading-none">${d.category}</span>
                </div>
            </div>
        `;
        item.addEventListener("click", () => selectDisease(d.id));
        list.appendChild(item);
    });

    if (window.lucide) lucide.createIcons();
}

function moveSidebarPill(diseaseId, instant = false) {
    const pill = document.getElementById("sidebar-active-pill");
    const targetBtn = document.getElementById(`nav-${diseaseId}`);
    if (!pill || !targetBtn) return;

    if (instant) {
        const prevTransition = pill.style.transition;
        pill.style.transition = "none";
        pill.style.transform = `translate3d(${targetBtn.offsetLeft}px, ${targetBtn.offsetTop}px, 0)`;
        pill.style.width = `${targetBtn.offsetWidth}px`;
        pill.style.height = `${targetBtn.offsetHeight}px`;
        pill.style.opacity = "1";
        void pill.offsetWidth;
        pill.style.transition = prevTransition;
        return;
    }

    pill.style.transform = `translate3d(${targetBtn.offsetLeft}px, ${targetBtn.offsetTop}px, 0)`;
    pill.style.width = `${targetBtn.offsetWidth}px`;
    pill.style.height = `${targetBtn.offsetHeight}px`;
    pill.style.opacity = "1";
}

function triggerBannerShimmer() {
    const bar = document.querySelector("#disease-banner .banner-shimmer-bar");
    if (!bar) return;
    bar.classList.remove("is-sweeping");
    void bar.offsetWidth;
    bar.classList.add("is-sweeping");
}

function triggerPanelReveal(elementId, direction = 0) {
    const el = document.getElementById(elementId);
    if (!el) return;
    el.classList.remove("panel-enter", "room-exit-up", "room-exit-down", "room-enter-from-below", "room-enter-from-above");
    void el.offsetWidth;
    if (direction > 0) {
        el.classList.add("room-enter-from-below");
    } else if (direction < 0) {
        el.classList.add("room-enter-from-above");
    } else {
        el.classList.add("panel-enter");
    }
}

async function selectDisease(diseaseId) {
    const newIndex = allDiseases.findIndex(d => d.id === diseaseId);
    if (newIndex === -1) return;

    const isInitialLoad = currentDiseaseIndex === -1;
    if (!isInitialLoad && currentDisease && currentDisease.id === diseaseId) return;

    const direction = isInitialLoad ? 1 : (newIndex > currentDiseaseIndex ? 1 : -1);
    const myToken = ++roomTransitionToken;

    currentDisease = allDiseases[newIndex];
    currentDiseaseIndex = newIndex;

    // 1. Update active sidebar tab styling & glide the shared pill immediately
    allDiseases.forEach(d => {
        const el = document.getElementById(`nav-${d.id}`);
        if (el) {
            el.className = (d.id === diseaseId)
                ? "w-full text-left p-3 rounded-xl transition flex items-start gap-3 tab-active"
                : "w-full text-left p-3 rounded-xl transition flex items-start gap-3 tab-inactive";
        }
    });
    moveSidebarPill(diseaseId, isInitialLoad);

    // 2. Shift global Bio-Glass specialty palette
    document.body.setAttribute("data-specialty", diseaseId);

    // 3. Drive Three.js Bio-Orb Z-depth push + spin impulse + shader morph
    if (bioOrb) {
        bioOrb.setSpecialty(diseaseId, !isInitialLoad, direction);
        const patternLabel = document.getElementById("bio-orb-pattern-label");
        if (patternLabel) patternLabel.textContent = bioOrb.getPatternLabel();
    }

    const bannerEl = document.getElementById("disease-banner");
    const formPanelEl = document.getElementById("form-panel");

    // 4. Kick off presets fetch in parallel with exit motion for zero perceived lag
    const presetsPromise = fetch(`/api/presets/${diseaseId}`)
        .then(res => (res.ok ? res.json() : {}))
        .catch(() => ({}));

    if (!isInitialLoad && currentMode === "single") {
        const exitClass = direction > 0 ? "room-exit-up" : "room-exit-down";
        if (bannerEl) {
            bannerEl.classList.remove("panel-enter", "room-enter-from-below", "room-enter-from-above", "room-exit-up", "room-exit-down");
            bannerEl.classList.add(exitClass);
        }
        if (formPanelEl) {
            formPanelEl.classList.remove("panel-enter", "room-enter-from-below", "room-enter-from-above", "room-exit-up", "room-exit-down");
            formPanelEl.classList.add(exitClass);
        }
        await new Promise(resolve => setTimeout(resolve, 120));
    }

    const presets = await presetsPromise;
    // Cancel cleanly if user clicked another specialty while transitioning
    if (myToken !== roomTransitionToken) return;

    // 5. Swap header info & presets
    document.getElementById("current-disease-title").textContent = currentDisease.name;
    document.getElementById("current-disease-desc").textContent = currentDisease.description;
    document.getElementById("current-disease-benchmark").textContent = currentDisease.benchmark;
    document.getElementById("current-disease-badge").textContent = currentDisease.badge;

    currentPresets = presets;
    renderPresetButtons();

    // 6. Rebuild form with capped staggered category cascade
    buildDynamicForm(!isInitialLoad);

    // 7. Reset results card (without re-triggering another warp impulse)
    resetResultsCard(true);

    // 8. Direction-aware entrance + razor-thin shimmer sweep
    if (isInitialLoad) {
        triggerPanelReveal("disease-banner", 0);
        triggerPanelReveal("form-panel", 0);
        // Align pill again after fonts/icons finish first layout pass
        requestAnimationFrame(() => moveSidebarPill(diseaseId, true));
    } else {
        triggerPanelReveal("disease-banner", direction);
        triggerPanelReveal("form-panel", direction);
        triggerBannerShimmer();
    }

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
        { key: "healthy", label: "Healthy Patient", color: "bg-emerald-950/45 text-emerald-300 border-emerald-500/40 hover:bg-emerald-900/50" },
        { key: "moderate", label: "Moderate Risk", color: "bg-amber-950/45 text-amber-300 border-amber-500/40 hover:bg-amber-900/50" },
        { key: "high_risk", label: "High Risk Profile", color: "bg-rose-950/45 text-rose-300 border-rose-500/40 hover:bg-rose-900/50" }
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

function buildDynamicForm(animateStagger = false) {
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

    Object.keys(categories).forEach((catName, idx) => {
        const section = document.createElement("div");
        section.className = animateStagger ? "mb-5 last:mb-0 form-section-stagger" : "mb-5 last:mb-0";
        if (animateStagger) {
            // 35ms stagger capped at 210ms so long forms (e.g., Diabetes) feel instant
            const delayMs = Math.min(idx * 35, 210);
            section.style.setProperty("--stagger-delay", `${delayMs}ms`);
        }
        const safeId = catName.replace(/[^a-zA-Z0-9]+/g, "-");

        section.innerHTML = `
            <div class="flex items-center space-x-2 mb-3 pb-1.5 accent-section-line">
                <span class="text-[11px] font-semibold tracking-wider uppercase accent-text">${catName}</span>
            </div>
            <div class="grid grid-cols-1 sm:grid-cols-2 2xl:grid-cols-3 gap-3.5" id="cat-grid-${safeId}"></div>
        `;

        container.appendChild(section);
        const grid = section.querySelector(`#cat-grid-${safeId}`);

        categories[catName].forEach(field => {
            const fieldWrapper = document.createElement("div");
            fieldWrapper.className = "flex flex-col space-y-1.5 min-w-0";

            let inputHtml = "";
            if (field.type === "select") {
                const optionsHtml = field.options.map(opt => `
                    <option value="${opt.value}" ${opt.value === field.default ? 'selected' : ''}>${opt.label}</option>
                `).join("");
                const defaultOpt = field.options.find(o => o.value === field.default) || field.options[0];
                const customItemsHtml = field.options.map((opt, optIdx) => {
                    const isSel = opt.value === field.default;
                    const optDelay = Math.min(optIdx * 18, 90);
                    return `
                        <li role="option" class="custom-select-option ${isSel ? 'is-selected' : ''}" data-value="${opt.value}" aria-selected="${isSel ? 'true' : 'false'}" style="--opt-delay: ${optDelay}ms">
                            <span>${opt.label}</span>
                            <svg class="custom-select-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>
                        </li>
                    `;
                }).join("");
                inputHtml = `
                    <div class="custom-select-wrap" id="select-wrap-${field.name}">
                        <select name="${field.name}" id="field-${field.name}" tabindex="-1" aria-hidden="true" class="custom-select-native">
                            ${optionsHtml}
                        </select>
                        <button type="button" class="custom-select-trigger" id="select-trigger-${field.name}" aria-haspopup="listbox" aria-expanded="false" aria-controls="select-menu-${field.name}">
                            <span class="custom-select-label">${defaultOpt ? defaultOpt.label : ''}</span>
                            <svg class="custom-select-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>
                        </button>
                        <ul role="listbox" id="select-menu-${field.name}" class="custom-select-menu">
                            ${customItemsHtml}
                        </ul>
                    </div>
                `;
            } else {
                const stepVal = field.step !== undefined ? field.step : 1;
                const step = field.step ? `step="${field.step}"` : 'step="any"';
                const min = field.min !== undefined ? `min="${field.min}"` : "";
                const max = field.max !== undefined ? `max="${field.max}"` : "";
                inputHtml = `
                    <div class="num-stepper-wrap">
                        <input type="number" name="${field.name}" id="field-${field.name}" value="${field.default}" ${step} ${min} ${max} data-stepper-step="${stepVal}" class="num-stepper-input w-full min-w-0 bg-slate-900/90 border border-slate-700/90 text-slate-100 rounded-lg px-3 py-2 text-sm">
                        <div class="num-stepper-controls">
                            <button type="button" class="num-stepper-btn" data-step-dir="-1" data-target="field-${field.name}" aria-label="Decrease ${field.label}" title="Decrease">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round"><path d="M5 12h14"/></svg>
                            </button>
                            <button type="button" class="num-stepper-btn" data-step-dir="1" data-target="field-${field.name}" aria-label="Increase ${field.label}" title="Increase">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round"><path d="M5 12h14M12 5v14"/></svg>
                            </button>
                        </div>
                    </div>
                `;
            }

            fieldWrapper.innerHTML = `
                <div class="flex items-baseline justify-between gap-2 text-xs">
                    <label for="field-${field.name}" class="text-slate-300 font-medium leading-snug">${field.label}</label>
                    ${field.unit ? `<span class="text-slate-500 font-mono text-[10px] shrink-0">${field.unit}</span>` : ''}
                </div>
                ${inputHtml}
            `;

            grid.appendChild(fieldWrapper);
            if (field.type === "select") {
                bindCustomSelect(fieldWrapper);
            } else {
                bindNumberStepper(fieldWrapper);
            }
        });
    });
}

// ============================================================================
// Custom Animated Bio-Glass Select Controls
// ============================================================================

function closeAllCustomSelects(exceptWrap = null) {
    document.querySelectorAll(".custom-select-wrap.is-open").forEach(wrap => {
        if (wrap === exceptWrap) return;
        wrap.classList.remove("is-open", "open-up");
        const trigger = wrap.querySelector(".custom-select-trigger");
        if (trigger) trigger.setAttribute("aria-expanded", "false");
        wrap.querySelectorAll(".custom-select-option.is-highlighted").forEach(o => o.classList.remove("is-highlighted"));
        const parentSec = wrap.closest(".mb-5");
        if (parentSec && !parentSec.querySelector(".custom-select-wrap.is-open")) {
            parentSec.classList.remove("form-section-elevated");
        }
    });
}

function syncCustomSelect(selectEl) {
    if (!selectEl) return;
    const wrap = selectEl.closest(".custom-select-wrap");
    if (!wrap) return;
    const labelEl = wrap.querySelector(".custom-select-label");
    const options = wrap.querySelectorAll(".custom-select-option");
    const currentVal = String(selectEl.value);

    let matchedText = "";
    options.forEach(opt => {
        const isSel = String(opt.dataset.value) === currentVal;
        opt.classList.toggle("is-selected", isSel);
        opt.setAttribute("aria-selected", isSel ? "true" : "false");
        if (isSel) {
            const span = opt.querySelector("span");
            matchedText = span ? span.textContent : opt.textContent;
        }
    });
    if (labelEl && matchedText) labelEl.textContent = matchedText;
}

function bindCustomSelect(wrapper) {
    const wrap = wrapper.querySelector(".custom-select-wrap");
    if (!wrap) return;
    const selectEl = wrap.querySelector(".custom-select-native");
    const trigger = wrap.querySelector(".custom-select-trigger");
    const menu = wrap.querySelector(".custom-select-menu");
    const options = Array.from(wrap.querySelectorAll(".custom-select-option"));
    let highlightedIdx = -1;

    const setHighlight = (idx) => {
        options.forEach((o, i) => o.classList.toggle("is-highlighted", i === idx));
        highlightedIdx = idx;
        if (idx >= 0 && options[idx]) {
            options[idx].scrollIntoView({ block: "nearest" });
        }
    };

    const openMenu = () => {
        closeAllCustomSelects(wrap);
        // Auto-flip upward if close to viewport bottom
        const rect = trigger.getBoundingClientRect();
        const estimatedHeight = Math.min(options.length * 36 + 12, 236);
        const spaceBelow = window.innerHeight - rect.bottom;
        const shouldFlipUp = spaceBelow < estimatedHeight && rect.top > estimatedHeight;
        wrap.classList.toggle("open-up", shouldFlipUp);

        const parentSec = wrap.closest(".mb-5");
        if (parentSec) parentSec.classList.add("form-section-elevated");

        wrap.classList.add("is-open");
        trigger.setAttribute("aria-expanded", "true");

        const selIdx = options.findIndex(o => o.classList.contains("is-selected"));
        setHighlight(selIdx >= 0 ? selIdx : 0);
    };

    const closeMenu = () => {
        wrap.classList.remove("is-open", "open-up");
        trigger.setAttribute("aria-expanded", "false");
        setHighlight(-1);
        const parentSec = wrap.closest(".mb-5");
        if (parentSec && !parentSec.querySelector(".custom-select-wrap.is-open")) {
            parentSec.classList.remove("form-section-elevated");
        }
    };

    const commitOption = (opt) => {
        if (!opt) return;
        selectEl.value = opt.dataset.value;
        syncCustomSelect(selectEl);
        selectEl.dispatchEvent(new Event("change", { bubbles: true }));
        closeMenu();
        trigger.focus();
    };

    trigger.addEventListener("click", (e) => {
        e.stopPropagation();
        if (wrap.classList.contains("is-open")) {
            closeMenu();
        } else {
            openMenu();
        }
    });

    trigger.addEventListener("keydown", (e) => {
        const isOpen = wrap.classList.contains("is-open");
        if (e.key === "ArrowDown") {
            e.preventDefault();
            if (!isOpen) {
                openMenu();
            } else {
                setHighlight((highlightedIdx + 1) % options.length);
            }
        } else if (e.key === "ArrowUp") {
            e.preventDefault();
            if (!isOpen) {
                openMenu();
            } else {
                setHighlight((highlightedIdx - 1 + options.length) % options.length);
            }
        } else if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            if (!isOpen) {
                openMenu();
            } else if (highlightedIdx >= 0) {
                commitOption(options[highlightedIdx]);
            }
        } else if (e.key === "Escape" && isOpen) {
            e.preventDefault();
            closeMenu();
        }
    });

    options.forEach((opt, idx) => {
        opt.addEventListener("mouseenter", () => setHighlight(idx));
        opt.addEventListener("click", (e) => {
            e.stopPropagation();
            commitOption(opt);
        });
    });

    if (menu) {
        menu.addEventListener("click", (e) => e.stopPropagation());
    }
}

function stepNumberInput(input, direction) {
    if (!input) return;
    const rawStep = parseFloat(input.dataset.stepperStep);
    const step = Number.isFinite(rawStep) && rawStep > 0 ? rawStep : 1;
    const min = input.min !== "" ? parseFloat(input.min) : -Infinity;
    const max = input.max !== "" ? parseFloat(input.max) : Infinity;

    const current = parseFloat(input.value);
    const base = Number.isFinite(current) ? current : (Number.isFinite(min) ? min : 0);

    // Avoid floating-point drift (e.g. 0.1 + 0.2 -> 0.30000000000000004)
    const stepStr = String(step);
    const decimals = stepStr.includes(".") ? stepStr.split(".")[1].length : 0;

    let next = base + direction * step;
    next = Math.min(max, Math.max(min, next));
    input.value = decimals > 0 ? next.toFixed(decimals) : String(Math.round(next));

    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
}

function bindNumberStepper(wrapper) {
    const buttons = wrapper.querySelectorAll(".num-stepper-btn");
    buttons.forEach(btn => {
        let holdTimeout = null;
        let holdInterval = null;
        let didHoldRepeat = false;

        const targetId = btn.dataset.target;
        const dir = parseInt(btn.dataset.stepDir, 10) || 1;

        const stopHold = () => {
            if (holdTimeout) {
                clearTimeout(holdTimeout);
                holdTimeout = null;
            }
            if (holdInterval) {
                clearInterval(holdInterval);
                holdInterval = null;
            }
        };

        btn.addEventListener("pointerdown", (e) => {
            if (e.button !== 0) return;
            const input = document.getElementById(targetId);
            if (!input) return;
            didHoldRepeat = false;
            stepNumberInput(input, dir);
            holdTimeout = setTimeout(() => {
                didHoldRepeat = true;
                holdInterval = setInterval(() => stepNumberInput(input, dir), 75);
            }, 340);
        });

        btn.addEventListener("pointerup", stopHold);
        btn.addEventListener("pointerleave", stopHold);
        btn.addEventListener("pointercancel", stopHold);

        // Support keyboard activation (Enter / Space) without double-stepping on mouse click
        btn.addEventListener("click", (e) => {
            if (e.detail === 0 && !didHoldRepeat) {
                stepNumberInput(document.getElementById(targetId), dir);
            }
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
            if (input.tagName === "SELECT") syncCustomSelect(input);
            const flashTarget = input.closest(".custom-select-wrap") || input;
            flashTarget.classList.add("field-preset-flash");
            setTimeout(() => {
                flashTarget.classList.remove("field-preset-flash");
            }, 650);
        }
    });

    // Automatically evaluate preset for instant Bio-Orb response
    evaluatePatientRisk();
}

function resetForm() {
    if (!currentDisease) return;
    currentDisease.fields.forEach(f => {
        const input = document.getElementById(`field-${f.name}`);
        if (input) {
            input.value = f.default;
            if (input.tagName === "SELECT") syncCustomSelect(input);
        }
    });
    resetResultsCard();
}

// ============================================================================
// Single Risk Evaluation + Synchronized Count-Up Animation
// ============================================================================

function animatePercentageText(targetPct) {
    if (countUpRaf) cancelAnimationFrame(countUpRaf);

    const orbText = document.getElementById("orb-percentage-text");
    const gaugeText = document.getElementById("gauge-percentage-text");
    const startVal = parseFloat((gaugeText && gaugeText.textContent) || "0") || 0;
    const endVal = Number(targetPct) || 0;
    const duration = 760;
    const startTime = performance.now();

    function step(now) {
        const t = Math.min((now - startTime) / duration, 1);
        // Cubic ease-out synchronized with SVG gauge stroke transition
        const eased = 1 - Math.pow(1 - t, 3);
        const value = startVal + (endVal - startVal) * eased;
        const formatted = `${value.toFixed(1)}%`;
        if (orbText) orbText.textContent = formatted;
        if (gaugeText) gaugeText.textContent = formatted;

        if (t < 1) {
            countUpRaf = requestAnimationFrame(step);
        } else {
            const finalText = `${endVal.toFixed(1)}%`;
            if (orbText) orbText.textContent = finalText;
            if (gaugeText) gaugeText.textContent = finalText;
            countUpRaf = null;
        }
    }

    countUpRaf = requestAnimationFrame(step);
}

async function evaluatePatientRisk() {
    if (!currentDisease) return;

    const form = document.getElementById("clinical-form");
    const formData = new FormData(form);
    const payload = {};

    formData.forEach((val, key) => {
        const fieldMeta = currentDisease.fields.find(f => f.name === key);
        if (fieldMeta && fieldMeta.type === "number") {
            payload[key] = parseFloat(val);
        } else if (fieldMeta && fieldMeta.type === "select") {
            const isNumeric = fieldMeta.options.some(o => typeof o.value === "number");
            payload[key] = isNumeric ? parseFloat(val) : val;
        } else {
            payload[key] = val;
        }
    });

    const submitBtn = document.getElementById("evaluate-btn");
    const resultsCard = document.getElementById("results-card");
    const originalBtnText = submitBtn.innerHTML;

    submitBtn.disabled = true;
    submitBtn.innerHTML = `<svg class="animate-spin -ml-1 mr-2 h-4 w-4 text-slate-950 inline" fill="none" viewBox="0 0 24 24"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg> Calibrating Bio-Orb...`;

    resultsCard.classList.add("is-scanning");
    if (bioOrb) bioOrb.setRiskState("evaluating");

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
        if (bioOrb) bioOrb.setRiskState("idle");
        alert("Prediction Error: " + err.message);
    } finally {
        resultsCard.classList.remove("is-scanning");
        submitBtn.disabled = false;
        submitBtn.innerHTML = originalBtnText;
    }
}

function renderPredictionResults(res) {
    const resultsContainer = document.getElementById("results-card");
    resultsContainer.classList.remove("risk-state-low", "risk-state-moderate", "risk-state-high");

    // Risk tier mapping
    const badge = document.getElementById("result-risk-badge");
    badge.textContent = `${res.risk_level.toUpperCase()} RISK`;

    let riskState = "low";
    let colorClass = "bg-emerald-950/75 text-emerald-300 border-emerald-500/50 risk-glow-green";
    let strokeColor = "#10b981"; // Emerald

    if (res.risk_color === "amber" || res.risk_level === "Moderate") {
        riskState = "moderate";
        colorClass = "bg-amber-950/75 text-amber-300 border-amber-500/50 risk-glow-amber";
        strokeColor = "#f59e0b"; // Amber
    } else if (res.risk_color === "red" || res.risk_level === "High") {
        riskState = "high";
        colorClass = "bg-rose-950/75 text-rose-300 border-rose-500/50 risk-glow-red";
        strokeColor = "#f43f5e"; // Rose
    }

    resultsContainer.classList.add(`risk-state-${riskState}`);
    badge.className = `px-3 py-1 text-[11px] font-bold rounded-full border shrink-0 transition ${colorClass}`;

    // Drive the live 3D Risk Bio-Orb
    if (bioOrb) {
        bioOrb.setRiskState(riskState, res.percentage);
    }

    // Prediction label
    document.getElementById("result-prediction-label").textContent = res.prediction_label;

    // Animated Circle Gauge (circumference = 2 * pi * 40 = ~251.2)
    const circumference = 251.2;
    const offset = circumference - (res.percentage / 100) * circumference;
    const circle = document.getElementById("gauge-progress-circle");
    circle.style.strokeDashoffset = offset;
    circle.style.stroke = strokeColor;

    // Synchronized count-up for orb and ring percentage readouts
    animatePercentageText(res.percentage);

    // Advice / guidance
    document.getElementById("result-advice-text").textContent = res.advice;

    // Key indicators list
    const indicatorsList = document.getElementById("result-indicators-list");
    indicatorsList.innerHTML = "";
    (res.key_indicators || []).forEach(ind => {
        const li = document.createElement("li");
        li.className = "flex items-start space-x-2 text-xs text-slate-200 leading-relaxed";
        li.innerHTML = `
            <span class="w-1.5 h-1.5 rounded-full mt-1.5 shrink-0" style="background-color: ${strokeColor}; box-shadow: 0 0 6px ${strokeColor}"></span>
            <span>${ind}</span>
        `;
        indicatorsList.appendChild(li);
    });

    // Update Chart.js breakdown
    updateBreakdownChart(res.breakdown, strokeColor);
}

function resetResultsCard(skipOrbReset = false) {
    if (countUpRaf) {
        cancelAnimationFrame(countUpRaf);
        countUpRaf = null;
    }

    const resultsContainer = document.getElementById("results-card");
    resultsContainer.classList.remove("risk-state-low", "risk-state-moderate", "risk-state-high", "is-scanning");

    document.getElementById("result-risk-badge").textContent = "READY";
    document.getElementById("result-risk-badge").className = "px-3 py-1 text-[11px] font-bold rounded-full border shrink-0 bg-slate-800/80 text-slate-300 border-slate-700/80";
    document.getElementById("result-prediction-label").textContent = "Awaiting patient input data";

    const circle = document.getElementById("gauge-progress-circle");
    circle.style.strokeDashoffset = "251.2";
    circle.style.stroke = "var(--accent)";

    document.getElementById("gauge-percentage-text").textContent = "0.0%";
    const orbText = document.getElementById("orb-percentage-text");
    if (orbText) orbText.textContent = "0.0%";

    document.getElementById("result-advice-text").textContent = "Submit the clinical form or click any preset profile above to watch the Bio-Orb calibrate and evaluate patient risk.";
    document.getElementById("result-indicators-list").innerHTML = "<li class='text-xs text-slate-500'>Awaiting assessment</li>";

    if (!skipOrbReset && bioOrb && currentDisease) {
        bioOrb.setSpecialty(currentDisease.id);
    }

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
                borderColor: "#060913"
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: {
                duration: 750,
                easing: "easeOutQuart"
            },
            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        color: "#cbd5e1",
                        font: { size: 10 },
                        boxWidth: 10,
                        padding: 8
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
            cutout: "66%"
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
        batchContainer.classList.add("hidden");
        singleContainer.classList.remove("hidden");
        singleBtn.className = "px-3.5 py-1.5 text-xs font-semibold rounded-lg accent-mode-active transition flex items-center gap-1.5";
        batchBtn.className = "px-3.5 py-1.5 text-xs font-semibold rounded-lg accent-mode-inactive transition flex items-center gap-1.5";
        if (bioOrb) bioOrb.setPaused(false);
    } else {
        singleContainer.classList.add("hidden");
        batchContainer.classList.remove("hidden");
        triggerPanelReveal("batch-mode-view");
        singleBtn.className = "px-3.5 py-1.5 text-xs font-semibold rounded-lg accent-mode-inactive transition flex items-center gap-1.5";
        batchBtn.className = "px-3.5 py-1.5 text-xs font-semibold rounded-lg accent-mode-active transition flex items-center gap-1.5";
        if (bioOrb) bioOrb.setPaused(true);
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
            tr.className = "border-b border-slate-800/70 hover:bg-slate-800/40 transition text-xs";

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
