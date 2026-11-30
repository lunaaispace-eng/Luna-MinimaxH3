// Luna-H3-ImageSampler and Luna-H3-ImageStudy: which fields show, which are off, and how older graphs open.
// Pure, so tests\test_image_canvas_ui.mjs runs it.

export const SAMPLER = "Luna-H3-ImageSampler";
export const STUDY = "Luna-H3-ImageStudy";
export const NODES = [SAMPLER, STUDY];
const OFF = "off";
const STUDY_ONLY = "study only";
const MODES = ["paint", STUDY_ONLY];

// Folded away until asked for: the canvas does not fold ComfyUI's advanced fields. A Python test compares the lists.
export const ADVANCED = {
    "Luna-H3-ImageSampler": ["upscaler_model", "study_mp", "scheduler_study", "steps_study", "scheduler", "steps", "head_rule",
        "rho", "w_min", "w_max", "calm"],
    "Luna-H3-ImageStudy": ["upscaler_model", "study_mp", "scheduler", "steps", "rho", "w_min", "w_max", "calm"],
};
export const OPEN = "luna_advanced_open";
export const FIT = "luna_fitted";

// Shown names. The ids stay, so saved graphs and scripts keep working.
export const LABELS = {
    [SAMPLER]: { lcm_noise: "noise_paint", scheduler: "scheduler_paint", steps: "steps_paint" },
    [STUDY]: {},
};
export const SLOT_LABELS = { [SAMPLER]: { sampler: "sampler_for_paint" }, [STUDY]: {} };

// The sampler's orders before this one: the single-canvas node (the last field came later), and 2026-11-29's first build.
const ONE_CANVAS = ["scheduler", "steps", "noise_seed", "control_after_generate", "head_rule", "lcm_noise"];
// The single-canvas node had no field for these; an empty sampler socket was lcm, on the checkpoint's own grid.
const ONE_CANVAS_RAN_ON = { sampler_paint: "lcm", shift_paint: 1 };
const FIRST_BUILD = [...ONE_CANVAS, "mode", "handover", "sampler_paint", "shift_paint", "sampler_study", "shift_study",
    "noise_study", "upscaler_model", "study_mp", "scheduler_study", "steps_study", "rho", "w_min", "w_max"];

// Samplers whose added noise has a dial: h3_image_canvas.NOISE_SAMPLERS (a Python test compares the two).
export const NOISE_SAMPLERS = [
    "euler_ancestral", "euler_ancestral_cfg_pp", "exp_heun_2_x0_sde", "dpm_2_ancestral", "dpmpp_2s_ancestral",
    "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_2m_sde_heun",
    "dpmpp_2m_sde_heun_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "lcm", "res_multistep_ancestral",
    "res_multistep_ancestral_cfg_pp", "er_sde", "seeds_2", "seeds_3", "sa_solver", "sa_solver_pece",
];

const LIFT = ["upscaler_model", "rho", "w_min", "w_max"];
const STUDY_OWN = {
    [SAMPLER]: ["sampler_study", "shift_study", "noise_study", "study_mp", "scheduler_study", "steps_study"],
    [STUDY]: ["sampler_study", "shift_study", "noise_study", "study_mp"],
};
const PAINT_OWN = ["sampler_paint", "shift_paint", "lcm_noise", "scheduler", "steps"];

const field = (node, name) => node.widgets?.find((w) => w.name === name);
export const wired = (node, name) =>
    (node.inputs ?? []).some((i) => (i.widget?.name ?? i.name) === name && i.link != null);
// A wired field's value is not known here.
const value = (node, name) => (wired(node, name) ? undefined : field(node, name)?.value);

/** The fields to hide and the fields to show as off. */
export function fieldRules(node, type) {
    const hidden = new Set();
    const off = new Set();
    const only = type === SAMPLER && value(node, "mode") === STUDY_ONLY;
    if (only) ["handover", ...PAINT_OWN, ...LIFT].forEach((n) => hidden.add(n));
    else if (value(node, "handover") === OFF) [...STUDY_OWN[type], ...LIFT].forEach((n) => hidden.add(n));
    if (!node.properties?.[OPEN]) ADVANCED[type].forEach((n) => hidden.add(n));

    const pass = (menu, noise, socket) => {
        const taken = wired(node, socket);
        if (taken) off.add(menu);
        const name = value(node, menu);
        if (taken || (name !== undefined && !NOISE_SAMPLERS.includes(name))) off.add(noise);
    };
    pass("sampler_study", "noise_study", "sampler_for_study");
    if (type === SAMPLER) pass("sampler_paint", "lcm_noise", "sampler");
    if (Number(value(node, "rho")) === 0) ["w_min", "w_max"].forEach((n) => off.add(n));
    return { hidden, off };
}

/** The fold's own line. It says how many folded fields are not at their defaults, so nothing works unseen. */
export function advancedLabel(node, type, defaults = {}) {
    if (node.properties?.[OPEN]) return "▾ advanced";
    const changed = ADVANCED[type].filter((name) => {
        const w = field(node, name);
        return wired(node, name) || (w && name in defaults && w.value !== defaults[name]);
    });
    return changed.length ? `▸ advanced · ${changed.length} changed` : "▸ advanced";
}

/** Apply the rules. `resize: false` when a saved graph is restored: the stored size is already right. */
export function syncFields(node, type, { resize = true } = {}) {
    const { hidden, off } = fieldRules(node, type);
    const before = node.computeSize()[1];
    let moved = false;
    for (const w of node.widgets ?? []) {
        // ComfyUI fills a label with the field's id; only a label the user gave is kept.
        const label = LABELS[type][w.name];
        if (label && (!w.label || w.label === w.name)) w.label = label;
        const dim = off.has(w.name);
        if (!!w.disabled !== dim && !wired(node, w.name)) {
            w.disabled = dim;
            if (w.options) w.options.disabled = dim;
        }
        // A field with a wire stays, or its wire would hang on nothing.
        const want = hidden.has(w.name) && !wired(node, w.name);
        // Folded by luna_collapse.mjs: it gives back what it remembered, so change that and leave the field folded.
        const folded = w._lunaWasHidden !== undefined;
        const ours = w._lunaCanvasHidden === true;
        if (want === ours) continue;
        w._lunaCanvasHidden = want;
        if (folded) w._lunaWasHidden = want;
        else w.hidden = want;
        if (w.options) w.options.hidden = want;         // the Vue nodes read this one
        moved = true;
    }
    for (const slot of node.inputs ?? []) {
        const label = SLOT_LABELS[type][slot.name];
        if (label && !slot.widget && (!slot.label || slot.label === slot.name)) slot.label = label;
    }
    if (moved && resize) {
        // By exactly the height that came or went, so room the user gave the node is kept.
        const after = node.computeSize()[1];
        node.setSize([node.size[0], Math.max(node.size[1] - (before - after), after)]);
    }
    node.setDirtyCanvas?.(true, true);
}

/**
 * A sampler graph saved in an older field order: put each value where it belongs. A graph from before the study opens as
 * it ran, one canvas. Returns whether it was one.
 */
export function openOldGraph(node, type, saved, defaults = {}) {
    if (type !== SAMPLER || !Array.isArray(saved) || saved.length === 0 || MODES.includes(saved[0])) return false;
    const names = saved.length > ONE_CANVAS.length ? FIRST_BUILD : ONE_CANVAS;
    for (const [name, given] of Object.entries(defaults)) {
        const w = field(node, name);
        if (w) w.value = given;
    }
    const handover = field(node, "handover");
    if (names === ONE_CANVAS) {
        if (handover) handover.value = OFF;
        for (const [name, given] of Object.entries(ONE_CANVAS_RAN_ON)) {
            const w = field(node, name);
            if (w) w.value = given;
        }
    }
    names.forEach((name, i) => {
        const w = field(node, name) ?? (name === "control_after_generate" ? field(node, "control after generate") : undefined);
        if (w && saved[i] !== undefined && saved[i] !== null) w.value = saved[i];
    });
    return true;
}

/** Every field's default, from the node's definition. */
export function defaultsOf(nodeData) {
    const out = {};
    for (const group of ["required", "optional"]) {
        for (const [name, spec] of Object.entries(nodeData?.input?.[group] ?? {})) {
            if (spec?.[1]?.default !== undefined) out[name] = spec[1].default;
        }
    }
    return out;
}

/** Marks a node while a saved graph is being put into it, so nothing resizes it before its fields are back. */
export function trackLoading(prototype) {
    const configure = prototype.configure;
    prototype.configure = function (...args) {
        this._lunaLoading = true;
        try {
            return configure?.apply(this, args);
        } finally {
            this._lunaLoading = false;
        }
    };
}

/** The text the last run sent, as lines. */
export function readoutOf(message) {
    const text = Array.isArray(message?.text) ? message.text.join("") : message?.text;
    return text ? String(text).split("\n") : [];
}
