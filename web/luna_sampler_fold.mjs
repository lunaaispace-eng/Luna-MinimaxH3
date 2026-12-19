// Luna-H3-Sampler's simple and advanced view: the fields that change from run to run stay in sight, one button shows the
// rest. Hiding is all it does: values, their saved order, the API prompt and the sockets are untouched. The same idea as
// luna_h3_image_canvas.mjs; ComfyUI's own `advanced` fields do not fold on the classic canvas.

// A Python test compares the two lists with the node's fields.
export const BASIC = ["lora_low", "strength_low", "lora_high", "strength_high", "total_steps", "transition", "noise_seed",
    "control_after_generate", "lowres_scale"];
export const ADVANCED = ["shift_low", "audio_shift_low", "cfg_low", "scheduler_low", "shift_high", "audio_shift_high",
    "cfg_high", "scheduler_high", "highres_denoise", "upscaler_model", "rho", "w_min", "w_max", "handover_sigma",
    "upscaler_sharpness", "keep_shape", "audio_from_pass_1", "memory_saving"];
export const OPEN = "luna_advanced_open";
export const FIT = "luna_fitted";
const OFF_NODE = -100000;

const field = (node, name) => node.widgets?.find((w) => w.name === name);
const wired = (node, name) => (node.inputs ?? []).some((i) => (i.widget?.name ?? i.name) === name && i.link != null);

function same(a, b) {
    if (typeof a === "number" && typeof b === "number") return Math.abs(a - b) <= 1e-6;
    return a === b;
}

/** The folded fields that differ from `base`: the applied recipe's values over the node's defaults. */
export function changedFields(node, base = {}) {
    return ADVANCED.filter((name) => {
        const w = field(node, name);
        return w && name in base && !wired(node, name) && !same(w.value, base[name]);
    });
}

/** The button's own line. It says when something it hides is not as the recipe or the defaults have it. */
export function foldLabel(node, base = {}, recipe = null) {
    if (node.properties?.[OPEN]) return "▾ advanced";
    const count = changedFields(node, base).length;
    if (count) return `▸ advanced · ${count} changed`;
    return recipe ? `▸ advanced · as ${String(recipe).split(" · ")[0]}` : "▸ advanced";
}

/** Show or fold the advanced fields. `resize: false` when a saved graph is restored: its size is already right. */
export function syncFold(node, { resize = true } = {}) {
    const open = !!node.properties?.[OPEN];
    const before = node.computeSize()[1];
    let moved = false;
    for (const name of ADVANCED) {
        const w = field(node, name);
        if (!w) continue;
        // A field with a wire stays, or its wire would hang on nothing.
        const want = !open && !wired(node, name);
        if (want === (w._lunaFold === true)) continue;
        w._lunaFold = want;
        // LiteGraph keeps a hidden field's last row and still finds its socket there, under the field now in sight: a wire
        // dropped on one went to the other. It gives the field its row back when it shows again.
        if (want) w.y = OFF_NODE;
        // Folded by luna_collapse.mjs: it gives back what it remembered, so change that and leave the field folded.
        if (w._lunaWasHidden !== undefined) w._lunaWasHidden = want;
        else w.hidden = want;
        if (w.options) w.options.hidden = want;     // the Vue nodes read this one
        moved = true;
    }
    if (moved && resize) {
        // By exactly the height that came or went, so room the user gave the node is kept.
        const after = node.computeSize()[1];
        node.setSize([node.size[0], Math.max(node.size[1] - (before - after), after)]);
    }
    node.setDirtyCanvas?.(true, true);
}

/** The readout got longer or shorter: the node goes with it, unless the user gave it room the text still fits in. */
export function fitText(node) {
    const need = node.computeSize()[1];
    const tight = node._lunaNeed !== undefined && Math.abs(node.size[1] - node._lunaNeed) < 1;
    if (node.size[1] < need || (tight && node.size[1] !== need)) node.setSize([node.size[0], need]);
    node._lunaNeed = need;
}

/**
 * After a saved graph is loaded. One from before the button has the height of every field: it is fitted once. `saved` is
 * the graph's own properties: the node's still hold what a fresh node set, where the graph says nothing.
 */
export function fitOnce(node, saved = {}) {
    node.properties ??= {};
    if (saved?.[OPEN] === undefined) node.properties[OPEN] = false;
    const unfit = saved?.[FIT] !== true;
    node.properties[FIT] = true;
    syncFold(node, { resize: false });
    if (unfit) node.setSize([node.size[0], node.computeSize()[1]]);
}
