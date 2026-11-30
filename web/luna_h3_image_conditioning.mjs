// Luna-H3-ImageConditioning: which fields show in which mode. Pure, so tests\test_image_conditioning_ui.mjs runs it.
//
// start and end set the black picture's range, and only T2I has one. Text only and Edit hide them.

export const NODE = "Luna-H3-ImageConditioning";
const RANGE_MODE = "T2I";
const RANGE_FIELDS = ["start", "end"];

const field = (node, name) => node.widgets?.find((w) => w.name === name);
const wired = (node, name) => (node.inputs ?? []).some((i) => (i.widget?.name ?? i.name) === name && i.link != null);

/** Whether the range fields are hidden. A wired mode is not known here, so then they stay. */
export function rangeHidden(node) {
    const mode = field(node, "mode");
    if (!mode || wired(node, "mode")) return false;
    return mode.value !== RANGE_MODE;
}

/**
 * Hide or show start and end. A field with a wire stays, or its wire would hang on nothing.
 * `resize: false` when a saved workflow is restored: the stored size is already right.
 */
export function syncRange(node, { resize = true } = {}) {
    const hide = rangeHidden(node);
    const before = node.computeSize()[1];
    let changed = false;
    for (const name of RANGE_FIELDS) {
        const w = field(node, name);
        if (!w) continue;
        const want = hide && !wired(node, name);
        // Folded by luna_collapse.mjs: it gives back what it remembered, so change that and leave the field folded.
        const folded = w._lunaWasHidden !== undefined;
        if ((folded ? w._lunaWasHidden : !!w.hidden) === want) continue;
        if (folded) w._lunaWasHidden = want;
        else w.hidden = want;
        if (w.options) w.options.hidden = want;         // the Vue nodes read this one
        changed = true;
    }
    if (!changed) return;
    if (resize) {
        // By exactly the height that came or went, so room the user gave the prompt is kept.
        const after = node.computeSize()[1];
        node.setSize([node.size[0], Math.max(node.size[1] - (before - after), after)]);
    }
    node.setDirtyCanvas?.(true, true);
}
