// Luna-H3-Render without the canvas: what a click does, what the line says, which nodes a run is sent for. The node is
// "Luna-H3-Render" (luna_render.py), drawn in luna_h3_render.js; tests/test_render_ui.mjs reads this file on its own.

export const MODES = [["full", "Full render"], ["draft", "Draft"], ["finalize", "Finalize"]];
export const NEWEST = "newest";
const RENDER = "Luna-H3-Render";
const SAMPLER = "Luna-H3-Sampler";
// Nodes that make a finished video bigger and save it on their own: not wanted for a draft.
const UPSCALERS = ["Luna-RelayVSR"];

const SIDE = 14, GAP = 6, TOP = 4, BUTTON = 28, LINE = 22;
export const HEIGHT = TOP + BUTTON + GAP + LINE + 4;

/** The three buttons and the line of the draft, each with its place in the row. */
export function layout(width) {
    const w = (width - SIDE * 2 - GAP * 2) / 3;
    const boxes = MODES.map(([name, label], i) => ({ name, label, x: SIDE + i * (w + GAP), y: TOP, w, h: BUTTON }));
    return [...boxes, { name: "list", x: SIDE, y: TOP + BUTTON + GAP, w: width - SIDE * 2, h: LINE }];
}

export function hit(x, y, width) {
    return layout(width).find((b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h)?.name ?? null;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const two = (n) => String(n).padStart(2, "0");

function about(draft, day) {
    const made = new Date(draft.made * 1000);
    const time = `${two(made.getHours())}:${two(made.getMinutes())}`;
    return `${day ? `${made.getDate()} ${MONTHS[made.getMonth()]} ` : ""}${time} · ${Math.round(draft.frames / 24)} s · seed ${draft.seed}`;
}

/** The line under the buttons: the draft Finalize will use. */
export function draftLine(value, drafts, now = new Date()) {
    if (value !== NEWEST) {
        const picked = drafts.find((d) => d.id === value);
        return picked ? about(picked, true) : "that draft is gone, pick another";
    }
    if (!drafts.length) return "no draft yet";
    const today = new Date(drafts[0].made * 1000).toDateString() === now.toDateString();
    return `${NEWEST} · ${about(drafts[0], !today)}`;
}

/** What a click on a button does, and what to say when it does nothing. `chained`: the sampler's low_res_head is wired. */
export function press(mode, { wired, chained, drafts, value }) {
    const times = mode === "finalize" ? "once" : "queue";
    const no = (note) => ({ run: false, times, note });
    if (mode !== "full") {
        if (!wired) return no("Connect render to Luna-H3-Sampler.");
        if (chained) return no("For one clip only. Press Full render.");
    }
    if (mode === "finalize") {
        if (value === NEWEST ? !drafts.length : !drafts.some((d) => d.id === value)) {
            return no(value === NEWEST ? "No draft yet. Press Draft first." : "That draft is gone. Pick another.");
        }
    }
    return { run: true, times, note: "" };
}

const feeds = (node) => Object.values(node.inputs ?? {}).filter((v) => Array.isArray(v) && v.length === 2).map((v) => String(v[0]));

/** `start` and everything that takes from it, in the run ComfyUI is about to send. */
function after(output, start) {
    const found = new Set(start);
    for (let grew = true; grew;) {
        grew = false;
        for (const [id, node] of Object.entries(output)) {
            if (!found.has(id) && feeds(node).some((from) => found.has(from))) {
                found.add(id);
                grew = true;
            }
        }
    }
    return found;
}

/**
 * The output nodes to run, or null to run them all. ComfyUI runs every output node and all it needs, and Purge VRAM and
 * ShowText are such nodes: without this, Finalize would run the text encoder and the pictures for nothing.
 * Finalize: what the finalized sampler feeds. Draft: all but the upscale of what it feeds.
 */
export function targets(output, isOutput) {
    const nodes = Object.entries(output ?? {});
    const samplers = (mode) => nodes.filter(([, n]) => n.class_type === SAMPLER && Array.isArray(n.inputs?.render)
        && output[n.inputs.render[0]]?.class_type === RENDER && output[n.inputs.render[0]].inputs?.mode === mode).map(([id]) => id);
    const outputs = nodes.filter(([, n]) => isOutput(n.class_type)).map(([id]) => id);
    const final = samplers("finalize");
    if (final.length) {
        const fed = after(output, final);
        const list = outputs.filter((id) => fed.has(id));
        return list.length && list.length < outputs.length ? list : null;
    }
    const draft = samplers("draft");
    if (!draft.length) return null;
    const fed = after(output, draft);
    const big = after(output, nodes.filter(([id, n]) => fed.has(id) && UPSCALERS.includes(n.class_type)).map(([id]) => id));
    const list = outputs.filter((id) => !big.has(id));
    return list.length && list.length < outputs.length ? list : null;
}

/**
 * Finalize with "newest" is sent with that draft's own name: the run does what the line said when it was clicked, and the
 * video file tells which draft it came from. The node on the canvas keeps "newest".
 */
export function stampDraft(prompt, drafts) {
    const newest = drafts[0]?.id;
    if (!newest) return;
    for (const [id, node] of Object.entries(prompt?.output ?? {})) {
        if (node.class_type !== RENDER || node.inputs?.mode !== "finalize" || node.inputs.draft !== NEWEST) continue;
        node.inputs.draft = newest;
        const saved = prompt.workflow?.nodes?.find((n) => String(n.id) === id);
        if (Array.isArray(saved?.widgets_values)) {
            saved.widgets_values = saved.widgets_values.map((v) => (v === NEWEST ? newest : v));
        }
        if (saved?.widgets_values_named?.draft === NEWEST) {
            saved.widgets_values_named = { ...saved.widgets_values_named, draft: newest };
        }
    }
}
