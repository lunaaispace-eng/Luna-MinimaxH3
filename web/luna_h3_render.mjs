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

// What nearly every H3 LoRA's file name carries: it tells no two drafts apart.
const COMMON = ["minimax", "minimaxh3", "h3", "full", "lora", "comfy", "comfyui", "resized", "avg", "bf16", "fp16"];

/** A LoRA's file name, short enough to read in the list. */
export function loraName(file) {
    const name = file.split(/[\\/]/).at(-1).replace(/\.safetensors$/i, "");
    return name.replace(/rank[_-]?(\d+)/i, "r$1").split(/[_-]+/).filter((word) => !COMMON.includes(word.toLowerCase())).join(" ") || name;
}

/** "lcm · pika flex turbo 8step hd ref2va · ": what the draft knows of pass 1. Drafts from before 2026-12-20 know nothing. */
function madeWith(draft) {
    return [draft.sampler, draft.lora && loraName(draft.lora)].filter(Boolean).map((part) => `${part} · `).join("");
}

function about(draft, day) {
    const made = new Date(draft.made * 1000);
    const time = `${two(made.getHours())}:${two(made.getMinutes())}`;
    return `${day ? `${made.getDate()} ${MONTHS[made.getMonth()]} ` : ""}${time} · ${madeWith(draft)}${Math.round(draft.frames / 24)} s · seed ${draft.seed}`;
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

/**
 * What a click on a button does, and what to say when it does nothing. `off`: the node is muted or bypassed. `chained`:
 * the sampler's low_res_head is wired. `unsaved`: the last draft could not be saved, so the newest is not the one just seen.
 */
export function press(mode, { wired, chained, off, unsaved, drafts, value }) {
    const times = mode === "finalize" ? "once" : "queue";
    const no = (note) => ({ run: false, times, note });
    if (mode !== "full") {
        if (off) return no("This node is switched off.");
        if (!wired) return no("Connect render to Luna-H3-Sampler.");
        if (chained) return no("For one clip only. Press Full render.");
    }
    if (mode === "finalize") {
        if (unsaved && value === NEWEST) return no("Last draft not saved. Pick one.");
        if (value === NEWEST ? !drafts.length : !drafts.some((d) => d.id === value)) {
            return no(value === NEWEST ? "No draft yet. Press Draft first." : "That draft is gone. Pick another.");
        }
    }
    return { run: true, times, note: "" };
}

/** What the sampler's text says about the draft it just made: true not saved, false saved, null no draft. */
export function notSaved(text) {
    if (!String(text ?? "").startsWith("DRAFT ")) return null;
    return String(text).startsWith("DRAFT not saved");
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

/** The run ComfyUI is about to send: its output nodes, and the samplers of each mode a Luna-H3-Render feeds. */
function read(output, isOutput) {
    const nodes = Object.entries(output ?? {});
    const choice = (n) => (n.class_type === SAMPLER && Array.isArray(n.inputs?.render) ? output[n.inputs.render[0]] : null);
    const samplers = (mode) => nodes.filter(([, n]) => choice(n)?.class_type === RENDER && choice(n).inputs?.mode === mode)
        .map(([id]) => id);
    const draft = samplers("draft");
    const fed = after(output, draft);
    return {
        nodes, draft, final: samplers("finalize"), full: samplers("full"), drawn: fed,
        outputs: nodes.filter(([, n]) => isOutput(n.class_type)).map(([id]) => id),
        big: after(output, nodes.filter(([id, n]) => fed.has(id) && UPSCALERS.includes(n.class_type)).map(([id]) => id)),
    };
}

/**
 * The output nodes to run, or null to run them all. ComfyUI runs every output node and all it needs, and Purge VRAM and
 * ShowText are such nodes: without this, Finalize would run the text encoder and the pictures for nothing.
 * With a Finalize: what the samplers of the Luna-H3-Render nodes feed. With a Draft: all but the upscale of it.
 */
export function targets(output, isOutput) {
    const { draft, final, full, outputs, big } = read(output, isOutput);
    const fed = final.length ? after(output, [...final, ...draft, ...full]) : null;
    const list = outputs.filter((id) => !big.has(id) && (!fed || fed.has(id)));
    return list.length < outputs.length ? list : null;
}

/**
 * The text of ComfyUI's POST /prompt with `targets` in it. Not as the option of api.queuePrompt: other node packs replace
 * that function and pass only its first two values on (Duffy_Nodes' seed.js, seen 2026-12-20), and the list was lost.
 */
export function withTargets(body, isOutput) {
    if (typeof body !== "string" || !body.includes(RENDER)) return body;
    let request;
    try {
        request = JSON.parse(body);
    } catch {
        return body;
    }
    const list = request.partial_execution_targets ? null : targets(request.prompt, isOutput);
    return list ? JSON.stringify({ ...request, partial_execution_targets: list }) : body;
}

/** Why this run must not start: it would do something else than the lit button says, or nothing. "" when it may. */
export function refusal(output, isOutput) {
    const { nodes, draft, final, outputs, drawn, big } = read(output, isOutput);
    const lit = nodes.filter(([, n]) => n.class_type === RENDER && ["draft", "finalize"].includes(n.inputs?.mode));
    for (const [id] of lit) {
        if (!nodes.some(([, n]) => n.class_type === SAMPLER && String(n.inputs?.render?.[0]) === id)) {
            return "Draft or Finalize is lit, but the node is not connected. Connect render to Luna-H3-Sampler, or press Full render.";
        }
    }
    const asked = [...draft, ...final];
    if (asked.some((id) => Array.isArray(output[id].inputs.low_res_head))) {
        return "Draft and Finalize are for one clip. With a chain of clips press Full render.";
    }
    const saved = (id) => after(output, [id]);
    if (draft.some((id) => !outputs.some((o) => saved(id).has(o) && drawn.has(o) && !big.has(o)))
        || final.some((id) => !outputs.some((o) => saved(id).has(o)))) {
        return "No save node is connected, or it is switched off: this run would make nothing you can see. A draft is not given to the 4K upscale.";
    }
    return "";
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
        const own = id.split(":").at(-1);       // "9:300" is node 300 inside the subgraph that is node 9
        const saved = [prompt.workflow?.nodes, ...(prompt.workflow?.definitions?.subgraphs ?? []).map((g) => g.nodes)]
            .flatMap((list) => list ?? []).find((n) => n.type === RENDER && String(n.id) === own);
        if (Array.isArray(saved?.widgets_values)) {
            saved.widgets_values = saved.widgets_values.map((v) => (v === NEWEST ? newest : v));
        }
        if (saved?.widgets_values_named?.draft === NEWEST) {
            saved.widgets_values_named = { ...saved.widgets_values_named, draft: newest };
        }
    }
}
