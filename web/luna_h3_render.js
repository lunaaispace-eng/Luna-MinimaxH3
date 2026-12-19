// Luna-H3-Render — three buttons that start the run, and the draft Finalize will use.
//
// What a click does, what the line says and which nodes a run is sent for: luna_h3_render.mjs. Here it is drawn, and tied
// to ComfyUI: its Run command (so the batch count counts for drafts), the list of drafts (GET /luna_h3/drafts), and the
// moment a run is sent, where Finalize leaves out what it does not need. ComfyUI's Run button goes the same way, so it
// follows the lit button as well.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { LUNA } from "./luna_theme.mjs";
import { trackLoading } from "./luna_h3_image_canvas.mjs";
import { draftLine, HEIGHT, hit, layout, NEWEST, notSaved, press, refusal, stampDraft, withTargets } from "./luna_h3_render.mjs";

const NAME = "Luna-H3-Render";
const MIN_WIDTH = 310;
const OFF_NODE = -100000;       // where a hidden field's socket goes, so no dropped wire lands on it
const FONT = "12px Inter, Arial, sans-serif";

let drafts = [];

function guard(label, fn, fallback) {
    try {
        return fn();
    } catch (error) {
        if (!guard.said) console.error(`[${NAME}] ${label} failed; the node still runs`, error);
        guard.said = true;
        return fallback;
    }
}

const field = (node, name) => node.widgets?.find((w) => w.name === name);
const LG = () => globalThis.LiteGraph ?? globalThis.comfyAPI?.litegraph?.LiteGraph;

function everyNode(graph = app.graph, seen = new Set()) {
    if (!graph || seen.has(graph)) return [];
    seen.add(graph);
    return (graph._nodes ?? graph.nodes ?? []).flatMap((node) => [node, ...everyNode(node.subgraph, seen)]);
}

async function readDrafts() {
    try {
        const reply = await api.fetchApi("/luna_h3/drafts");
        if (!reply.ok) throw new Error(`${reply.status} ${reply.statusText}`);
        drafts = await reply.json();
    } catch (error) {
        console.warn(`[${NAME}] the list of drafts could not be read`, error);
    }
    app.graph?.setDirtyCanvas?.(true, true);
}

/** The nodes the `render` output goes to. */
function fed(node) {
    const { graph } = node;
    return (node.outputs?.find((o) => o.name === "render")?.links ?? []).map((id) => {
        const link = graph?.getLink?.(id) ?? graph?.links?.[id] ?? graph?._links?.get?.(id);
        return link && graph.getNodeById(link.target_id);
    }).filter(Boolean);
}

function state(node) {
    const to = fed(node);
    return {
        // Any wire counts here, through a reroute or out of a subgraph too; where it ends is checked when the run is sent.
        wired: (node.outputs?.find((o) => o.name === "render")?.links ?? []).length > 0,
        off: (node.mode ?? 0) !== 0,
        unsaved: !!node._lunaUnsaved,
        chained: to.some((n) => n.inputs?.some((i) => i.name === "low_res_head" && i.link != null)),
        drafts,
        value: field(node, "draft")?.value ?? NEWEST,
    };
}

function setField(node, name, value) {
    const widget = field(node, name);
    if (!widget || widget.value === value) return;
    widget.value = value;
    widget.callback?.(value, app.canvas, node);
    node.graph?.incrementVersion?.();
}

async function click(node, mode) {
    // A double click is one click: the second would queue the same final again.
    const last = node._lunaClicked ?? 0;
    node._lunaClicked = Date.now();
    if (node._lunaClicked - last < 600) return;
    const result = press(mode, state(node));
    node._lunaTried = mode;     // why it did nothing stays in the line while it is so
    node.setDirtyCanvas(true, true);
    if (!result.run) return;
    setField(node, "mode", mode);
    const run = app.extensionManager?.command?.execute;
    if (result.times === "queue" && run) await run.call(app.extensionManager.command, "Comfy.QueuePrompt");
    else await app.queuePrompt(0, 1);
}

async function pick(node, event) {
    await readDrafts();
    const items = drafts.length ? [NEWEST, ...drafts.map((d) => d.id)] : [];
    if (!items.length) return;
    const entries = items.map((id) => ({ content: draftLine(id, drafts), id }));
    new (LG().ContextMenu)(entries, {
        event, title: "Finalize uses", className: "dark",
        callback: (entry) => {
            setField(node, "draft", entry.id);
            node._lunaTried = null;
            node._lunaUnsaved = false;
            node.setDirtyCanvas(true, true);
        },
    });
}

function fit(ctx, text, width) {
    if (ctx.measureText(text).width <= width) return text;
    let short = text;
    while (short && ctx.measureText(`${short}…`).width > width) short = short.slice(0, -1);
    return `${short}…`;
}

function draw(ctx, node, width, top) {
    const now = state(node);
    const chosen = field(node, "mode")?.value ?? "full";
    const note = node._lunaTried ? press(node._lunaTried, now).note : "";
    ctx.save();
    ctx.font = FONT;
    ctx.textBaseline = "middle";
    for (const box of layout(width)) {
        const y = top + box.y;
        const list = box.name === "list";
        const lit = box.name === chosen;
        ctx.globalAlpha = list || lit || press(box.name, now).run ? 1 : 0.45;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(box.x, y, box.w, box.h, 6);
        else ctx.rect(box.x, y, box.w, box.h);
        ctx.fillStyle = lit ? LUNA.accent : LUNA.panel;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = node._lunaOver === box.name || lit ? LUNA.accent : LUNA.border;
        ctx.stroke();
        ctx.fillStyle = lit ? LUNA.bg : LUNA.text;
        if (list) {
            ctx.textAlign = "left";
            ctx.fillStyle = note ? LUNA.accent : LUNA.muted;
            ctx.fillText(fit(ctx, note || draftLine(now.value, drafts), box.w - 32), box.x + 10, y + box.h / 2 + 1);
            ctx.textAlign = "right";
            ctx.fillStyle = LUNA.muted;
            if (drafts.length) ctx.fillText("▾", box.x + box.w - 10, y + box.h / 2 + 1);
        } else {
            ctx.textAlign = "center";
            ctx.fillText(fit(ctx, box.label, box.w - 8), box.x + box.w / 2, y + box.h / 2 + 1);
        }
    }
    ctx.restore();
}

function row(node) {
    return {
        type: "luna_h3_render_row",
        name: "$$luna_render",      // luna_collapse.mjs leaves a "$$" field in sight: the buttons are the node
        serialize: false,
        value: null,
        options: { serialize: false },
        computeSize: () => [MIN_WIDTH - 30, HEIGHT],
        draw(ctx, _node, width, y) {
            node._lunaRow = y;
            guard("draw", () => draw(ctx, node, width, y), undefined);
        },
        mouse(event, pos) {
            // A button acts when it is let go on, as any button, so a press can still be taken back.
            return guard("click", () => {
                const name = hit(pos[0], pos[1] - (node._lunaRow ?? 0), node.size[0]);
                if (event.type === "pointerdown" && event.button === 0) node._lunaDown = name;
                if (event.type !== "pointerup") return false;
                const down = node._lunaDown;
                node._lunaDown = null;
                if (!name || name !== down) return false;
                Promise.resolve(name === "list" ? pick(node, event) : click(node, name))
                    .catch((error) => console.error(`[${NAME}]`, error));
                return true;
            }, false);
        },
    };
}

/** The buttons and the line stand for these two fields; a field with a wire stays in sight. */
function hideFields(node) {
    for (const name of ["mode", "draft"]) {
        const widget = field(node, name);
        if (!widget) continue;
        const wired = (node.inputs ?? []).some((i) => (i.widget?.name ?? i.name) === name && i.link != null);
        if (!wired) widget.y = OFF_NODE;
        if (widget._lunaWasHidden !== undefined) widget._lunaWasHidden = !wired;
        else widget.hidden = !wired;
        if (widget.options) widget.options.hidden = !wired;
    }
}

const isOutput = (type) => !!LG().registered_node_types[type]?.nodeData?.output_node;

function watchQueue() {
    if (api._lunaRenderQueue) return;
    api._lunaRenderQueue = true;
    const queue = api.queuePrompt;
    api.queuePrompt = async function (number, prompt, ...rest) {
        const no = guard("run", () => {
            stampDraft(prompt, drafts);
            return refusal(prompt?.output, isOutput);
        }, "");
        if (no) {
            // A notice, not ComfyUI's error window: nothing is broken. An answer without a prompt_id is a run not started.
            const toast = app.extensionManager?.toast;
            if (!toast?.add) throw new Error(`${NAME}: ${no}`);
            toast.add({ severity: "warn", summary: `${NAME}: nothing started`, detail: no, life: 12000 });
            return { node_errors: {} };
        }
        return queue.call(this, number, prompt, ...rest);
    };
    const send = api.fetchApi;
    api.fetchApi = function (route, options, ...rest) {
        const run = route === "/prompt" && options?.method === "POST";
        const body = run ? guard("targets", () => withTargets(options.body, isOutput), options.body) : undefined;
        return send.call(this, route, run ? { ...options, body } : options, ...rest);
    };
}

app.registerExtension({
    name: "LunaH3Render.Buttons",
    setup() {
        watchQueue();
        // A stopped or failed run can have saved its draft already.
        for (const end of ["execution_success", "execution_error", "execution_interrupted"]) {
            api.addEventListener(end, () => {
                if (everyNode().some((node) => node.type === NAME)) readDrafts();
            });
        }
        api.addEventListener("executed", ({ detail }) => guard("result", () => {
            const lost = notSaved(detail?.output?.text?.[0]);
            if (lost === null) return;
            const sampler = String(detail.display_node ?? detail.node).split(":").at(-1);
            for (const node of everyNode()) {
                if (node.type !== NAME || !fed(node).some((n) => String(n.id) === sampler)) continue;
                node._lunaUnsaved = lost;
                node._lunaTried = lost ? "finalize" : null;     // the line says it at once, not when Finalize is pressed
            }
            app.graph?.setDirtyCanvas?.(true, true);
        }, undefined));
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NAME) return;
        trackLoading(nodeType.prototype);
        const P = nodeType.prototype;
        const onCreated = P.onNodeCreated;
        P.onNodeCreated = function () {
            const result = onCreated?.apply(this, arguments);
            guard("buttons", () => {
                this.addCustomWidget(row(this));
                // The row stands first; it is not saved, and onSerialize keeps the saved values in the fields' own order.
                this.widgets.unshift(this.widgets.pop());
                hideFields(this);
                this.setSize([Math.max(this.size[0], MIN_WIDTH), this.computeSize()[1]]);
            }, undefined);
            readDrafts();
            return result;
        };
        const onConfigure = P.onConfigure;
        P.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            guard("fields", () => hideFields(this), undefined);
            return result;
        };
        const onSerialize = P.onSerialize;
        P.onSerialize = function (saved) {
            const result = onSerialize?.apply(this, arguments);
            guard("save", () => {
                // An older ComfyUI leaves a gap for a field that is not saved, and reads the values back without it.
                saved.widgets_values = this.widgets.filter((w) => w.serialize !== false).map((w) => w.value);
            }, undefined);
            return result;
        };
        const onConnections = P.onConnectionsChange;
        P.onConnectionsChange = function () {
            const result = onConnections?.apply(this, arguments);
            guard("wires", () => {
                const before = this.computeSize()[1];
                hideFields(this);
                const now = this.computeSize()[1];
                if (!this._lunaLoading && now !== before) this.setSize([this.size[0], this.size[1] + now - before]);
            }, undefined);
            return result;
        };
        const onMove = P.onMouseMove;
        P.onMouseMove = function (_event, pos) {
            const over = guard("hover", () => hit(pos[0], pos[1] - (this._lunaRow ?? 0), this.size[0]), null);
            if (over !== this._lunaOver) {
                this._lunaOver = over;
                this.setDirtyCanvas?.(true, false);
            }
            return onMove?.apply(this, arguments);
        };
        const onLeave = P.onMouseLeave;
        P.onMouseLeave = function () {
            this._lunaOver = null;
            this.setDirtyCanvas?.(true, false);
            return onLeave?.apply(this, arguments);
        };
    },
});
