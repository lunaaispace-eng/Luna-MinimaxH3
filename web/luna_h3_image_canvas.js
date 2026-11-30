// Luna-H3-ImageSampler and Luna-H3-ImageStudy on the canvas: fields that come and go, and the readout of the last run.
// The rules are in luna_h3_image_canvas.mjs.

import { app } from "../../scripts/app.js";
import { LUNA } from "./luna_theme.mjs";
import { advancedLabel, defaultsOf, FIT, NODES, OPEN, openOldGraph, readoutOf, syncFields, trackLoading } from "./luna_h3_image_canvas.mjs";

const PAD = 8;
const LINE = 14;
const MIN_WIDTH = 400;
const FONT = "12px sans-serif";
const EMPTY = ["The strokes of the last run show here."];

// LiteGraph does not catch what a node throws while it draws or loads, so nothing here may throw into it.
function guard(fn, fallback) {
    try {
        return fn();
    } catch (error) {
        if (!guard.reported) console.error("[Luna-H3-Image] frontend failed", error);
        guard.reported = true;
        return fallback;
    }
}

function wrap(ctx, text, width) {
    const indent = text.startsWith("  ") ? "  " : "";
    const lines = [];
    let current = "";
    for (const word of text.trim().split(" ")) {
        const next = current ? `${current} ${word}` : indent + word;
        if (!current || ctx.measureText(next).width <= width) {
            current = next;
            continue;
        }
        lines.push(current);
        current = indent + word;
    }
    if (current) lines.push(current);
    return lines;
}

function lines(ctx, node) {
    ctx.font = FONT;
    const width = Math.max(160, (Number(node.size?.[0]) || 320) - 28 - PAD * 2);
    return (node._lunaReadout?.length ? node._lunaReadout : EMPTY).flatMap((text) => wrap(ctx, text, width));
}

function readoutWidget(node) {
    return {
        type: "luna_h3_image_readout",
        name: "readout",
        serialize: false,
        value: null,
        options: { serialize: false },
        computeSize() {
            const count = guard(() => lines(document.createElement("canvas").getContext("2d"), node).length, 1);
            return [0, 22 + count * LINE];
        },
        draw(ctx, _node, _width, y) {
            guard(() => {
                ctx.save();
                try {
                    const rows = lines(ctx, node);
                    const w = Math.max(160, (Number(node.size?.[0]) || 320) - 28);
                    ctx.beginPath();
                    if (typeof ctx.roundRect === "function") ctx.roundRect(14, y, w, 14 + rows.length * LINE, 6);
                    else ctx.rect(14, y, w, 14 + rows.length * LINE);
                    ctx.fillStyle = LUNA.panel;
                    ctx.fill();
                    ctx.strokeStyle = LUNA.border;
                    ctx.lineWidth = 1;
                    ctx.stroke();
                    ctx.textBaseline = "alphabetic";
                    ctx.textAlign = "left";
                    ctx.fillStyle = node._lunaReadout?.length ? LUNA.text : LUNA.muted;
                    rows.forEach((row, i) => ctx.fillText(row, 14 + PAD, y + 18 + i * LINE));
                } finally {
                    ctx.restore();
                }
            });
        },
    };
}

app.registerExtension({
    name: "LunaMinimaxH3.H3ImageCanvas",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const type = nodeData?.name;
        if (!NODES.includes(type)) return;
        const defaults = defaultsOf(nodeData);
        trackLoading(nodeType.prototype);

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onCreated?.apply(this, arguments);
            const node = this;
            guard(() => {
                for (const w of this.widgets ?? []) {
                    if (!["mode", "handover", "sampler_paint", "sampler_study", "rho"].includes(w.name)) continue;
                    const previous = w.callback;
                    w.callback = function (...args) {
                        const r = previous?.apply(this, args);
                        guard(() => syncFields(node, type));
                        return r;
                    };
                }
                // Not serialized and after every saved field, so it never shifts a saved value.
                const fold = this.addWidget("button", "advanced", null, () => guard(() => {
                    node.properties[OPEN] = !node.properties[OPEN];
                    syncFields(node, type);
                    node._lunaFold.label = advancedLabel(node, type, defaults);
                }), { serialize: false });
                fold.serialize = false;
                this._lunaFold = fold;
                this.addCustomWidget(readoutWidget(node));
                syncFields(this, type);
                fold.label = advancedLabel(this, type, defaults);
                this.setSize([Math.max(this.size[0], MIN_WIDTH), this.computeSize()[1]]);
                this.properties[FIT] = true;
            });
            return result;
        };

        // Loading a saved graph restores the values without firing callbacks.
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const result = onConfigure?.apply(this, arguments);
            guard(() => {
                const old = openOldGraph(this, type, info?.widgets_values, defaults);
                if (info?.properties?.[OPEN] === undefined) this.properties[OPEN] = false;
                // Saved before the fold (the height of every field) or by the build that grew on every load: fit it once.
                const unfit = info?.properties?.[FIT] !== true;
                this.properties[FIT] = true;
                syncFields(this, type, { resize: false });
                if (this._lunaFold) this._lunaFold.label = advancedLabel(this, type, defaults);
                if (old || unfit) this.setSize([Math.max(this.size[0], MIN_WIDTH), this.computeSize()[1]]);
            });
            return result;
        };

        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const result = onConnectionsChange?.apply(this, arguments);
            // A graph being loaded restores its wires before its fields; its size is already the right one.
            guard(() => syncFields(this, type, { resize: !this._lunaLoading }));
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = onExecuted?.apply(this, arguments);
            guard(() => {
                this._lunaReadout = readoutOf(message);
                const need = this.computeSize()[1];
                if (this.size[1] < need) this.setSize([this.size[0], need]);
                this.setDirtyCanvas?.(true, true);
            });
            return result;
        };
    },
});
