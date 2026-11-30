// Luna-H3-ImageConditioning: start and end show only in T2I (luna_h3_image_conditioning.mjs).

import { app } from "../../scripts/app.js";
import { NODE, syncRange } from "./luna_h3_image_conditioning.mjs";

// LiteGraph does not catch what a node throws while it draws or loads, so nothing here may throw into it.
function guard(fn) {
    try {
        fn();
    } catch (error) {
        if (!guard.reported) console.error(`[${NODE}] hiding start and end failed`, error);
        guard.reported = true;
    }
}

app.registerExtension({
    name: "LunaMinimaxH3.H3ImageConditioning",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onCreated?.apply(this, arguments);
            const node = this;
            const mode = this.widgets?.find((w) => w.name === "mode");
            if (mode) {
                const previous = mode.callback;
                mode.callback = function (...args) {
                    const r = previous?.apply(this, args);
                    guard(() => syncRange(node));
                    return r;
                };
            }
            guard(() => syncRange(this));
            return result;
        };

        // Loading a saved workflow restores the values without firing callbacks.
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            guard(() => syncRange(this, { resize: false }));
            return result;
        };

        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const result = onConnectionsChange?.apply(this, arguments);
            guard(() => syncRange(this));
            return result;
        };
    },
});
