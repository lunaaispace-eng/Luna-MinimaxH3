// Luna-H3-Canvas publishes its `seconds` before a run as `_pixLiveSeconds`, the field Load Audio
// Pixaroma reads from the node on its `seconds` wire. Run from the pack root:
//   node --test tests\test_canvas_live_seconds.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const source = readFileSync(new URL("../web/luna_h3_canvas.js", import.meta.url), "utf8")
    .replace(/^import .*$/gm, "")
    .replace("app.registerExtension(", "register(");
let extension;
new Function("LUNA", "outputMenu", "register", source)({}, () => {}, (ext) => { extension = ext; });

async function canvasNode(duration) {
    function Node() {}
    await extension.beforeRegisterNodeDef(Node, { name: "Luna-H3-Canvas", output: [] });
    const node = new Node();
    node.widgets = [{ name: "duration_seconds", value: duration }];
    return node;
}

test("seconds before a run: frames on H3's grid / 24", async () => {
    // 5 s -> 124 frames (h3_canvas.py's tooltip), 7.5 s -> 192 (its docstring),
    // 10 s -> 243 frames (Duration Pixaroma's own readout: 10.13 s).
    for (const [asked, frames] of [[5, 124], [7.5, 192], [10, 243]]) {
        assert.equal((await canvasNode(asked))._pixLiveSeconds, frames / 24, `${asked} s`);
    }
});

test("follows the widget, is never saved, ignores writes", async () => {
    const node = await canvasNode(5);
    node.widgets[0].value = 10;
    assert.equal(node._pixLiveSeconds, 243 / 24);
    assert.equal(Object.keys(node).includes("_pixLiveSeconds"), false);
    assert.equal(JSON.stringify(node).includes("_pixLiveSeconds"), false);
    node._pixLiveSeconds = 99;
    assert.equal(node._pixLiveSeconds, 243 / 24);
    node.widgets[0].value = 0;
    assert.equal(node._pixLiveSeconds, null);
});
