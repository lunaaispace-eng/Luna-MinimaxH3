// Luna-H3-ImageConditioning's field rule (web/luna_h3_image_conditioning.mjs): start and end show only in T2I.
//   node --test tests\test_image_conditioning_ui.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { rangeHidden, syncRange } from "../web/luna_h3_image_conditioning.mjs";

const ROW = 24;

function makeNode(mode, { links = {}, height = 400 } = {}) {
    const names = ["mode", "prompt", "width", "height", "start", "end"];
    return {
        size: [300, height],
        widgets: names.map((name) => ({ name, value: name === "mode" ? mode : 0, hidden: false, options: {} })),
        inputs: names.map((name) => ({ name, widget: { name }, link: links[name] ?? null })),
        computeSize() { return [300, ROW * this.widgets.filter((w) => !w.hidden).length]; },
        setSize(size) { this.size = size; },
    };
}
const w = (node, name) => node.widgets.find((x) => x.name === name);
const hidden = (node) => node.widgets.filter((x) => x.hidden).map((x) => x.name);

test("start and end show in T2I and hide in Text only and Edit", () => {
    for (const [mode, want] of [["T2I", []], ["Text only", ["start", "end"]], ["Edit", ["start", "end"]]]) {
        const node = makeNode(mode);
        syncRange(node);
        assert.deepEqual(hidden(node), want, mode);
        assert.equal(!!w(node, "start").options.hidden, want.length > 0, mode);
    }
});

test("the node shrinks by the two fields and grows back, keeping the room given to it", () => {
    const node = makeNode("Text only");
    syncRange(node);
    assert.equal(node.size[1], 400 - 2 * ROW);
    w(node, "mode").value = "T2I";
    syncRange(node);
    assert.deepEqual(hidden(node), []);
    assert.equal(node.size[1], 400);
});

test("going round the modes many times never drifts the size", () => {
    const node = makeNode("T2I");
    for (let i = 0; i < 9; i++) {
        w(node, "mode").value = ["Text only", "Edit", "T2I"][i % 3];
        syncRange(node);
    }
    assert.equal(node.size[1], 400);
});

test("a restored workflow keeps its stored size", () => {
    const node = makeNode("Text only", { height: 333 });
    syncRange(node, { resize: false });
    assert.equal(node.size[1], 333);
    assert.deepEqual(hidden(node), ["start", "end"]);
});

test("a wired field stays, and a wired mode shows both", () => {
    const one = makeNode("Edit", { links: { end: 7 } });
    syncRange(one);
    assert.deepEqual(hidden(one), ["start"]);
    const remote = makeNode("Edit", { links: { mode: 7 } });
    assert.equal(rangeHidden(remote), false);
    syncRange(remote);
    assert.deepEqual(hidden(remote), []);
});

test("a folded node stays folded, and unfolds to the right fields", () => {
    const node = makeNode("T2I");
    for (const x of node.widgets) { x._lunaWasHidden = x.hidden; x.hidden = true; }      // luna_collapse.mjs, fold
    w(node, "mode").value = "Edit";
    syncRange(node);
    assert.equal(hidden(node).length, 6);
    for (const x of node.widgets) { x.hidden = x._lunaWasHidden; delete x._lunaWasHidden; }   // unfold
    assert.deepEqual(hidden(node), ["start", "end"]);
});
