// Luna-H3-Sampler's simple and advanced view (web/luna_sampler_fold.mjs).
//   node --test tests\test_sampler_fold_ui.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { ADVANCED, BASIC, changedFields, FIT, fitOnce, fitText, foldLabel, OPEN, syncFold } from "../web/luna_sampler_fold.mjs";

const ROW = 24;
const ORDER = [
    "lora_low", "strength_low", "shift_low", "audio_shift_low", "cfg_low", "scheduler_low",
    "lora_high", "strength_high", "shift_high", "audio_shift_high", "cfg_high", "scheduler_high",
    "total_steps", "transition", "highres_denoise", "noise_seed", "control_after_generate",
    "lowres_scale", "upscaler_model", "rho", "w_min", "w_max", "handover_sigma", "upscaler_sharpness",
    "keep_shape", "audio_from_pass_1", "memory_saving",
];
const BASE = Object.fromEntries(ORDER.map((name) => [name, 1]));

function makeNode({ open = false, links = {}, values = {} } = {}) {
    return {
        size: [520, 900],
        properties: { [OPEN]: open },
        widgets: [...ORDER.map((name) => ({ name, value: values[name] ?? 1, hidden: false, options: {} })),
            { name: "advanced", type: "button", options: {} }, { name: "readout", options: {} }],
        inputs: ORDER.map((name) => ({ name, widget: { name }, link: links[name] ?? null })),
        computeSize() { return [520, ROW * this.widgets.filter((w) => !w.hidden).length]; },
        setSize(size) { this.size = size; },
    };
}
const shown = (node) => node.widgets.filter((w) => !w.hidden).map((w) => w.name);
const w = (node, name) => node.widgets.find((x) => x.name === name);

test("the simple view shows the run-to-run fields, the button and the readout", () => {
    const node = makeNode();
    syncFold(node);
    assert.deepEqual(shown(node), ["lora_low", "strength_low", "lora_high", "strength_high", "total_steps", "transition",
        "noise_seed", "control_after_generate", "lowres_scale", "advanced", "readout"]);
});

test("every field is in exactly one list", () => {
    assert.deepEqual([...BASIC, ...ADVANCED].sort(), [...ORDER].sort());
});

test("the button brings every field back, in its own place, and folds them again", () => {
    const node = makeNode();
    syncFold(node);
    const folded = node.size[1];
    node.properties[OPEN] = true;
    syncFold(node);
    assert.deepEqual(shown(node), [...ORDER, "advanced", "readout"]);
    assert.equal(node.size[1], folded + ROW * ADVANCED.length);
    node.properties[OPEN] = false;
    syncFold(node);
    assert.equal(node.size[1], folded);
});

test("folding changes no value", () => {
    const node = makeNode({ values: { cfg_low: 3.5, memory_saving: false } });
    syncFold(node);
    assert.deepEqual(node.widgets.slice(0, ORDER.length).map((x) => x.value),
        ORDER.map((name) => ({ cfg_low: 3.5, memory_saving: false })[name] ?? 1));
});

test("a field with a wire is never folded", () => {
    const node = makeNode({ links: { handover_sigma: 7 } });
    syncFold(node);
    assert.ok(shown(node).includes("handover_sigma"));
    assert.deepEqual(changedFields(node, BASE), []); // it is in sight, so the button does not count it
});

test("a folded field leaves its row, so its unseen socket catches no wire", () => {
    const node = makeNode({ open: true });
    syncFold(node);
    node.widgets.forEach((x, i) => { x.y = 300 + i * ROW; });       // LiteGraph, for the fields in sight only
    node.properties[OPEN] = false;
    syncFold(node);
    for (const name of ADVANCED) assert.ok(w(node, name).y < -1000, name);
    for (const name of BASIC) assert.ok(w(node, name).y >= 300, name);
});

test("a folded node (the chevron) keeps everything folded and remembers the change", () => {
    const node = makeNode({ open: true });
    for (const x of node.widgets) { x._lunaWasHidden = false; x.hidden = true; }   // luna_collapse.mjs
    node.properties[OPEN] = false;
    syncFold(node);
    assert.equal(w(node, "rho").hidden, true);
    assert.equal(w(node, "rho")._lunaWasHidden, true);
    assert.equal(w(node, "lora_low")._lunaWasHidden, false);
});

test("the button says what it hides", () => {
    const node = makeNode();
    assert.equal(foldLabel(node, BASE), "▸ advanced");
    assert.equal(foldLabel(node, BASE, "DMAD Quality · 2 MP"), "▸ advanced · as DMAD Quality");
    w(node, "cfg_low").value = 2;
    w(node, "memory_saving").value = false;
    assert.equal(foldLabel(node, BASE, "DMAD Quality · 2 MP"), "▸ advanced · 2 changed");
    assert.deepEqual(changedFields(node, BASE), ["cfg_low", "memory_saving"]);
    w(node, "strength_low").value = 0.3;        // a field in sight is not counted
    assert.equal(changedFields(node, BASE).length, 2);
    node.properties[OPEN] = true;
    assert.equal(foldLabel(node, BASE, "DMAD Quality · 2 MP"), "▾ advanced");
});

test("rounding is not a change, and a field without a known default is not counted", () => {
    const node = makeNode({ values: { handover_sigma: 0.923077 } });
    assert.deepEqual(changedFields(node, { ...BASE, handover_sigma: 0.9230769999 }), []);
    assert.deepEqual(changedFields(node, {}), []);
});

test("the node follows its readout when that gets longer or shorter", () => {
    let need = 568;
    const node = { size: [520, 568], computeSize: () => [214, need], setSize(size) { this.size = size; } };
    fitText(node);
    assert.deepEqual(node.size, [520, 568]);
    need = 610;                                 // three warnings more
    fitText(node);
    assert.deepEqual(node.size, [520, 610]);
    need = 568;                                 // put right again
    fitText(node);
    assert.deepEqual(node.size, [520, 568]);
    node.size = [520, 700];                     // the user gave it room: kept, as long as the text fits
    need = 610;
    fitText(node);
    need = 568;
    fitText(node);
    assert.deepEqual(node.size, [520, 700]);
    need = 720;
    fitText(node);
    assert.deepEqual(node.size, [520, 720]);
});

test("a graph from before the button opens folded and is fitted once; later its size is kept", () => {
    // ComfyUI makes a fresh node first (folded, fitted), then puts the saved properties over its own: what the graph
    // itself says about the button is only in the saved properties.
    const node = makeNode();
    node.properties[FIT] = true;
    syncFold(node);
    node.size = [600, 1060];
    fitOnce(node, { "Node name for S&R": "Luna-H3-Sampler" });
    assert.equal(node.properties[OPEN], false);
    assert.equal(node.properties[FIT], true);
    assert.deepEqual(node.size, [600, ROW * (BASIC.length + 2)]);
    node.size = [600, 700];                     // the user gave it room, and saved it
    fitOnce(node, { [OPEN]: false, [FIT]: true });
    assert.deepEqual(node.size, [600, 700]);
});

test("a graph saved open opens open, at its own size", () => {
    const node = makeNode();
    syncFold(node);
    node.properties[OPEN] = true;               // put there by ComfyUI from the saved graph
    node.size = [520, 950];
    fitOnce(node, { [OPEN]: true, [FIT]: true });
    assert.deepEqual(shown(node), [...ORDER, "advanced", "readout"]);
    assert.deepEqual(node.size, [520, 950]);
});
