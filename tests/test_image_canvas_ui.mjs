// Luna-H3-ImageSampler's and Luna-H3-ImageStudy's field rules (web/luna_h3_image_canvas.mjs).
//   node --test tests\test_image_canvas_ui.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { ADVANCED, advancedLabel, defaultsOf, fieldRules, LABELS, OPEN, openOldGraph, readoutOf, SAMPLER, STUDY,
    syncFields, trackLoading } from "../web/luna_h3_image_canvas.mjs";

const ROW = 24;
const FIELDS = {
    [SAMPLER]: ["mode", "handover", "noise_seed", "control_after_generate", "sampler_study", "shift_study", "noise_study",
        "sampler_paint", "shift_paint", "lcm_noise", "upscaler_model", "study_mp", "scheduler_study", "steps_study", "scheduler",
        "steps", "head_rule", "rho", "w_min", "w_max", "calm"],
    [STUDY]: ["handover", "noise_seed", "sampler_study", "shift_study", "noise_study", "shift_paint", "upscaler_model", "study_mp",
        "scheduler", "steps", "rho", "w_min", "w_max", "calm"],
};
const SOCKETS = { [SAMPLER]: ["sampler", "sampler_for_study"], [STUDY]: ["sampler_for_study"] };

function makeNode(type, values = {}, links = {}, open = true) {
    const start = { mode: "paint", handover: "stage 2", sampler_paint: "lcm", sampler_study: "lcm", rho: 0, ...values };
    return {
        size: [400, 600],
        properties: { [OPEN]: open },
        widgets: FIELDS[type].map((name) => ({ name, value: start[name] ?? 0, label: name, hidden: false, options: {} })),
        inputs: [...SOCKETS[type].map((name) => ({ name, link: links[name] ?? null })),
            ...FIELDS[type].map((name) => ({ name, widget: { name }, link: links[name] ?? null }))],
        computeSize() { return [400, ROW * this.widgets.filter((w) => !w.hidden).length]; },
        setSize(size) { this.size = size; },
    };
}
const w = (node, name) => node.widgets.find((x) => x.name === name);
const hidden = (node) => node.widgets.filter((x) => x.hidden).map((x) => x.name);
const off = (node) => node.widgets.filter((x) => x.disabled).map((x) => x.name);

test("both passes show at a handover", () => {
    const node = makeNode(SAMPLER);
    syncFields(node, SAMPLER);
    assert.deepEqual(hidden(node), []);
    assert.deepEqual(off(node), ["w_min", "w_max"]);
});

test("off leaves the painting, study only leaves the study", () => {
    let node = makeNode(SAMPLER, { handover: "off" });
    syncFields(node, SAMPLER);
    for (const name of ["sampler_study", "shift_study", "noise_study", "upscaler_model", "study_mp"]) assert.ok(w(node, name).hidden, name);
    for (const name of ["sampler_paint", "shift_paint", "lcm_noise", "handover", "mode"]) assert.ok(!w(node, name).hidden, name);

    node = makeNode(SAMPLER, { mode: "study only" });
    syncFields(node, SAMPLER);
    for (const name of ["handover", "sampler_paint", "lcm_noise", "upscaler_model"]) assert.ok(w(node, name).hidden, name);
    for (const name of ["sampler_study", "shift_study", "noise_study", "study_mp", "mode"]) assert.ok(!w(node, name).hidden, name);
});

test("the study node hides its study at off and keeps the painting's shift", () => {
    const node = makeNode(STUDY, { handover: "off" });
    syncFields(node, STUDY);
    assert.ok(w(node, "sampler_study").hidden && w(node, "upscaler_model").hidden);
    assert.ok(!w(node, "shift_paint").hidden && !w(node, "handover").hidden);
});

test("a hidden field comes back, and the node keeps the room given to it", () => {
    const node = makeNode(SAMPLER, { handover: "off" });
    syncFields(node, SAMPLER);
    const small = node.size[1];
    assert.equal(small, 600 - hidden(node).length * ROW);
    w(node, "handover").value = "stage 3";
    syncFields(node, SAMPLER);
    assert.deepEqual(hidden(node), []);
    assert.equal(node.size[1], 600);
    for (const x of node.widgets) assert.equal(!!x.options.hidden, false, x.name);
});

test("noise is off for samplers that have no dial, per pass", () => {
    const node = makeNode(SAMPLER, { sampler_paint: "euler", sampler_study: "euler_ancestral" });
    syncFields(node, SAMPLER);
    assert.ok(w(node, "lcm_noise").disabled);
    assert.ok(!w(node, "noise_study").disabled);
    w(node, "sampler_paint").value = "lcm";
    syncFields(node, SAMPLER);
    assert.ok(!w(node, "lcm_noise").disabled);
});

test("a wired sampler turns its menu and its noise off", () => {
    const node = makeNode(SAMPLER, {}, { sampler: 5 });
    syncFields(node, SAMPLER);
    assert.deepEqual(["sampler_paint", "lcm_noise"].map((n) => !!w(node, n).disabled), [true, true]);
    assert.ok(!w(node, "sampler_study").disabled);
});

test("a field with a wire is never hidden, and a wired choice hides nothing", () => {
    let node = makeNode(SAMPLER, { handover: "off" }, { shift_study: 9 });
    syncFields(node, SAMPLER);
    assert.ok(!w(node, "shift_study").hidden);
    node = makeNode(SAMPLER, { handover: "off" }, { handover: 9 });
    assert.equal(fieldRules(node, SAMPLER).hidden.size, 0);
});

test("a folded node keeps its fields folded and remembers the change", () => {
    const node = makeNode(SAMPLER, { handover: "off" });
    for (const x of node.widgets) { x._lunaWasHidden = false; x.hidden = true; }
    syncFields(node, SAMPLER);
    assert.equal(w(node, "sampler_study")._lunaWasHidden, true);
    assert.equal(w(node, "sampler_paint")._lunaWasHidden, false);
    assert.ok(w(node, "sampler_paint").hidden);
});

test("a field another rule hid is left alone", () => {
    const node = makeNode(SAMPLER);
    w(node, "head_rule").hidden = true;
    syncFields(node, SAMPLER);
    assert.ok(w(node, "head_rule").hidden);
});

test("advanced is folded until it is opened, and gives its room back", () => {
    for (const type of [SAMPLER, STUDY]) {
        const node = makeNode(type, {}, {}, false);
        syncFields(node, type);
        assert.deepEqual(hidden(node).sort(), [...ADVANCED[type]].sort());
        assert.equal(node.size[1], 600 - ADVANCED[type].length * ROW);
        node.properties[OPEN] = true;
        syncFields(node, type);
        assert.deepEqual(hidden(node), []);
        assert.equal(node.size[1], 600);
    }
});

test("the fold says when something in it is not at its default", () => {
    const node = makeNode(SAMPLER, { rho: 0 }, {}, false);
    const defaults = Object.fromEntries(ADVANCED[SAMPLER].map((n) => [n, w(node, n).value]));
    assert.equal(advancedLabel(node, SAMPLER, defaults), "▸ advanced");
    w(node, "rho").value = 1;
    w(node, "steps").value = 8;
    assert.equal(advancedLabel(node, SAMPLER, defaults), "▸ advanced · 2 changed");
    node.properties[OPEN] = true;
    assert.equal(advancedLabel(node, SAMPLER, defaults), "▾ advanced");
});

test("a graph from before the study opens as one canvas with its own values", () => {
    for (const saved of [["beta", 8, 5, "fixed", "by stage"], ["beta", 8, 5, "fixed", "by stage", 0.95]]) {
        const node = makeNode(SAMPLER, { mode: "beta", handover: 8 });           // as LiteGraph fills it, by position
        assert.equal(openOldGraph(node, SAMPLER, saved, { mode: "paint", handover: "stage 2", lcm_noise: 1 }), true);
        const got = ["mode", "handover", "scheduler", "steps", "noise_seed", "control_after_generate", "head_rule", "lcm_noise"];
        assert.deepEqual(got.map((n) => w(node, n).value), ["paint", "off", "beta", 8, 5, "fixed", "by stage", saved[5] ?? 1]);
    }
});

test("a single-canvas graph keeps lcm and the checkpoint's grid, whatever a fresh node opens on", () => {
    const opens = { mode: "paint", handover: "stage 2", sampler_paint: "euler", shift_paint: 1.75, sampler_study: "euler", scheduler: "h3 grid" };
    const node = makeNode(SAMPLER);
    assert.equal(openOldGraph(node, SAMPLER, ["simple", 6, 5, "fixed", "core"], opens), true);
    const got = ["handover", "sampler_paint", "shift_paint", "scheduler", "steps", "noise_seed"];
    assert.deepEqual(got.map((n) => w(node, n).value), ["off", "lcm", 1, "simple", 6, 5]);
});

test("the first build of 2026-11-29 opens with its own values", () => {
    const saved = ["simple", 6, 999, "fixed", "core", 0.9, "paint", "stage 3", "euler", 1.1, "lcm", 1.2, 0.8, "up.safetensors", 5,
        "beta", 7, 0.25, 0.4, 0.6];
    const node = makeNode(SAMPLER);
    assert.equal(openOldGraph(node, SAMPLER, saved, {}), true);
    const got = ["handover", "lcm_noise", "sampler_paint", "shift_paint", "sampler_study", "shift_study", "noise_study", "study_mp",
        "scheduler_study", "steps_study", "rho", "w_max", "mode"];
    assert.deepEqual(got.map((n) => w(node, n).value), ["stage 3", 0.9, "euler", 1.1, "lcm", 1.2, 0.8, 5, "beta", 7, 0.25, 0.6, "paint"]);
});

test("a graph in this order is left as it was saved", () => {
    const node = makeNode(SAMPLER, { handover: "stage 3" });
    assert.equal(openOldGraph(node, SAMPLER, ["paint", "stage 3", 1, "fixed"]), false);
    assert.equal(openOldGraph(node, SAMPLER, ["study only", "off", 1, "fixed"]), false);
    assert.equal(openOldGraph(node, SAMPLER, undefined), false);
    assert.equal(openOldGraph(makeNode(STUDY), STUDY, ["stage 2", 5]), false);
    assert.equal(w(node, "handover").value, "stage 3");
});

test("calm is shown in every mode, and an older graph opens with it off", () => {
    for (const [type, values] of [[SAMPLER, {}], [SAMPLER, { handover: "off" }], [SAMPLER, { mode: "study only" }], [STUDY, {}],
        [STUDY, { handover: "off" }]]) {
        const node = makeNode(type, values);
        syncFields(node, type);
        assert.ok(!w(node, "calm").hidden && !w(node, "calm").disabled, `${type} ${JSON.stringify(values)}`);
    }
    for (const saved of [["beta", 8, 5, "fixed", "by stage"], ["simple", 6, 999, "fixed", "core", 0.9, "paint", "stage 3", "euler", 1.1,
        "lcm", 1.2, 0.8, "up.safetensors", 5, "beta", 7, 0.25, 0.4, 0.6]]) {
        const node = makeNode(SAMPLER, { calm: 1 });
        openOldGraph(node, SAMPLER, saved, { calm: 0 });
        assert.equal(w(node, "calm").value, 0);
    }
});

test("defaults come from the node's definition", () => {
    assert.deepEqual(defaultsOf({ input: { required: { model: ["MODEL"] }, optional: { rho: ["FLOAT", { default: 0 }] } } }), { rho: 0 });
});

test("labels change what is read, not the ids", () => {
    const node = makeNode(SAMPLER);
    syncFields(node, SAMPLER);
    for (const [id, label] of Object.entries(LABELS[SAMPLER])) assert.equal(w(node, id).label, label);
    assert.equal(node.inputs.find((i) => i.name === "sampler").label, "sampler_for_paint");
    const own = makeNode(SAMPLER);
    w(own, "lcm_noise").label = "my own name";
    syncFields(own, SAMPLER);
    assert.equal(w(own, "lcm_noise").label, "my own name");
});

test("loading a saved graph never changes its height, however often", () => {
    // LiteGraph's order: properties and size first, then a wire event per wire, then the field values.
    for (const open of [true, false]) {
        let saved = makeNode(SAMPLER, {}, {}, open);
        syncFields(saved, SAMPLER);
        let height = saved.size[1];
        for (let i = 0; i < 4; i++) {
            class Node {
                configure(info) {
                    this.properties = { ...info.properties };
                    this.size = [...info.size];
                    for (let k = 0; k < 2; k++) this.onConnectionsChange();
                }
                onConnectionsChange() { syncFields(this, SAMPLER, { resize: !this._lunaLoading }); }
            }
            trackLoading(Node.prototype);
            const node = Object.assign(new Node(), makeNode(SAMPLER, {}, {}, false));
            node.computeSize = saved.computeSize;
            node.setSize = saved.setSize;
            syncFields(node, SAMPLER);                              // created folded
            node.configure({ properties: { [OPEN]: open }, size: [400, height] });
            syncFields(node, SAMPLER, { resize: false });           // onConfigure
            assert.equal(node.size[1], height, `open ${open}, load ${i}`);
            assert.equal(node._lunaLoading, false);
            height = node.size[1];
        }
    }
});

test("a wire made by hand still resizes the node", () => {
    const node = makeNode(SAMPLER, {}, {}, false);
    syncFields(node, SAMPLER);
    const before = node.size[1];
    node.inputs.find((i) => i.widget?.name === "rho").link = 5;     // a folded field that gets a wire shows
    syncFields(node, SAMPLER, { resize: true });
    assert.equal(node.size[1], before + ROW);
});

test("the readout splits into lines", () => {
    assert.deepEqual(readoutOf({ text: ["a\nb"] }), ["a", "b"]);
    assert.deepEqual(readoutOf({}), []);
});
