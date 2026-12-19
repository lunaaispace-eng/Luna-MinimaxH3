// Luna-H3-Render's buttons, its list of drafts and what a run is sent with (web/luna_h3_render.mjs).
//   node --test tests\test_render_ui.mjs

import test from "node:test";
import assert from "node:assert/strict";
import { draftLine, HEIGHT, hit, layout, MODES, press, stampDraft, targets } from "../web/luna_h3_render.mjs";

const at = (day, hour, minute) => new Date(2026, 11, day, hour, minute).getTime() / 1000;
const D1 = { id: "20261220-143210-s12345", made: at(20, 14, 32), frames: 243, seed: 12345 };
const D2 = { id: "20261219-231005-s777", made: at(19, 23, 10), frames: 124, seed: 777 };
const NOW = new Date(2026, 11, 20, 15, 0);
const READY = { wired: true, chained: false, drafts: [D1, D2], value: "newest" };

test("draft and finalize do nothing while the node is not wired", () => {
    for (const mode of ["draft", "finalize"]) {
        const result = press(mode, { ...READY, wired: false });
        assert.equal(result.run, false);
        assert.match(result.note, /connect render to Luna-H3-Sampler/i);
    }
    assert.equal(press("full", { ...READY, wired: false }).run, true);
});

test("a chain of clips is refused before the run", () => {
    for (const mode of ["draft", "finalize"]) {
        const result = press(mode, { ...READY, chained: true });
        assert.equal(result.run, false);
        assert.match(result.note, /Full render/);
    }
    assert.equal(press("full", { ...READY, chained: true }).run, true);
});

test("finalize waits for a draft, and for another one when the picked one is gone", () => {
    assert.deepEqual(press("finalize", { ...READY, drafts: [] }), { run: false, times: "once", note: "No draft yet. Press Draft first." });
    assert.deepEqual(press("finalize", { ...READY, value: "20200101-000000-s1" }),
        { run: false, times: "once", note: "That draft is gone. Pick another." });
    assert.equal(press("draft", { ...READY, drafts: [] }).run, true);
    assert.equal(press("finalize", { ...READY, value: D2.id }).run, true);
});

test("a draft follows the batch count, a finalize runs once", () => {
    assert.deepEqual(press("draft", READY), { run: true, times: "queue", note: "" });
    assert.deepEqual(press("full", READY), { run: true, times: "queue", note: "" });
    assert.deepEqual(press("finalize", READY), { run: true, times: "once", note: "" });
});

test("the line names the newest, a picked one and a missing one", () => {
    assert.equal(draftLine("newest", [D1, D2], NOW), "newest · 14:32 · 10 s · seed 12345");
    assert.equal(draftLine("newest", [D2], NOW), "newest · 19 Dec 23:10 · 5 s · seed 777");
    assert.equal(draftLine(D2.id, [D1, D2], NOW), "19 Dec 23:10 · 5 s · seed 777");
    assert.equal(draftLine(D1.id, [D1, D2], NOW), "20 Dec 14:32 · 10 s · seed 12345");
    assert.equal(draftLine("newest", [], NOW), "no draft yet");
    assert.equal(draftLine("20200101-000000-s1", [D1], NOW), "that draft is gone, pick another");
});

test("every button and the list are hit where they are drawn, at 300 and 600 wide", () => {
    for (const width of [300, 600]) {
        const boxes = layout(width);
        assert.deepEqual(boxes.map((b) => b.name), ["full", "draft", "finalize", "list"]);
        for (const b of boxes) {
            assert.equal(hit(b.x + b.w / 2, b.y + b.h / 2, width), b.name);
            assert.ok(b.x >= 0 && b.x + b.w <= width && b.y >= 0 && b.y + b.h <= HEIGHT);
        }
        for (let i = 1; i < 3; i += 1) assert.ok(boxes[i].x >= boxes[i - 1].x + boxes[i - 1].w);
        assert.equal(hit(2, 2, width), null);
    }
    assert.deepEqual(MODES, [["full", "Full render"], ["draft", "Draft"], ["finalize", "Finalize"]]);
});

// The run ComfyUI sends for the user's Main, cut to its node types and wires. Switch nodes are not in it.
function MAIN(mode, { upscale = true, wired = true, draft = "newest" } = {}) {
    const node = (class_type, inputs = {}) => ({ class_type, inputs });
    const out = {
        99: node("easy positive"),
        174: node("JoinStrings", { string2: ["184", 0] }),
        184: node("ComfySwitchNode", { on_false: ["99", 0] }),
        251: node("ShowText|pysssss", { text: ["174", 0] }),
        255: node("MiniMaxH3ReferenceToVideo", { prompt: ["251", 0] }),
        103: node("LayerUtility: PurgeVRAM V2", { anything: ["255", 0] }),
        77: node("ConditioningZeroOut", { conditioning: ["103", 0] }),
        300: node("Luna-H3-Render", { mode, draft, finalize_strength: 0.3, prompt_text: ["184", 0] }),
        253: node("Luna-H3-Sampler", { positive: ["103", 0], negative: ["77", 0], latent_image: ["255", 1],
            ...(wired ? { render: ["300", 0] } : {}) }),
        63: node("LTXVSeparateAVLatent", { av_latent: ["253", 0] }),
        64: node("VAEDecode", { samples: ["63", 0] }),
        179: node("Luna-RTXFrameGen", { images: ["64", 0] }),
        180: node("Luna-Watermark", { images: ["179", 0] }),
        231: node("Luna-SaveVideo", { images: ["64", 0], prompt_text: ["300", 1] }),
    };
    if (upscale) out[237] = node("Luna-RelayVSR", { images: ["180", 0] });
    return out;
}
const OUTPUTS = new Set(["LayerUtility: PurgeVRAM V2", "ShowText|pysssss", "Luna-SaveVideo", "Luna-RelayVSR", "PreviewAny"]);
const isOutput = (type) => OUTPUTS.has(type);

test("finalize runs Save Video and 4K only, not Purge VRAM or ShowText", () => {
    assert.deepEqual(targets(MAIN("finalize"), isOutput).sort(), ["231", "237"]);
    assert.deepEqual(targets(MAIN("finalize", { upscale: false }), isOutput), ["231"]);
});

test("a draft leaves the 4K upscale out, with what hangs on it, and keeps the rest", () => {
    assert.deepEqual(targets(MAIN("draft"), isOutput).sort(), ["103", "231", "251"]);
    const more = MAIN("draft");
    more[400] = { class_type: "PreviewAny", inputs: { source: ["237", 0] } };
    assert.deepEqual(targets(more, isOutput).sort(), ["103", "231", "251"]);
});

test("nothing to leave out, full, no render node or a loose one: the run is sent as it is", () => {
    assert.equal(targets(MAIN("draft", { upscale: false }), isOutput), null);
    assert.equal(targets(MAIN("full"), isOutput), null);
    assert.equal(targets(MAIN("finalize", { wired: false }), isOutput), null);
    assert.equal(targets(MAIN("draft", { wired: false }), isOutput), null);
    const bare = MAIN("finalize");
    delete bare[300];
    assert.equal(targets(bare, isOutput), null);
    assert.equal(targets({}, isOutput), null);
    const last = MAIN("draft");
    for (const id of [231, 103, 251]) delete last[id];      // the upscale is the only output: better that than no run
    last[253].inputs = { render: ["300", 0] };
    assert.equal(targets(last, isOutput), null);
});

test("a sampler without the node keeps its outputs out of finalize", () => {
    const two = MAIN("finalize");
    two[500] = { class_type: "Luna-H3-Sampler", inputs: {} };
    two[501] = { class_type: "Luna-SaveVideo", inputs: { images: ["500", 0] } };
    assert.deepEqual(targets(two, isOutput).sort(), ["231", "237"]);
});

test("a sampler inside a subgraph is found by its long id", () => {
    const run = { "9:300": { class_type: "Luna-H3-Render", inputs: { mode: "finalize" } },
        "9:253": { class_type: "Luna-H3-Sampler", inputs: { render: ["9:300", 0] } },
        231: { class_type: "Luna-SaveVideo", inputs: { images: ["9:253", 0] } },
        251: { class_type: "ShowText|pysssss", inputs: {} } };
    assert.deepEqual(targets(run, isOutput), ["231"]);
});

test("finalize sends the draft's own name in the run and in the workflow sent with it", () => {
    const prompt = { output: MAIN("finalize"),
        workflow: { nodes: [{ id: 300, type: "Luna-H3-Render", widgets_values: ["finalize", "newest", 0.3],
            widgets_values_named: { mode: "finalize", draft: "newest", finalize_strength: 0.3 } }, { id: 1, type: "X", widgets_values: ["newest"] }] } };
    stampDraft(prompt, [D1, D2]);
    assert.equal(prompt.output[300].inputs.draft, D1.id);
    assert.deepEqual(prompt.workflow.nodes.map((n) => n.widgets_values), [["finalize", D1.id, 0.3], ["newest"]]);
    assert.deepEqual(prompt.workflow.nodes[0].widgets_values_named, { mode: "finalize", draft: D1.id, finalize_strength: 0.3 });
});

test("a picked draft, another mode and an empty list are sent as they are", () => {
    for (const [mode, draft, drafts] of [["finalize", D2.id, [D1]], ["draft", "newest", [D1]], ["full", "newest", [D1]], ["finalize", "newest", []]]) {
        const prompt = { output: MAIN(mode, { draft }), workflow: { nodes: [{ id: 300, type: "Luna-H3-Render", widgets_values: [mode, draft, 0.3] }] } };
        stampDraft(prompt, drafts);
        assert.equal(prompt.output[300].inputs.draft, draft);
        assert.equal(prompt.workflow.nodes[0].widgets_values[1], draft);
    }
    stampDraft({ output: MAIN("finalize") }, [D1]);     // a run sent without its workflow
});
