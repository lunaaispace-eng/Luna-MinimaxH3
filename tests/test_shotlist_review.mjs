import assert from "node:assert/strict";
import test from "node:test";
import {readFileSync} from "node:fs";
import {filmJobIds, filmReadiness, identifyFilmForSave, parseFilm, serializeFilm} from "../web/luna_shotlist_editor.mjs";

test("Film review uses the selected take, reports every blocker and finds the first incomplete row", () => {
    const takes = [{id: "other", stale: false}, {id: "kept", stale: false}];
    const ready = {takes, selected: "kept"};
    const stale = {takes: [takes[0], {id: "kept", stale: true, reason: "Take kept: inputs changed"}], selected: "kept"};
    const missing = {takes, selected: null};
    const result = filmReadiness([ready, stale, missing]);
    assert.equal(result.resumeScene, 2);
    assert.deepEqual(result.rows.map(row => row.text), ["Take 1 · ready", "Take 1 · stale · inputs changed", "No selected take"]);
    assert.equal(filmReadiness([ready, ready]).resumeScene, null);
    assert.equal(filmReadiness([missing, ready]).resumeScene, 1);
});

const film = "26f786c697a649feb01f19286c4df752";
const otherFilm = "e5522c7361514f80899f57b54af9f096";

function exampleNode(name) {
    const source = JSON.parse(readFileSync(new URL("../example_workflows/Luna-H3-ShotList - " + name + ".json", import.meta.url)));
    const node = source.nodes.find(n => ["Luna-H3-ShotList", "Luna-H3-ShotListV2"].includes(n.type));
    node.graph = {
        getNodeById: id => source.nodes.find(n => n.id === id),
        getLink: id => {
            const link = source.links.find(l => l[0] === id);
            return link && {target_id: link[3], target_slot: link[4]};
        },
    };
    return node;
}

test("Saving a legacy standalone workflow keeps its existing render route", () => {
    const node = exampleNode("Queue one scene or whole script");
    const script = parseFilm(node.widgets_values[0]);
    script.story = "Changed story";
    identifyFilmForSave(script, node);
    assert.equal(script.film_id, undefined);
    script.film_id = film;
    identifyFilmForSave(script, node);
    assert.equal(script.film_id, film);
});

test("The standard film uses sampler memory saving and sparse attention without KJ memory nodes", () => {
    const graph = JSON.parse(readFileSync(new URL("../example_workflows/Luna-H3-ShotList - Review and finish film.json", import.meta.url)));
    assert.ok(!graph.nodes.some(n => ["MiniMaxChunkFeedForward", "MiniMaxLowVRAMAttention"].includes(n.type)));
    const node = type => graph.nodes.find(n => n.type === type);
    const sampler = node("Luna-H3-Sampler");
    assert.equal(sampler.widgets_values_named.memory_saving, true);
    const sparse = node("BlockSparseAttention");
    assert.equal(sparse.widgets_values_named.selection, "sol-attn");
    for (const [source, target] of [[node("ModelAttentionBackend"), sparse], [sparse, sampler]]) {
        const index = target.inputs.findIndex(i => i.name === "model");
        const id = target.inputs[index].link;
        assert.deepEqual(graph.links.find(l => l[0] === id), [id, source.id, 0, target.id, index, "MODEL"]);
        assert.ok(source.outputs[0].links.includes(id));
        assert.equal(target.mode, 0);
    }
});

test("Saving on the shipped complete chain initializes and then preserves the film identity", () => {
    const node = exampleNode("Review and finish film");
    const script = parseFilm(node.widgets_values[0]);
    delete script.film_id;
    identifyFilmForSave(script, node);
    assert.match(script.film_id, /^[0-9a-f]{32}$/);
    const original = script.film_id;
    identifyFilmForSave(script, node);
    assert.equal(script.film_id, original);
});

test("Editing another field preserves a full-width fixed seed exactly", () => {
    const film = parseFilm('{"scenes":[{"seed":18446744073709551615}]}');
    film.story = "Changed story";
    assert.match(serializeFilm(film), /"seed": 18446744073709551615\s*}/);
});

function entry(promptId, nodeId, filmId, type = "Luna-H3-ShotList") {
    const script = JSON.stringify({schema: "luna.shotlist/v1", film_id: filmId, scenes: []});
    return [0, promptId, {[nodeId]: {class_type: type, inputs: {script}}}];
}

test("Stop requests target the reviewed film and ShotList node", () => {
    const queue = [
        entry("mine", "15", film),
        entry("same graph position in another film", "15", otherFilm),
        entry("another director node", "19", film),
        entry("another node type", "15", film, "PreviewAny"),
        [0, "wired script", {"15": {class_type: "Luna-H3-ShotList", inputs: {script: ["2", 0]}}}],
    ];
    assert.deepEqual(filmJobIds(queue, "15", film), ["mine"]);
});

test("A missing film or prompt identity cannot issue a global interrupt", () => {
    assert.deepEqual(filmJobIds([entry(null, "4", film)], "4", film), []);
    assert.deepEqual(filmJobIds([entry("legacy", "4", undefined)], "4", undefined), []);
});
