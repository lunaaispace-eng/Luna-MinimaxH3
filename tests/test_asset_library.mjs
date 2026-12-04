// Luna-H3-AssetLoader's library in JS (web/luna_asset_loader.js, the "library" block) gives the same ids, names, @ names
// and roles as asset_library.py for the same two field texts, and what the cards do to media_state (add, remove, drag,
// type into image_paths, rename, save and reopen) keeps every id and every picture's role and placement.
//     node --test tests/test_asset_library.mjs
// The Python side runs ComfyUI's Python (env LUNA_PYTHON, default E:\ComfyUI-Easy-Install\python_embeded\python.exe);
// without it the comparison is skipped.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const PY = process.env.LUNA_PYTHON || "E:\\ComfyUI-Easy-Install\\python_embeded\\python.exe";
const ROWS = JSON.parse(readFileSync(join(root, "tests", "scene_rows.json"), "utf8"));
const SRC = readFileSync(join(root, "web", "luna_asset_loader.js"), "utf8");

// The blocks are pure (no app, no DOM), so they run here as they are. The frame rule block brings parseMedia and mediaJSON.
function blocks() {
    const grab = (name) => {
        const m = SRC.match(new RegExp(`// --- ${name}: begin[^\\n]*\\n([\\s\\S]*?)// --- ${name}: end ---`));
        assert.ok(m, `${name} block not found`);
        return m[1];
    };
    return new Function(`${grab("frame rule")}\n${grab("library")}\nreturn { libraryEntries, libraryCatalog, pictureCards,
        stampLibrary, addCard, removeCard, moveCard, retypePaths, itemsByCard, setIdentity, newCardId, aliasNumber, oneLine, splitPaths,
        parseMedia, mediaJSON };`)();
}
const L = blocks();

const FIX = ROWS.library;
const FIX_PATHS = FIX.image_paths.split("\n");
const clone = (x) => JSON.parse(JSON.stringify(x));

// Same inputs on both sides: [paths, data] (data may be anything media_state can hold).
const CASES = {
    fixture: [FIX_PATHS, FIX.media_state],
    "cards from before IDs": [["sub/a.b.png", "b.png", "[input]c"], {
        pictures: [{ role: "key", at: 3 }, {}, { role: "ref" }],
        audio: [{ file: "s.wav" }, { file: "t.wav", role: "lock" }, { file: "u.wav", role: "ref" }, { file: "v.wav", role: "guide" }],
        video: [{ file: "v.mp4" }, { file: "w.mp4", role: "guide" }, { role: "guide" }, { file: "x.mp4", role: "weird" }],
    }],
    twins: [["a.png", "a.png", "b.png"], { pictures: [{ id: "x", alias: "@image7" }, { id: "x", alias: "@image7" }, { id: " ", alias: "@image7" }] }],
    "hand typed lines": [["new.png", "a.png", "c.png"], { pictures: [{ id: "A", file: "a.png", name: "alpha" }, { id: "B", file: "b.png" }, { id: "C", file: "c.png", alias: "@image9" }] }],
    "names and files": [["dir\\sub\\Pic One.PNG [input]", "noext", ".hidden", "a.b.c.png"], {
        pictures: [{ name: "  a <b>  c " }, { name: "x".repeat(200) }, { name: "   " }, { name: 5 }] }],
    "aliases of every shape": [["1.png", "2.png", "3.png", "4.png", "5.png", "6.png", "7.png"], {
        pictures: [{ alias: "@IMAGE3" }, { alias: " @image2 " }, { alias: "@video1" }, { alias: "@image0" }, { alias: "@image01" },
                   { alias: "@image" }, { alias: 12 }] }],
    "roles of a sound": [[], { audio: [{ file: "a.wav", role: "guide" }, { file: "b.wav", role: "lock" }, { file: "c.wav", role: "bogus" }, { file: "d.wav" }] }],
    "not what it should be": [["a.png", "b.png"], { pictures: [null, "x", 5], video: [null, 3, { file: "v.mp4" }], audio: "no" }],
    "pictures not a list": [["a.png"], { pictures: { 0: {} }, audio: [{ file: "s.wav", id: 5 }] }],
    "data not a dict": [["a.png"], []],
    "id clashes with a fallback": [["a.png", "b.png"], { pictures: [{}, { id: "image-1" }], audio: [{ file: "s.wav", id: "audio-2" }, { file: "t.wav" }] }],
    empty: [[], {}],
    "directing functions and stable holder": [["room.png", "guitar.png", "woman.png", "dress.png"], {pictures: [
        {image_function: "setting"}, {image_function: "instrument", holder_id: "singer"},
        {id: "singer", image_function: "performer"}, {image_function: "outfit", holder_id: "singer"},
    ]}],
};

const PY_SNIPPET = `
import json, sys
sys.path.insert(0, sys.argv[1])
import asset_library as lib
cases = json.load(sys.stdin)
out = {}
for name, (paths, data) in cases["entries"].items():
    out[name] = lib.entries(paths, data)
out["catalog"] = [lib.catalog(a, b) for a, b in cases["catalog"]]
print(json.dumps(out))
`;
const TEXTS = [[FIX.image_paths, JSON.stringify(FIX.media_state)], ['"a.png"\r\n\n  "b.png"  \n', '{"pictures": [{"id": "z", "file": "b.png"}]}'],
               ["a.png", "not json"], ["a.png", ""], ["a.png", "[1, 2]"], ['""x""', "{}"]];

function python(cases, catalog) {
    const r = spawnSync(PY, ["-I", "-c", PY_SNIPPET, root], { encoding: "utf8", input: JSON.stringify({ entries: cases, catalog }) });
    assert.equal(r.status, 0, r.stderr);
    return JSON.parse(r.stdout);
}

test("the JS library and asset_library.py give the same entries for the same cards", { skip: !existsSync(PY) && `no Python at ${PY}` }, () => {
    const py = python(CASES, TEXTS);
    for (const [name, [paths, data]] of Object.entries(CASES)) {
        const was = clone(data);
        assert.deepEqual(L.libraryEntries(paths, data), py[name], name);
        assert.deepEqual(data, was, `${name}: reading the library changes nothing`);
    }
    assert.deepEqual(TEXTS.map(([a, b]) => L.libraryCatalog(a, b)), py.catalog);
});

test("a card from before IDs has the fallback id it is given when first written", () => {
    const [paths, data] = [["a.png", "b.png", "c.png"], { audio: [{ file: "s.wav" }, { file: "t.wav" }], video: [{ file: "v.mp4" }] }];
    const before = L.libraryEntries(paths, data).map((e) => e.id);
    assert.deepEqual(before, ["image-1", "image-2", "image-3", "video-1", "audio-1", "audio-2"]);
    L.stampLibrary(paths, data);
    assert.deepEqual(data.pictures.map((c) => [c.id, c.file]), [["image-1", "a.png"], ["image-2", "b.png"], ["image-3", "c.png"]]);
    assert.deepEqual([...data.video, ...data.audio].map((c) => c.id), ["video-1", "audio-1", "audio-2"]);
    assert.deepEqual(L.libraryEntries(paths, data).map((e) => e.id), before);
    assert.ok(data.pictures.every((c) => c.alias === undefined), "unwired: no @ name is stored");
    assert.ok(L.stampLibrary(paths, clone(data), true).pictures.every((c) => /^@image[1-3]$/.test(c.alias)), "wired: they are");
});

test("an assignment made before stays right when the cards move: a removal, a drag, a typed line", () => {
    for (const wired of [false, true]) {
        const paths = ["a.png", "b.png", "c.png", "d.png"];
        const data = { pictures: [{}, { role: "key", at: 9 }, {}, {}] };
        const id = Object.fromEntries(L.libraryEntries(paths, data).map((e) => [e.file, e.id]));   // what a scene named
        let now = L.removeCard(paths, data, "image", 0, wired);
        assert.deepEqual(now, ["b.png", "c.png", "d.png"]);
        now = L.moveCard(now, data, 2, 0, wired);
        assert.deepEqual(now, ["d.png", "b.png", "c.png"]);
        const typed = ["new.png", ...now.slice(1)];
        now = typed;
        L.retypePaths(["d.png", "b.png", "c.png"], typed, data, wired);
        const e = Object.fromEntries(L.libraryEntries(now, data).filter((x) => x.kind === "image").map((x) => [x.file, x]));
        assert.equal(e["b.png"].id, id["b.png"]);
        assert.equal(e["c.png"].id, id["c.png"]);
        assert.equal(e["b.png"].role, "guide", "the keyframe card keeps its role");
        assert.equal(data.pictures[1].at, 9, "and its frame");
        assert.equal(e["new.png"].id, id["d.png"], "another file on its own line is the same card");
        assert.equal(new Set(Object.values(e).map((x) => x.id)).size, 3);
        assert.equal(new Set(Object.values(e).map((x) => x.alias)).size, 3);
    }
});

test("@ names: wired they stay with their card and a new card takes the highest + 1; unwired the cards renumber", () => {
    const paths = ["a.png", "b.png", "c.png"];
    const names = (p, d) => Object.fromEntries(L.libraryEntries(p, d).filter((e) => e.kind === "image").map((e) => [e.file, e.alias]));
    const wired = { pictures: [{}, {}, {}] };
    L.stampLibrary(paths, wired, true);
    let p = L.removeCard(paths, wired, "image", 0, true);
    assert.deepEqual(names(p, wired), { "b.png": "@image2", "c.png": "@image3" });
    p = L.addCard(p, wired, "image", { file: "z.png" }, true);
    assert.equal(names(p, wired)["z.png"], "@image4");
    p = L.moveCard(p, wired, 2, 0, true);
    assert.deepEqual(names(p, wired), { "c.png": "@image3", "b.png": "@image2", "z.png": "@image4" }, "an @ name goes with its card");
    const plain = { pictures: [{}, {}, {}] };
    L.stampLibrary(paths, plain, false);
    p = L.removeCard(paths, plain, "image", 0, false);
    assert.deepEqual(names(p, plain), { "b.png": "@image1", "c.png": "@image2" }, "unwired: removal is the renumbering");
    p = L.moveCard(p, plain, 1, 0, false);
    assert.deepEqual(names(p, plain), { "c.png": "@image1", "b.png": "@image2" }, "and so is a drag");
    // The same for a clip and a sound.
    const media = { video: [{ file: "v1.mp4" }, { file: "v2.mp4" }], audio: [{ file: "s1.wav" }, { file: "s2.wav" }] };
    L.removeCard([], media, "audio", 0, true);
    L.addCard([], media, "audio", { file: "s3.wav" }, true);
    assert.deepEqual(L.libraryEntries([], media).filter((e) => e.kind === "audio").map((e) => [e.file, e.alias]),
                     [["s2.wav", "@audio2"], ["s3.wav", "@audio3"]]);
});

test("the Name and @ number row: a number another card has is swapped, a cleared name is the file's name", () => {
    const paths = ["a.png", "b.png", "c.png"];
    const data = { pictures: [{}, {}, {}] };
    L.setIdentity(paths, data, "image", 0, { number: 3 });
    const got = Object.fromEntries(L.libraryEntries(paths, data).map((e) => [e.file, e.alias]));
    assert.deepEqual(got, { "a.png": "@image3", "b.png": "@image2", "c.png": "@image1" });
    L.setIdentity(paths, data, "image", 1, { name: "  the <station> " });
    assert.equal(L.libraryEntries(paths, data)[1].name, "the station");
    L.setIdentity(paths, data, "image", 1, { name: "" });
    assert.equal(L.libraryEntries(paths, data)[1].name, "b");
    L.setIdentity(paths, data, "image", 2, { number: 12 });
    assert.equal(L.libraryEntries(paths, data)[2].alias, "@image12");
    L.setIdentity(paths, data, "image", 2, { number: 0 });
    L.setIdentity(paths, data, "image", 2, { number: "x" });
    assert.equal(L.libraryEntries(paths, data)[2].alias, "@image12", "a number that is no number changes nothing");
    assert.equal(new Set(L.libraryEntries(paths, data).map((e) => e.alias)).size, 3);
});

test("save and reopen: the ids, names, @ names and roles come back, with and without a keyframe", () => {
    for (const key of [false, true]) {
        const paths = ["a.png", "b.png"];
        const data = L.parseMedia("");
        data.audio.push({ file: "s.wav" });
        L.addCard(paths, data, "image", { file: "c.png" }, true);
        const next = [...paths, "c.png"];
        L.setIdentity(next, data, "image", 1, { name: "station", number: 7 }, true);
        if (key) data.pictures[0].role = "key";
        L.stampLibrary(next, data, true);
        const text = L.mediaJSON(data);
        assert.ok(text, "something is saved");
        const back = L.parseMedia(text);
        assert.deepEqual(L.libraryEntries(next, back), L.libraryEntries(next, data));
        assert.equal(L.libraryEntries(next, back)[1].alias, "@image7");
        assert.equal(JSON.parse(text).pictures.length, 3, "the pictures are kept even with no keyframe");
        assert.deepEqual(JSON.parse(text).pictures.map((c) => c.file), next);
    }
});

test("an old workflow is not changed by reading it: no card is written until one is touched", () => {
    const old = JSON.stringify({ audio: [{ file: "s.wav", start: 4, vocals: "v.wav" }], pictures: [{ role: "key", at: 5 }, {}], settings: { overlap: 39 } });
    const back = L.parseMedia(old);
    L.libraryEntries(["a.png", "b.png"], back);
    L.libraryCatalog("a.png\nb.png", old);
    assert.deepEqual(JSON.parse(L.mediaJSON(back)).pictures, [{ role: "key", at: 5 }, {}]);
    assert.ok(!JSON.stringify(back).includes('"id"'));
});

test("an ID is the kind and eight hex digits, made once", () => {
    const ids = new Set(Array.from({ length: 200 }, () => L.newCardId("audio")));
    assert.equal(ids.size, 200);
    for (const id of ids) assert.match(id, /^audio-[0-9a-f]{8}$/);
});

test("more than 9 pictures, 3 clips and 3 sounds are cards like any other", () => {
    const paths = Array.from({ length: 25 }, (_, i) => `p${i}.png`);
    const data = { video: Array.from({ length: 5 }, (_, i) => ({ file: `v${i}.mp4` })), audio: Array.from({ length: 6 }, (_, i) => ({ file: `s${i}.wav` })) };
    const e = L.libraryEntries(paths, data);
    assert.deepEqual([25, 5, 6], ["image", "video", "audio"].map((k) => e.filter((x) => x.kind === k).length));
    assert.equal(new Set(e.map((x) => x.id)).size, 36);
    assert.equal(e.filter((x) => x.role === "master").length, 1);
});

test("the frontend wires the library to the scene editor, the grids and the slots", () => {
    assert.match(SRC, /this\.lunaAssetCatalog = \(\) =>/);
    assert.match(SRC, /const TAIL_OUTS = \[\["fps", "FLOAT"\], \["vocals", "AUDIO"\], \["start_picture", "IMAGE"\], \["end_picture", "IMAGE"\]\]/);
    assert.match(SRC, /thumb: e\.kind === "image" \? viewURL\(e\.file\) : e\.kind === "video" \? stripURL\(e\.file, 1\) : null/);
    assert.match(SRC, /GRID_ROWS = \[3, 2, 2\]/);
    assert.ok(!/slice\(0, MAX\)/.test(SRC), "no card is dropped past nine");
});

test("a typed line leaves every sizing item with its picture", () => {
    const items = [{}, { mode: "max_mp" }, { mode: "longest_side" }];
    assert.deepEqual(L.itemsByCard(items, ["a", "b", "c"], ["new", "a", "b", "c"]), [{}, {}, { mode: "max_mp" }, { mode: "longest_side" }]);
    assert.deepEqual(L.itemsByCard(items, ["a", "b", "c"], ["c", "a"]), [{ mode: "longest_side" }]);
    assert.deepEqual(L.itemsByCard([], ["a"], ["a", "b"]), []);
});

test("a typed line takes the highest @ number + 1 when ShotList is wired", () => {
    const data = clone(FIX.media_state), now = ["new.png", ...FIX_PATHS, "newer.png"];
    L.retypePaths(FIX_PATHS, now, data, true);
    const pics = L.libraryEntries(now, data).filter((e) => e.kind === "image");
    assert.deepEqual([pics[0].alias, pics[21].alias, pics[12].alias, pics[12].id], ["@image21", "@image22", "@image12", "doorway"]);
});

test("a name typed letter by letter is one card, and one letter more or less is no other card", () => {
    const data = clone(FIX.media_state);
    let lines = FIX_PATHS;
    const type = (next) => { L.retypePaths(lines, next, data, true); lines = next; };
    for (const name of ["k", "ke", "key", "key.png"]) type([...FIX_PATHS, name]);
    const last = () => L.libraryEntries(lines, data).filter((e) => e.kind === "image")[20];
    assert.equal(last().alias, "@image21");
    const id = last().id;
    assert.match(id, /^image-[0-9a-f]{8}$/);
    type([...FIX_PATHS.slice(0, 11), "lib_12_doorway.pngx", ...FIX_PATHS.slice(12), "key.png"]);
    type([...FIX_PATHS, "key.png"]);
    const door = L.libraryEntries(lines, data)[11];
    assert.deepEqual([door.asset_id ?? door.id, door.alias, door.name, last().id], ["doorway", "@image12", "doorway", id]);
});

test("an @ name of one's own is never lost: with a stored one the cards keep theirs, wired or not", () => {
    const paths = ["a.png", "b.png", "c.png"], data = { pictures: [{}, {}, {}] };
    L.setIdentity(paths, data, "image", 2, { number: 12 }, false);
    let now = L.moveCard(paths, data, 0, 2, false);
    const names = () => Object.fromEntries(L.libraryEntries(now, data).filter((e) => e.kind === "image").map((e) => [e.file, e.alias]));
    assert.deepEqual(names(), { "b.png": "@image2", "c.png": "@image12", "a.png": "@image1" });
    now = L.removeCard(now, data, "image", 0, false);
    assert.deepEqual(names(), { "c.png": "@image12", "a.png": "@image1" });
    now = L.addCard(now, data, "image", { file: "d.png" }, false);
    assert.equal(names()["d.png"], "@image13");
});
