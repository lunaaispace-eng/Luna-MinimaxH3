// Luna-H3-ShotList — the table under the script: every scene's song window, editable.
//
// The script text is the truth (it is what runs, what a song analysis writes, what
// a wire can replace). The table is drawn from the server's reading of it — the same
// shot_plan.py the run uses, through /lunasave/shot-list — and an edit in the table
// rewrites only that scene's line, so comments and settings lines stay.
//
// The node also answers lunaValueOf(output) for the scene picked now, so Luna-H3-AssetLoader
// can lock its song window to this scene before a run (sourceValue in
// luna_asset_loader.js).

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { LUNA } from "./luna_theme.mjs";
import { keepNodeWidth } from "./luna_widget_width.mjs";
import { editFilm, filmJobIds, hasTakeRoute, reviewFilm } from "./luna_shotlist_editor.mjs";

const NODE = "Luna-H3-ShotList";
const FILM = "Luna-H3-ShotListV2";
import { outputMenu } from "./luna_film_ports.mjs";
const KEYS = ["script", "grid", "overlap", "scene", "make"];
const ROW_H = 24, HEAD_H = 24, FOOT_H = 52, MAX_ROWS = 12;

const W = (node, name) => node.widgets?.find((w) => w.name === name);
const clock = (s) => {
    s = Math.max(0, Number(s) || 0);
    const m = Math.floor(s / 60);
    return `${m}:${(s - m * 60).toFixed(2).padStart(5, "0")}`;
};
// shot_plan.scene_line, for writing an edited row back.
const sceneLine = (start, length, prompt) =>
    `${start.trim().padEnd(8)} | ${length.trim().padEnd(6)} | ${prompt.trim()}`.trimEnd();

let _css = false;
function injectCSS() {
    if (_css) return;
    _css = true;
    const C = LUNA;
    const s = document.createElement("style");
    s.id = "luna-sl-css";
    s.textContent = `
.luna-sl{display:flex;flex-direction:column;width:100%;height:100%;box-sizing:border-box;font:12px Inter,system-ui,sans-serif;color:${C.text}}
.luna-sl [hidden]{display:none!important}
.luna-sl-tb{flex:1 1 auto;min-height:0;overflow:auto;border:1px solid ${C.border};border-radius:6px;background:${C.bg}}
.luna-sl table{width:100%;border-collapse:collapse;table-layout:fixed}
.luna-sl th{position:sticky;top:0;background:${C.panel};color:${C.muted};font-weight:500;text-align:left;padding:0 5px;height:${HEAD_H}px;border-bottom:1px solid ${C.border}}
.luna-sl td{height:${ROW_H - 1}px;padding:0 5px;border-bottom:1px solid ${C.border}55;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.luna-sl tr.cur td{background:${C.accentSoft}}
.luna-sl tr.cur td.n{color:${C.accent};font-weight:600}
.luna-sl tr.running td.n{box-shadow:inset 3px 0 currentColor}
.luna-sl-progress{font-weight:600;padding:2px 6px}
.luna-sl td.n{cursor:pointer;color:${C.muted};text-align:right}
.luna-sl td.n:hover{color:${C.accent}}
.luna-sl td.dim{color:${C.muted}}
.luna-sl td input{width:100%;box-sizing:border-box;background:transparent;border:1px solid transparent;border-radius:3px;color:${C.text};font:inherit;padding:1px 3px}
.luna-sl td input:hover{border-color:${C.border}}
.luna-sl td input:focus{outline:none;border-color:${C.accent};background:${C.panel}}
.luna-sl td input.auto{color:${C.muted};font-style:italic}
.luna-sl td.x{cursor:pointer;color:${C.muted};text-align:center}
.luna-sl td.x:hover{color:${C.danger}}
.luna-sl-ft{display:flex;align-items:flex-start;gap:8px;padding-top:5px;min-height:0}
.luna-sl-add{flex:0 0 auto;cursor:pointer;padding:2px 9px;border:1px solid ${C.border};border-radius:4px;color:${C.accent}}
.luna-sl-add:hover{border-color:${C.accent}}
.luna-sl-st{flex:1;color:${C.muted};line-height:1.35}
.luna-sl-st.err{color:${C.danger}}
.luna-shotlist-dialog{box-sizing:border-box;width:min(760px,94vw);max-height:90vh;overflow:auto;background:${C.bg};color:${C.text};border:1px solid ${C.border};border-radius:8px;padding:18px;font:14px system-ui}
.luna-shotlist-dialog::backdrop{background:#0009}
.luna-shotlist-dialog h2{margin:0 0 12px;font-size:19px}
.luna-shotlist-dialog label{display:grid;gap:3px;margin:6px 0;color:${C.muted};min-width:0}
.luna-shotlist-dialog :is(input,textarea,select,button),.luna-sl-edit{background:${C.panel};color:${C.text};border:1px solid ${C.border};border-radius:4px;padding:5px;font:inherit;min-width:0}
.luna-shotlist-dialog textarea{min-height:44px;resize:vertical}
.luna-shotlist-dialog :is(nav,footer,.sl-meta,.sl-asset){display:flex;align-items:end;flex-wrap:wrap;gap:6px}
.luna-shotlist-dialog .sl-meta label,.luna-shotlist-dialog .sl-asset label{flex:1 1 92px}
.luna-shotlist-dialog nav{margin:10px 0}
.luna-shotlist-dialog fieldset{margin-top:10px;border:1px solid ${C.border}}
.luna-shotlist-dialog details label{display:inline-flex;align-items:center;margin-right:6px}
.luna-shotlist-dialog [role=alert]{color:${C.danger}}
.luna-shotlist-dialog button:disabled{opacity:.45}
.luna-takes-dialog video{display:block;width:100%;max-height:clamp(160px,calc(90vh - 377px),46vh);object-fit:contain;background:#111;border-radius:4px}
.luna-takes-dialog [hidden]{display:none}
.luna-takes-dialog [role=status]:empty{display:none}
.luna-takes-dialog footer{margin-top:10px}
`;
    document.head.appendChild(s);
}

const signature = (node) => KEYS.map((k) => String(W(node, k)?.value ?? "")).join("\u0001");
const scriptWired = (node) => {
    const inp = node.inputs?.find((i) => i.name === "script");
    return !!inp && inp.link != null;
};

async function refresh(node) {
    const ui = node._lunaSL;
    const sig = signature(node);
    ui.asking = sig;
    let r;
    try {
        const res = await api.fetchApi("/lunasave/shot-list", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ script: String(W(node, "script")?.value ?? ""),
                                   grid: W(node, "grid")?.value, overlap: Number(W(node, "overlap")?.value) || 0 }),
        });
        r = await res.json();
    } catch { r = { error: "could not ask the server" }; }
    if (ui.asking !== sig) return;
    if (ui.plan?.film_id !== r.film_id) ui.run = null;
    ui.plan = r.error ? null : r;
    ui.error = r.error || "";
    draw(node);
}

function editLine(node, lineNo, text) {
    const w = W(node, "script");
    const lines = String(w.value ?? "").split("\n");
    if (text === null) lines.splice(lineNo, 1); else lines[lineNo] = text;
    w.value = lines.join("\n");
    w.callback?.(w.value);
    node.setDirtyCanvas(true, true);
}

function setScene(node, n) {
    const w = W(node, "scene");
    if (!w) return;
    w.value = n;
    w.callback?.(n);
    node.setDirtyCanvas(true, true);
    draw(node);
}

function filmForReview(node) {
    if (scriptWired(node)) return null;
    try {
        const film = JSON.parse(W(node, "script").value);
        return film?.schema === "luna.shotlist/v1" && Array.isArray(film.scenes) && film.scenes.length
            && /^[a-f0-9]{32}$/.test(film.film_id) ? film : null;
    } catch { return null; }
}

async function post(path, body) {
    const response = await api.fetchApi(path, {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body)});
    if (!response.ok) {
        const reason = await response.text();
        let detail;
        try { detail = JSON.parse(reason).error; } catch { /* Plain server error. */ }
        throw Error(detail || reason || response.statusText);
    }
    return response;
}

function openReview(node) {
    const film = filmForReview(node);
    if (!film) return;
    const script = W(node, "script").value;
    function checkFilm() {
        if (W(node, "script").value !== script || scriptWired(node)) {
            throw Error("The film changed. Reopen Review takes.");
        }
    }
    async function promptNode() {
        checkFilm();
        const {output} = await app.graphToPrompt();
        const matches = Object.entries(output).filter(([,n]) => [NODE, FILM].includes(n.class_type) && n.inputs?.script === script);
        const id = matches.find(([k]) => k === String(node.id))?.[0] ??
            (matches.length === 1 ? matches[0][0] : null);
        if (!id) throw Error("This ShotList could not be identified in the active workflow.");
        return {workflow_prompt: output, unique_id: id};
    }
    async function requestTakes(scene, action, take_id, identity) {
        identity ??= await promptNode();
        const r = await post("/lunasave/shot-list/takes", {script, scene, action, take_id, ...identity});
        const data = await r.json();
        if (data.error) throw Error(data.error);
        return data;
    }
    reviewFilm({
        film, selected: Number(W(node, "scene").value), onScene: n => setScene(node, n),
        list: n => requestTakes(n, "list"),
        listFilm: async () => {
            const identity = await promptNode();
            const rows = [];
            for (let scene = 1; scene <= film.scenes.length; scene++) {
                rows.push(await requestTakes(scene, "list", undefined, identity));
            }
            checkFilm();
            return rows;
        },
        select: (n, id) => requestTakes(n, "select", id),
        previewUrl: id => api.apiURL("/lunasave/shot-list/take-preview/" + film.film_id + "/" + encodeURIComponent(id)),
        subscribe: cb => {
            api.addEventListener("execution_success", cb);
            return () => api.removeEventListener("execution_success", cb);
        },
        queue: async (mode, n) => {
            await promptNode();
            if (app.processingQueue) throw Error("ComfyUI is submitting another prompt. Try again when it finishes.");
            const make = W(node, "make");
            make.value = mode; make.callback?.(mode);
            setScene(node, n);
            if (await app.queuePrompt(0, 1) === false) throw Error("Submission failed. Check ComfyUI's queue and node errors.");
        },
        stop: async () => {
            const {unique_id} = await promptNode();
            const response = await api.fetchApi("/queue");
            if (!response.ok) throw Error("Could not read the ComfyUI queue.");
            const state = await response.json();
            const pending = filmJobIds(state.queue_pending, unique_id, film.film_id);
            const running = filmJobIds(state.queue_running, unique_id, film.film_id);
            if (!pending.length && !running.length) return "This film has no queued or running prompt.";
            if (pending.length) await post("/queue", {delete: pending});
            // A pending prompt can become active between the read and the deletion.
            for (const id of [...running, ...pending]) await post("/interrupt", {prompt_id: id});
            return "Stop requested for this film's prompts.";
        },
    });
}

function draw(node) {
    const ui = node._lunaSL;
    if (!ui) return;
    const plan = ui.plan, wired = scriptWired(node);
    const cur = Number(W(node, "scene")?.value) || 1;
    const film = plan?.film_frames != null;
    const overlap = W(node, "overlap");
    if (overlap) overlap.hidden = film;
    ui.soundColumn.style.display = film ? "" : "none";
    ui.soundHeading.style.display = film ? "" : "none";
    const editable = !!plan && !wired && plan.scenes.every((s) => s.line != null);
    ui.body.replaceChildren();
    ui.progress.textContent = ui.run?.label || `Selected scene ${cur} of ${plan?.scenes.length || "…"}`;
    for (const s of plan?.scenes || []) {
        const tr = document.createElement("tr");
        if (s.scene === cur) tr.className = "cur";
        if (ui.run?.active && s.scene === ui.run.scene) tr.classList.add("running");
        const td = (cls, text) => { const c = document.createElement("td"); if (cls) c.className = cls; if (text != null) c.textContent = text; tr.appendChild(c); return c; };
        const n = td("n", String(s.scene));
        n.title = "Make this the scene the next run makes";
        n.onclick = () => setScene(node, s.scene);
        const field = (value, ph, cls, onSet) => {
            const c = td(), i = document.createElement("input");
            i.value = value;
            i.placeholder = ph;
            if (cls) i.className = cls;
            i.readOnly = !editable;
            i.onchange = () => onSet(i.value);
            i.addEventListener("keydown", (e) => { if (e.key === "Enter") i.blur(); e.stopPropagation(); });
            c.appendChild(i);
            return i;
        };
        // What the line says now, so one cell's edit keeps the other two as written.
        const raw = () => {
            const line = String(W(node, "script")?.value ?? "").split("\n")[s.line] ?? "";
            const [a = "", b = "", ...p] = line.split("|");
            return { start: a.split("#")[0].trim(), length: b.split("#")[0].trim(), prompt: p.join("|").trim() };
        };
        const st = field(s.auto_start ? "" : clock(s.start), clock(s.start), s.auto_start ? "auto" : "",
                         (v) => { const r = raw(); editLine(node, s.line, sceneLine(v, r.length, r.prompt)); });
        st.title = s.auto_start ? `Follows scene ${s.scene - 1}${s.overlap ? `, sharing ${s.overlap} frames` : ""}. Type a time to pin it.` : "Song time this scene starts. Clear it to follow the scene before.";
        td("dim", clock(s.start + s.seconds));
        const length = film ? `${s.chain.visible_end - s.chain.visible_start}f` : s.unit === "frames" ? `${s.asked}f` : (s.asked / plan.fps).toFixed(2);
        const ln = field(length, "", "",
                         (v) => { const r = raw(); editLine(node, s.line, sceneLine(r.start, v, r.prompt)); });
        ln.title = film ? "Frames kept in the finished film" : "Seconds (5.17) or frames (124f)";
        td("dim", `${s.frames}f · ${s.seconds.toFixed(2)}s`).title = s.frames !== s.asked ? `asked ${s.asked} frames, the grid gives ${s.frames}` : "";
        td("dim", film || s.overlap ? String(s.overlap) : "");
        if (film) {
            const cell = td(), button = document.createElement("button");
            button.className = "luna-sl-edit";
            button.textContent = s.chain.sound;
            button.title = "Edit this scene's sound source";
            button.disabled = wired;
            button.onclick = () => { setScene(node, s.scene); ui.edit.click(); };
            cell.appendChild(button);
        }
        field(s.prompt, "prompt", "", (v) => { const r = raw(); editLine(node, s.line, sceneLine(r.start, r.length, v)); }).title = s.prompt;
        const x = td("x", editable ? "✕" : "");
        if (editable) { x.title = "Remove this scene"; x.onclick = () => editLine(node, s.line, null); }
        ui.body.appendChild(tr);
    }
    ui.add.hidden = !(editable || (!wired && !plan));
    ui.edit.disabled = wired;
    ui.root.querySelector("th:nth-child(4)").textContent = film ? "kept" : "length";
    ui.root.querySelector("th:nth-child(5)").textContent = film ? "render" : "grid";
    ui.review.hidden = !plan || !filmForReview(node);
    ui.edit.textContent = plan?.film_frames != null ? "Edit film" : "New / import film";
    const st = ui.status;
    st.className = "luna-sl-st" + (ui.error ? " err" : "");
    if (ui.error) st.textContent = `The script: ${ui.error}.`;
    else if (plan) {
        const total = plan.scenes.length, s = plan.scenes[cur - 1];
        st.textContent = `${total} scene${total === 1 ? "" : "s"} at ${plan.fps} fps, song ${clock(Math.min(...plan.scenes.map((x) => x.start)))}–${clock(plan.end)}. `
            + (W(node, "make")?.value === "Whole script" ? `Queue: all ${total} scenes from row 1.`
                : W(node, "make")?.value === "Join only" ? "Join the selected takes."
                : W(node, "make")?.value === "Resume" ? "Resume the sequence from the first incomplete scene."
                : W(node, "make")?.value === "From this scene on" ? `Queue: scenes ${cur}–${total}.`
                : s ? `This run: scene ${cur}, ${clock(s.start)}–${clock(s.start + s.seconds)}, ${s.frames} frames.`
                 : `Scene ${cur} is past the end — the run will stop.`)
            + (wired ? " The script comes from a wire: shown as written here, edit it at its source." : "")
            + (plan.film_frames != null && !wired && ui.review.hidden && hasTakeRoute(node)
                ? " Save scenes in Edit film to enable take review." : "")
            + (plan.film_frames != null ? ` Film: ${plan.film_frames} visible frames.` :
                !editable && !wired ? " A JSON script: edit the text above." : "");
    } else st.textContent = "";
    fit(node);
}

// Arithmetic height (rows x row height), never measured from the layout.
const rowsShown = (node) => Math.max(1, Math.min(MAX_ROWS, node._lunaSL?.plan?.scenes?.length || 1));
const tableHeight = (node) => HEAD_H + rowsShown(node) * ROW_H + 24 + FOOT_H;
function fit(node) {
    const want = node.computeSize()[1];
    if (node.size[1] < want) node.setSize([node.size[0], want]);
    node.setDirtyCanvas(true, true);
}

function buildTable(node) {
    injectCSS();
    const root = document.createElement("div");
    root.className = "luna-sl";
    root.innerHTML = `<div class="luna-sl-tb"><table><colgroup><col style="width:28px"><col style="width:70px"><col style="width:62px"><col style="width:56px"><col style="width:84px"><col style="width:30px"><col class="sound-col" style="width:75px"><col><col style="width:22px"></colgroup>
        <thead><tr><th>#</th><th>start</th><th>end</th><th>length</th><th>grid</th><th title="frames shared with the scene before">ovl</th><th class="sound-head">sound</th><th>prompt</th><th></th></tr></thead><tbody></tbody></table></div>
        <div class="luna-sl-ft"><span class="luna-sl-add" title="Add a scene after the last one">+ scene</span><span class="luna-sl-st"></span></div>`;
    for (const ev of ["pointerdown", "mousedown", "touchstart"]) root.addEventListener(ev, (e) => e.stopPropagation());
    root.querySelector(".luna-sl-tb").addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
    const ui = { root, body: root.querySelector("tbody"), add: root.querySelector(".luna-sl-add"),
                 soundColumn: root.querySelector(".sound-col"), soundHeading: root.querySelector(".sound-head"),
                 status: root.querySelector(".luna-sl-st"), plan: null, error: "", seen: null, asking: null, timer: 0 };
    ui.add.onclick = () => {
        const w = W(node, "script");
        const text = String(w.value ?? "").replace(/\s+$/, "");
        w.value = `${text}${text ? "\n" : ""}${sceneLine("", "124f", "")}\n`;
        w.callback?.(w.value);
        node.setDirtyCanvas(true, true);
    };
    ui.edit = document.createElement("button");
    ui.edit.className = "luna-sl-edit";
    ui.edit.textContent = "New / import film";
    ui.add.after(ui.edit);
    ui.review = document.createElement("button");
    ui.review.className = "luna-sl-edit";
    ui.review.textContent = "Review takes";
    ui.review.hidden = true;
    ui.review.onclick = () => openReview(node);
    ui.edit.after(ui.review);
    ui.edit.onclick = () => editFilm({
        node, script: String(W(node, "script").value), selected: Number(W(node, "scene").value),
        validate: async script => {
            const response = await api.fetchApi("/lunasave/shot-list", {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({script, grid: W(node, "grid").value}),
            });
            const result = await response.json();
            if (!response.ok || result.error) throw Error(result.error || "Could not validate scenes");
        },
        save: (script, scene) => {
            const w = W(node, "script");
            w.value = script;
            w.callback?.(script);
            setScene(node, scene);
            refresh(node);
        },
    });
    node._lunaSL = ui;
    ui.progress = document.createElement("div");
    ui.progress.className = "luna-sl-progress";
    ui.progress.setAttribute("role", "status");
    root.prepend(ui.progress);
    ui.listeners = [];
    const listen = (event, fn) => {
        api.addEventListener(event, fn);
        ui.listeners.push([event, fn]);
    };
    listen("executed", ({detail}) => {
        const row = detail.output?.luna_scene_progress?.[0];
        if (!row || String(detail.display_node ?? detail.node) !== String(node.id) ||
            (row.film_id ?? null) !== (ui.plan?.film_id ?? null)) return;
        const action = row.reuse ? "Using selected take" : "Rendering";
        ui.run = {...row, prompt: detail.prompt_id, active: true,
                  label: `${action} · scene ${row.scene} of ${row.total}`};
        draw(node);
    });
    for (const [event, phase] of [["execution_success", "Finished"], ["execution_error", "Failed"],
                                  ["execution_interrupted", "Stopped"]]) {
        listen(event, ({detail}) => {
            const run = ui.run;
            if (!run?.active || run.prompt !== detail.prompt_id) return;
            run.active = false;
            const end = run.whole && run.scene === run.total;
            const label = phase === "Finished" && run.whole && !end ? "Completed" : phase;
            run.label = phase === "Finished" && end ? `Finished · ${run.total} of ${run.total}`
                : `${label} · scene ${run.scene} of ${run.total}`;
            draw(node);
        });
    }
    const widget = node.addDOMWidget("luna_sl_table", "table", root, {
        serialize: false, hideOnZoom: false, getHeight: () => tableHeight(node),
    });
    widget.serialize = false;
    widget.computeSize = (width) => [width, tableHeight(node)];
    keepNodeWidth(widget);   // the side panel must not shrink the table (luna_widget_width.mjs)
}

// The value a wired output carries for the scene picked now, or null when not known
// yet; undefined for an output this does not cover.
function valueOf(node, out) {
    const ui = node._lunaSL;
    if (!["seconds", "song_start", "frames", "scene", "scenes", "overlap", "scene_row"].includes(out)) return undefined;
    if (!ui?.plan || scriptWired(node)) return null;
    const n = ui.run?.active ? ui.run.scene : Number(W(node, "scene")?.value) || 1;
    const s = ui.plan.scenes[n - 1];
    if (out === "scenes") return ui.plan.scenes.length;
    if (!s) return null;
    if (out === "scene_row") return s.chain || null;
    return { seconds: s.seconds, song_start: s.start, frames: s.frames, scene: n, overlap: s.overlap }[out];
}

function watch(node) {
    const ui = node._lunaSL;
    if (!ui) return;
    const sig = signature(node) + (scriptWired(node) ? "|w" : "");
    if (sig === ui.seen) return;
    const onlyScene = ui.seen && ui.seen.split("\u0001").slice(0, 3).join() === sig.split("\u0001").slice(0, 3).join()
        && ui.seen.endsWith("|w") === sig.endsWith("|w");
    ui.seen = sig;
    if (onlyScene) { draw(node); return; }   // the scene moved: no need to ask the server
    clearTimeout(ui.timer);
    ui.timer = setTimeout(() => refresh(node), 250);
}

app.registerExtension({
    name: "LunaMinimaxH3.ShotList",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (![NODE, FILM].includes(nodeData?.name)) return;
        if (nodeData.name === FILM) outputMenu(nodeType.prototype, nodeData, 8);
        const P = nodeType.prototype;

        const onCreated = P.onNodeCreated;
        P.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            buildTable(this);
            this.lunaValueOf = (out) => valueOf(this, out);
            this.lunaSceneStatus = () => this._lunaSL.run?.label || "";
            this.setSize([Math.max(this.size[0], 560), Math.max(this.size[1], this.computeSize()[1])]);
            return r;
        };

        const onDraw = P.onDrawForeground;
        P.onDrawForeground = function () {
            const r = onDraw?.apply(this, arguments);
            watch(this);
            return r;
        };

        const onRemoved = P.onRemoved;
        P.onRemoved = function () {
            clearTimeout(this._lunaSL?.timer);
            for (const [event, fn] of this._lunaSL?.listeners || []) api.removeEventListener(event, fn);
            return onRemoved?.apply(this, arguments);
        };
    },
});
