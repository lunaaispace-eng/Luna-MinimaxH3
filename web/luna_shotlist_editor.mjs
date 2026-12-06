// Edit a working copy. The script widget remains the sole persisted scene list.
const SCHEMA = "luna.shotlist/v1";
const roles = ["reference", "opening", "ending", "guide", "master", "vocals"];

function element(tag, text) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    return el;
}

function control(tag, value, change, choices) {
    const input = element(tag);
    for (const choice of choices || []) input.add(new Option(choice, choice));
    input.value = value ?? "";
    input.addEventListener(tag === "select" ? "change" : "input", () => change(input.value));
    return input;
}

function field(parent, title, input) {
    const label = element("label", title);
    label.append(input);
    parent.append(label);
    return input;
}

function button(parent, title, action) {
    const b = element("button", title);
    b.type = "button";
    b.onclick = action;
    parent.append(b);
    return b;
}

function frameField(parent, title, target, key, minimum) {
    const input = element("input");
    input.type = "number";
    input.min = String(minimum);
    input.step = "1";
    input.placeholder = key === "keep_frames" ? "Use full visible range" : "0";
    input.value = target[key] ?? "";
    input.oninput = () => {
        if (input.value === "" && !input.validity.badInput) delete target[key];
        else target[key] = input.valueAsNumber;
    };
    field(parent, title, input);
}

function newRow() {
    return {scene_id: crypto.randomUUID(), frames: 124, overlap: 0, mode: "reference",
        sound: "native", direction: "", prompt: "", assets: []};
}

// Keep full-width sampler seeds exact across editing and workflow saves.
export function parseFilm(text) {
    return JSON.parse(text, (key, value, context) =>
        key === "seed" && typeof value === "number" && !Number.isSafeInteger(value) &&
        /^\d+$/.test(context?.source) ? BigInt(context.source) : value);
}

export function serializeFilm(film) {
    return JSON.stringify(film, (_key, value) =>
        typeof value === "bigint" ? JSON.rawJSON(value.toString()) : value, 2);
}

function chainTargets(node) {
    const socket = node.outputs?.find(s => s.name === "chain");
    const graph = node.graph;
    return (socket?.links || []).flatMap(id => {
        const link = graph?.getLink?.(id) ?? graph?.links?.[id];
        const target = graph?.getNodeById(link?.target_id);
        return target ? [{node: target, input: target.inputs?.[link.target_slot]?.name}] : [];
    });
}

export function hasTakeRoute(node) {
    const targets = chainTargets(node).filter(t => t.input === "chain");
    return ["Luna-H3-ChainRemember", "Luna-H3-ChainJoin"].every(type =>
        targets.filter(t => t.node.type === type).length === 1);
}

export function identifyFilmForSave(film, node) {
    if (film.film_id == null && hasTakeRoute(node)) film.film_id = crypto.randomUUID().replaceAll("-", "");
}

function catalogFor(node) {
    for (const {node: loader} of chainTargets(node)) {
        if (typeof loader?.lunaAssetCatalog === "function") {
            const catalog = loader.lunaAssetCatalog();
            if (Array.isArray(catalog)) return catalog;
        }
    }
    return [];
}

export function editFilm({node, script, selected, validate, save}) {
    let source;
    try { source = parseFilm(script); } catch { /* plain-text script */ }
    let film = source?.schema === SCHEMA ? source :
        {schema: SCHEMA, story: "", video_type: "", scenes: [newRow()]};
    let index = Math.max(0, Math.min(selected - 1, film.scenes.length - 1));
    const catalog = catalogFor(node);
    const dialog = element("dialog");
    dialog.className = "luna-shotlist-dialog";
    dialog.ariaLabel = "Standalone film";
    const title = element("h2", "Standalone film");
    const body = element("div");
    const error = element("p");
    error.setAttribute("role", "alert");
    const footer = element("footer");
    dialog.append(title, body, error, footer);
    const picker = element("input");
    picker.type = "file";
    picker.accept = ".json,application/json";
    picker.hidden = true;
    dialog.append(picker);
    picker.onchange = async () => {
        try {
            const value = parseFilm(await picker.files[0].text());
            if (value?.schema !== SCHEMA) throw Error("Choose a luna.shotlist/v1 film.");
            await validate(serializeFilm(value));
            film = value; index = 0; draw(); error.textContent = "";
        } catch (e) { error.textContent = e.message; }
        picker.value = "";
    };
    button(footer, "Import film JSON", () => picker.click());
    button(footer, "Cancel", () => dialog.close());
    const apply = button(footer, "Save scenes", async () => {
        apply.disabled = true;
        try {
            const invalid = dialog.querySelector("input:invalid");
            if (invalid) { invalid.reportValidity(); return; }
            identifyFilmForSave(film, node);
            const snapshot = serializeFilm(film);
            await validate(snapshot);
            if (snapshot !== serializeFilm(film)) throw Error("Scenes changed. Save again.");
            save(snapshot, index + 1);
            dialog.close();
        } catch (e) { error.textContent = e.message; }
        finally { apply.disabled = false; }
    });

    function draw() {
        body.replaceChildren();
        const row = film.scenes[index];
        const meta = element("div"); meta.className = "sl-meta"; body.append(meta);
        field(meta, "Video type", control("input", film.video_type, v => film.video_type = v));
        field(meta, "Master start (absolute frame)", control("input", film.master_start_frame ?? 0,
            v => film.master_start_frame = Number(v)));
        frameField(meta, "Film audio fade-out (frames)", film, "audio_fade_frames", 0);
        field(body, "Story", control("textarea", film.story, v => film.story = v));
        const nav = element("nav"); body.append(nav);
        const scenes = element("select");
        film.scenes.forEach((s, i) => scenes.add(new Option("Scene " + (i + 1) + " · " +
            (s.direction?.split("\n")[0]?.slice(0, 40) || s.scene_id), String(i))));
        scenes.value = String(index);
        scenes.onchange = () => { index = Number(scenes.value); draw(); };
        field(nav, "Selected scene", scenes);
        button(nav, "Add scene", () => { film.scenes.push(newRow()); index = film.scenes.length - 1; draw(); });
        const move = delta => {
            const other = index + delta;
            [film.scenes[index], film.scenes[other]] = [film.scenes[other], film.scenes[index]];
            index = other; draw();
        };
        button(nav, "Move up", () => move(-1)).disabled = index === 0;
        button(nav, "Move down", () => move(1)).disabled = index === film.scenes.length - 1;
        button(nav, "Remove scene", () => {
            film.scenes.splice(index, 1); index = Math.max(0, index - 1); draw();
        }).disabled = film.scenes.length === 1;
        const settings = element("div"); settings.className = "sl-meta"; body.append(settings);
        field(settings, "Render frames", control("input", row.frames, v => row.frames = Number(v)));
        frameField(settings, "Visible frames to keep", row, "keep_frames", 1);
        field(settings, "Carry frames · 0 = fresh", control("select", row.overlap ?? 0,
            v => row.overlap = Number(v), ["0", "22", "39", "90", "141", "192"]));
        field(settings, "H3 input", control("select", row.mode, v => row.mode = v,
            ["text", "image", "reference", "source_clip"]));
        field(settings, "Sound", control("select", row.sound, v => row.sound = v, ["native", "external", "silent"]));
        const seed = field(settings, "Seed (optional)", control("input", row.seed, v => {
            if (v.trim() === "") delete row.seed;
            else row.seed = /^\d+$/.test(v) ? BigInt(v) : v;
        }));
        seed.pattern = "[0-9]+";
        seed.placeholder = "Blank for a new seed on rerender";
        seed.title = "An entered seed stays fixed on every take.";
        field(body, "Scene direction", control("textarea", row.direction, v => row.direction = v));
        field(body, "Scene prompt", control("textarea", row.prompt, v => row.prompt = v));
        const assets = element("fieldset"); assets.append(element("legend", "Assigned assets · in render order")); body.append(assets);
        function assetLine(a) {
            const line = element("div"); line.className = "sl-asset"; assets.append(line);
            const ids = catalog.map(item => item.asset_id);
            const idControl = ids.length ? element("select") : element("input");
            if (ids.length) {
                for (const item of catalog) {
                    const functionName = item.image_function === item.name ? "" : item.image_function;
                    idControl.add(new Option([item.alias, item.name, functionName].filter(Boolean).join(" · ") || item.asset_id, item.asset_id));
                }
                if (!ids.includes(a.asset_id)) idControl.add(new Option(a.asset_id || "Choose an asset", a.asset_id));
            }
            idControl.value = a.asset_id;
            idControl.oninput = () => a.asset_id = idControl.value;
            idControl.onchange = idControl.oninput;
            field(line, ids.length ? "Library asset" : "Library asset ID", idControl);
            field(line, "Role", control("select", a.role, v => {
                a.role = v; if (v === "guide") a.visible_frame ??= 0; else delete a.visible_frame;
                draw();
            }, roles));
            field(line, "Purpose", control("input", a.purpose, v => {
                if (v) a.purpose = v; else delete a.purpose;
            }));
            if (a.role === "guide") field(line, "Visible frame", control("input", a.visible_frame,
                v => a.visible_frame = Number(v)));
            const pos = row.assets.indexOf(a);
            button(line, "Move earlier", () => {
                [row.assets[pos - 1], row.assets[pos]] = [a, row.assets[pos - 1]];
                draw();
            }).disabled = pos === 0;
            button(line, "Remove", () => { row.assets.splice(row.assets.indexOf(a), 1); draw(); });
            const share = element("details"); share.append(element("summary", "Also use in scenes")); line.append(share);
            const targets = film.scenes.filter(s => s !== row);
            const boxes = targets.map(s => {
                const box = element("input"); box.type = "checkbox";
                field(share, String(film.scenes.indexOf(s) + 1), box); return box;
            });
            button(share, "Select all", () => boxes.forEach(b => b.checked = true));
            button(share, "Apply", () => {
                targets.forEach((s, i) => {
                    if (boxes[i].checked && !s.assets.some(b => b.asset_id === a.asset_id && b.role === a.role &&
                        b.visible_frame === a.visible_frame && b.purpose === a.purpose)) s.assets.push({...a});
                });
                share.open = false;
            });
        }
        row.assets.forEach(assetLine);
        button(assets, "Add asset", () => { row.assets.push({asset_id: "", role: "reference"}); draw(); });
    }
    draw();
    dialog.addEventListener("close", () => dialog.remove(), {once: true});
    document.body.append(dialog);
    dialog.showModal();
}

// Native Comfy queue entries carry the executed graph in tuple slot 2.
// Match the actual film and ShotList node before stopping any prompt.
export function filmJobIds(entries, nodeId, filmId) {
    if (!/^[a-f0-9]{32}$/.test(filmId)) return [];
    return entries.flatMap(entry => {
        const node = entry[2]?.[nodeId];
        if (!entry[1] || !["Luna-H3-ShotList", "Luna-H3-ShotListV2"].includes(node?.class_type)) return [];
        try {
            const script = JSON.parse(node.inputs.script);
            return script?.schema === SCHEMA && script.film_id === filmId ? [entry[1]] : [];
        } catch { return []; }
    });
}

export function filmReadiness(results) {
    const rows = results.map(({takes, selected}, i) => {
        const index = takes.findIndex(t => t.id === selected);
        const take = takes[index];
        const label = take ? "Take " + (takes.length - index) : "No selected take";
        const reason = take?.stale ? (take.reason || "").replace("Take " + take.id + ": ", "") : "";
        return {scene: i + 1, ready: Boolean(take && !take.stale),
            text: label + (take ? (take.stale ? " · stale" : " · ready") : "") + (reason ? " · " + reason : "")};
    });
    const resumeScene = rows.find(row => !row.ready)?.scene ?? null;
    return {rows, resumeScene};
}

export function reviewFilm({film, selected, list, listFilm, select, queue, stop, previewUrl, subscribe, onScene}) {
    const dialog = element("dialog");
    dialog.className = "luna-shotlist-dialog luna-takes-dialog";
    dialog.ariaLabel = "Review takes";
    const title = element("h2", "Review takes");
    const toolbar = element("nav");
    const scenes = element("select");
    film.scenes.forEach((s, i) => scenes.add(new Option(
        "Scene " + (i + 1) + " · " + (s.direction?.split("\n")[0]?.slice(0, 40) || s.scene_id), String(i + 1))));
    scenes.value = String(Math.max(1, Math.min(Number(selected) || 1, film.scenes.length)));
    field(toolbar, "Scene", scenes);
    const listBox = element("div");
    const takes = field(listBox, "Saved takes", element("select"));
    const note = element("p");
    const video = element("video");
    video.controls = true;
    video.playsInline = true;
    video.preload = "metadata";
    const message = element("p");
    message.setAttribute("role", "status");
    const actions = element("footer");
    const readiness = element("section");
    readiness.setAttribute("aria-label", "Film readiness");
    readiness.hidden = true;
    dialog.append(title, toolbar, readiness, listBox, note, video, message, actions);

    let data = {takes: [], selected: null};
    let busy = false;
    let loaded = false;
    let refreshPending = false;
    const scene = () => Number(scenes.value);
    const active = () => data.takes.find(t => t.id === takes.value);
    function showActive() {
        const take = active();
        let explanation = "No saved take for this scene.";
        if (take) {
            const seed = take.render_seed == null ? "" : "Render seed " + String(take.render_seed);
            const reason = take.stale ? (take.reason || "This take needs a new render.") : "";
            explanation = [seed, reason].filter(Boolean).join(" · ");
            const url = previewUrl(take.id);
            if (video.getAttribute("src") !== url) video.setAttribute("src", url);
        } else if (video.hasAttribute("src")) {
            video.pause(); video.removeAttribute("src"); video.load();
        }
        note.textContent = explanation;
        note.hidden = !loaded || !explanation;
        video.hidden = !take;
        takes.disabled = busy || !take;
        render.textContent = data.takes.length ? "Rerender this scene" : "Render this scene";
        accept.disabled = busy || !take || take.stale || take.selected_by === "user";
        next.disabled = busy || !take || take.stale || scene() === film.scenes.length;
    }
    function display(result, preferred) {
        data = result;
        takes.replaceChildren();
        const showId = data.takes.some(t => t.id === preferred) ? preferred : data.selected;
        for (const take of data.takes) {
            const when = take.created_at ? new Date(take.created_at).toLocaleString() + " · " : "";
            const state = take.selected_by === "user" ? "Selected by you" :
                take.selected_by === "automatic" ? "Auto-selected" : take.selected ? "Selected" : "Candidate";
            takes.add(new Option(when + take.id + " · " + state + (take.stale ? " · Stale" : ""), take.id));
        }
        if (showId) takes.value = showId;
        showActive();
    }
    async function refresh() {
        if (busy) { refreshPending = true; return; }
        await act(async () => {
            const result = await list(scene());
            loaded = true;
            display(result, takes.value);
            if (!readiness.hidden) await checkReadiness();
        });
    }
    async function checkReadiness() {
        readiness.hidden = false;
        readiness.textContent = "Checking saved selections…";
        let results;
        try { results = await listFilm(); }
        catch (error) { readiness.hidden = true; throw error; }
        const {rows, resumeScene} = filmReadiness(results);
        const summary = element("strong", resumeScene === null ? "Ready to join all selected takes."
            : "Resume starts at scene " + resumeScene + ". Join needs a current take for every scene.");
        const items = element("ul");
        for (const row of rows) items.append(element("li", "Scene " + row.scene + " · " + row.text));
        readiness.replaceChildren(summary, items);
        return resumeScene === null;
    }
    async function act(action) {
        if (busy) return;
        busy = true;
        for (const b of [...actions.children, check, reload, scenes]) b.disabled = true;
        showActive();
        try { await action(); }
        catch (e) { message.textContent = e.message || String(e); message.setAttribute("role", "alert"); }
        finally {
            busy = false;
            for (const b of [...actions.children, check, reload, scenes]) b.disabled = false;
            showActive();
            if (refreshPending && dialog.open) { refreshPending = false; void refresh(); }
        }
    }
    function status(text) {
        message.setAttribute("role", "status"); message.textContent = text;
    }
    function run(mode, row = scene()) {
        return queue(mode, row).then(() => status(mode === "This scene" ? "Queued scene " + row + "." : "Queued · " + mode + "."));
    }
    const reload = button(toolbar, "Refresh takes", () => { status(""); void refresh(); });
    const check = button(toolbar, "Check film", () => act(async () => { status(""); await checkReadiness(); }));
    takes.onchange = showActive;
    video.addEventListener("error", () => {
        if (video.hasAttribute("src")) { message.setAttribute("role", "alert"); message.textContent = "The preview could not be played."; }
    });
    scenes.onchange = () => {
        loaded = false; display({takes:[], selected:null});
        onScene(scene()); status(""); void refresh();
    };
    const accept = button(actions, "Select take", () => act(async () => {
        const id = active().id;
        display(await select(scene(), id), id); status("Take selected.");
        if (!readiness.hidden) await checkReadiness();
    }));
    const next = button(actions, "Accept and continue", () => act(async () => {
        const id = active().id;
        display(await select(scene(), id), id);
        const row = scene() + 1;
        await run("This scene", row);
        scenes.value = String(row);
        loaded = false;
        display({takes:[], selected:null});
        refreshPending = true;
    }));
    const render = button(actions, "Render this scene", () => act(() => run("This scene")));
    button(actions, "From this scene on", () => act(() => run("From this scene on")));
    button(actions, "Resume", () => act(() => run("Resume")));
    button(actions, "Join only", () => act(async () => {
        status("");
        if (await checkReadiness()) await run("Join only");
    }));
    button(actions, "Stop film run", () => act(async () => { status(await stop()); }));
    button(actions, "Close", () => dialog.close());
    document.body.append(dialog);
    dialog.showModal();
    const unsubscribe = subscribe(() => { if (dialog.open) void refresh(); });
    dialog.addEventListener("close", () => {
        unsubscribe(); video.pause(); video.removeAttribute("src"); video.load(); dialog.remove();
    }, {once: true});
    void refresh();
}

