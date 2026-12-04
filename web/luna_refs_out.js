// Luna-H3-RefsOut — dims the sockets of a category that is switched off.
//
// The five switches, shown as ref_image, ref_video, ref_video_audio, ref_audio and audio
// (real names pictures, clips, clip_sound, sounds, song), decide what the node delivers. A switched-off category delivers nothing, so its output sockets
// are drawn dimmed (muted dot, muted "off" label) and come back when the switch
// goes on. Only the drawing changes; links and slots are never touched.
// A sixth switch, `vocals` (the last widget, off by default), chooses what song_lock carries: the full
// mix, or the vocal stem. It dims nothing; it only gets a readable label.
//
// Output slots (fixed by the node): 0-8 ref_image_N, 9-11 ref_video_N,
// 12-14 ref_video_audio_N, 15-17 ref_audio_N, 18 asset_brief, 19 audio, 20 refs, 21 song_lock.
// refs (20) carries every category, filtered by the switches inside it, so no switch dims it.
// The song switch dims 19 and 21: with no song there is no song lock either.
//
// A node saved before song_lock has 21 outputs and 5 switch values. ComfyUI's frontend (1.59.6, read in
// LGraphNode.configure) copies the saved outputs index by index onto the node's own, so slot 21 made at
// creation stays and no wire moves; ensureSongLock below only guards that, and appends it when missing.

import { app } from "../../scripts/app.js";
import { LUNA } from "./luna_theme.mjs";

const NODE = "Luna-H3-RefsOut";
const COMPACT = "Luna-H3-RefsOutV2";
import { outputMenu } from "./luna_film_ports.mjs";

// switch -> the output slots it governs
const CATEGORIES = {
    pictures: [0, 1, 2, 3, 4, 5, 6, 7, 8],
    clips: [9, 10, 11, 12, 13, 14],
    clip_sound: [12, 13, 14],
    sounds: [15, 16, 17],
    song: [19, 21],
};

// Slot 21 of the node, appended after refs so no saved link moves.
const SONG_LOCK = { slot: 21, name: "song_lock", type: "AUDIO" };

// A switch reads like the sockets it governs. Display only: saved values and wires go by the
// real name, so old workflows keep working.
const SWITCH_LABELS = {
    pictures: "ref_image",
    clips: "ref_video",
    clip_sound: "ref_video_audio",
    sounds: "ref_audio",
    song: "audio",
    vocals: "Use vocal stem for H3",
};

const OFF_MARK = " (off)";
const widgetValue = (node, name) => node.widgets?.find((w) => w.name === name)?.value;

function labelSwitches(node) {
    for (const [name, label] of Object.entries(SWITCH_LABELS)) {
        const widget = node.widgets?.find((w) => w.name === name);
        if (widget) widget.label = label;
        const input = node.inputs?.find((i) => i.name === name);
        if (input) input.label = label;
    }
}

// A node configured from a form without song_lock gets the slot appended, never moved or removed.
function ensureSongLock(node) {
    // Only the form with 21 outputs (refs last) is completed; any other length is left as it is.
    if (node.type !== COMPACT && node.outputs?.length === SONG_LOCK.slot) node.addOutput(SONG_LOCK.name, SONG_LOCK.type);
}

// A switch that cannot be read counts as on: never dim by mistake.
const isOn = (node, name) => widgetValue(node, name) !== false;

function dim(slot, off) {
    if (!slot) return;
    // The slot is saved with the workflow, label and colours included, so a dimmed slot
    // can come back from a file without the remembered originals: recognise it by its mark.
    const marked = typeof slot.label === "string" && slot.label.endsWith(OFF_MARK);
    if (marked && !slot._lunaDim) {
        slot._lunaDim = { color_on: undefined, color_off: undefined, label: undefined };
    }
    if (off) {
        if (!slot._lunaDim) {
            slot._lunaDim = { color_on: slot.color_on, color_off: slot.color_off, label: slot.label };
        }
        slot.color_on = LUNA.border;
        slot.color_off = LUNA.border;
        slot.label = `${slot._lunaDim.label ?? slot.name}${OFF_MARK}`;
    } else if (slot._lunaDim) {
        const was = slot._lunaDim;
        for (const key of ["color_on", "color_off", "label"]) {
            if (was[key] === undefined) delete slot[key]; else slot[key] = was[key];
        }
        delete slot._lunaDim;
    }
}

function refresh(node) {
    try {
        if (node.type === COMPACT) {
            const labels = {pictures: "Reference images", clips: "Reference clips", clip_sound: "Clip soundtracks",
                sounds: "Reference audio", song: "Use song", vocals: "Use vocal stem for H3"};
            const slotLabels = {audio: "full mix", song_lock: "H3 audio lock"};
            for (const w of node.widgets || []) if (labels[w.name]) w.label = labels[w.name];
            for (const o of node.outputs || []) {
                if (slotLabels[o.name] && !o._lunaDim) o.label = slotLabels[o.name];
                const disabled = o.name.startsWith("ref_image_") ? !isOn(node, "pictures")
                    : o.name.startsWith("ref_video_audio_") ? !isOn(node, "clips") || !isOn(node, "clip_sound")
                    : o.name.startsWith("ref_video_") ? !isOn(node, "clips")
                    : o.name.startsWith("ref_audio_") ? !isOn(node, "sounds")
                    : !!slotLabels[o.name] && !node._lunaSceneSong && !isOn(node, "song");
                dim(o, disabled);
            }
            return;
        }
        const off = new Set();
        for (const [name, slots] of Object.entries(CATEGORIES)) {
            if (!isOn(node, name)) slots.forEach((i) => off.add(i));
        }
        (node.outputs || []).forEach((slot, i) => dim(slot, off.has(i)));
        for (const [i, label] of [[19, "full mix"], [21, "H3 audio lock"]]) {
            const slot = node.outputs?.[i];
            if (slot) slot.label = label + (off.has(i) ? OFF_MARK : "");
        }
        node.setDirtyCanvas?.(true, true);
    } catch (error) {
        console.warn("[Luna-H3-RefsOut] dimming skipped.", error);
    }
}

function watch(node) {
    for (const name of Object.keys(CATEGORIES)) {
        const widget = node.widgets?.find((w) => w.name === name);
        if (!widget || widget._lunaRefsOut) continue;
        widget._lunaRefsOut = true;
        const previous = widget.callback;
        widget.callback = function (...args) {
            const result = previous?.apply(this, args);
            refresh(node);
            return result;
        };
    }
}

app.registerExtension({
    name: "LunaMinimaxH3.RefsOut",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (![NODE, COMPACT].includes(nodeData?.name)) return;
        if (nodeData.name === COMPACT) {
            outputMenu(nodeType.prototype, nodeData, 8);
            const draw = nodeType.prototype.onDrawForeground;
            nodeType.prototype.onDrawForeground = function () {
                const result = draw?.apply(this, arguments);
                const loader = this.getInputNode?.(this.inputs.findIndex(i => i.name === "refs"));
                const owner = loader?.getInputNode?.(loader.inputs.findIndex(i => i.name === "chain"));
                const song = this.widgets?.find(w => w.name === "song");
                const driven = !!owner?.lunaValueOf?.("scene_row");
                if (song) song.hidden = driven;
                if (this._lunaSceneSong !== driven) {
                    this._lunaSceneSong = driven;
                    refresh(this);
                }
                return result;
            };
        }

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onCreated?.apply(this, arguments);
            labelSwitches(this);
            watch(this);
            refresh(this);
            return result;
        };

        // A loaded workflow sets the switches and the saved slots after creation, and the
        // frontend re-applies names by position, so refresh once now and once a frame later.
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            ensureSongLock(this);
            labelSwitches(this);
            watch(this);
            refresh(this);
            requestAnimationFrame(() => { ensureSongLock(this); labelSwitches(this); refresh(this); });
            return result;
        };
    },
});
