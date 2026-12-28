// The shared sizes for the node panels: the JavaScript twin of luna_sizes.py, which is the source.
// One file, hand-copied and identical in Luna-Media-Tools and Luna-MinimaxH3; tests/test_luna_sizes.py compares the copies
// and runs this file against the Python one. A panel must not throw, so an unknown name gives 0 x 0 here.

export const MODE = "h3:";
const MP = 1024 * 1024, GRID = 32;

const TIERS = ["2 MP", "H3 default"];
const ROWS = [   // ratio, 2 MP, H3 default
    ["16:9", [1920, 1088], [1344, 768]],
    ["9:16", [1088, 1920], [768, 1344]],
    ["21:9", [2240, 960], [1536, 672]],
    ["4:3", [1664, 1248], [1024, 768]],
    ["3:4", [1248, 1664], [768, 1024]],
    ["1:1", [1440, 1440], [768, 768]],
    ["4:5", [1280, 1600], [768, 960]],
    ["2:3", [1152, 1728], [768, 1152]],
    ["3:2", [1728, 1152], [1152, 768]],
];

// [name, width, height]: the nine 2 MP sizes, then the nine H3 defaults.
export const H3_VIDEO = TIERS.flatMap((tier, i) =>
    ROWS.map((row) => [`${row[0]} ${tier} (${row[i + 1][0]}x${row[i + 1][1]})`, ...row[i + 1]]));

const gcd = (a, b) => (b ? gcd(b, a % b) : a);

export const presetOf = (mode) => (typeof mode === "string" && mode.startsWith(MODE) ? mode.slice(MODE.length) : "");

export function sizeOf(name) {
    const row = H3_VIDEO.find(([n]) => n === name);
    return row ? [row[1], row[2]] : [0, 0];
}

// The size a w x h picture goes out at, as luna_sizes.fit.
export function fit(w, h, name, upscale) {
    const [tw, th] = sizeOf(name);
    if (!tw) return [0, 0];
    if (upscale || (w > tw - GRID && h > th - GRID)) return [tw, th];
    const g = gcd(tw, th), a = tw / g, b = th / g;
    const k = Math.min(Math.floor(w / a), Math.floor(h / b));
    return k ? [a * k, b * k] : [w, h];
}

// Python's round(): exact halves go to the even neighbour.
const round = (v) => { const r = Math.round(v); return v - Math.floor(v) === 0.5 && r % 2 ? r - 1 : r; };
const snap = (v, step) => Math.max(step, round(v / step) * step);
const byArea = (ratio, mp, step) => [snap(Math.sqrt(mp * MP * ratio), step), snap(Math.sqrt(mp * MP / ratio), step)];
const byLongest = (ratio, longest, step) => {
    const [w, h] = ratio >= 1 ? [longest, longest / ratio] : [longest * ratio, longest];
    return [snap(w, step), snap(h, step)];
};
function ratioOf(text) {
    const parts = String(text || "").trim().split(":");
    const ratio = parts.length === 2 && parts[0].trim() && parts[1].trim() ? Number(parts[0]) / Number(parts[1]) : 0;
    return ratio > 0 && Number.isFinite(ratio) ? ratio : 0;
}

// The size a card's settings give a w x h picture, as luna_sizes.card_size: Luna-ImageResolution's own calculation.
export function cardSize(w, h, st) {
    const ratio = ratioOf(st.ratio) || w / h;
    const fw = Math.min(w, h * ratio), fh = fw / ratio;
    const up = !!st.allow_upscale, mp = Number(st.max_mp) || 0, longest = Number(st.longest_side) || 0;
    let step = Math.trunc(Number(st.snap) || 0) || 1;
    if (st.mode === "max_mp" && mp > 0 && (up || mp * MP <= fw * fh))
        return byArea(ratio, mp, up || Math.min(Math.sqrt(mp * MP * ratio), Math.sqrt(mp * MP / ratio)) >= step ? step : 1);
    if (st.mode === "longest_side" && longest > 0 && (up || longest <= Math.max(fw, fh)))
        return byLongest(ratio, longest, up || Math.min(longest, longest * ratio, longest / ratio) >= step ? step : 1);
    let scale = st.mode === "scale_factor" ? Number(st.scale_factor) || 1 : 1;
    if (!up) {
        scale = Math.min(1, scale);
        if (Math.min(fw * scale, fh * scale) < step) step = 1;
    }
    return [snap(fw * scale, step), snap(fh * scale, step)];
}
