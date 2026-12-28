// The MiniMax H3 video sizes for the node panels: the JavaScript twin of luna_sizes.py, which is the source.
// One file, hand-copied and identical in Luna-Media-Tools and Luna-MinimaxH3; tests/test_luna_sizes.py compares the copies
// and runs this file against the Python one. A panel must not throw, so an unknown name gives 0 x 0 here.

export const MODE = "h3:";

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
    if (upscale || (w >= tw && h >= th)) return [tw, th];
    const g = gcd(tw, th), a = tw / g, b = th / g;
    const k = Math.min(Math.floor(w / a), Math.floor(h / b));
    return k ? [a * k, b * k] : [w, h];
}
