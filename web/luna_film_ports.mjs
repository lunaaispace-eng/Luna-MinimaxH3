// Only trim an unwired suffix. Every visible socket keeps its backend index.
export function outputMenu(proto, definition, usual, defaultCount = usual) {
    const names = definition.output_name, types = definition.output;
    const set = (node, count) => {
        while (node.outputs.length > count && !node.outputs.at(-1).links?.length)
            node.removeOutput(node.outputs.length - 1);
        while (node.outputs.length < count) {
            const i = node.outputs.length;
            node.addOutput(names[i], types[i]);
        }
        node.setDirtyCanvas(true, true);
    };
    const created = proto.onNodeCreated;
    proto.onNodeCreated = function () {
        const result = created?.apply(this, arguments);
        set(this, defaultCount);
        return result;
    };
    const configure = proto.onConfigure;
    proto.onConfigure = function (data) {
        const preferred = data?.properties?.luna_output_count;
        const result = configure?.apply(this, arguments);
        const count = Number.isInteger(preferred) && preferred >= usual && preferred <= names.length
            ? preferred : data?.outputs?.length;
        if (count) {
            set(this, count);
            requestAnimationFrame(() => { if (this.graph) set(this, count); });
        }
        return result;
    };
    const menu = proto.getExtraMenuOptions;
    proto.getExtraMenuOptions = function (_, options) {
        const result = menu?.apply(this, arguments);
        const full = this.outputs.length === names.length;
        options.push({content: full ? "Hide unused additional outputs" : "Show all outputs",
            callback: () => {
                const count = full ? usual : names.length;
                this.properties.luna_output_count = count;
                set(this, count);
            }});
        return result;
    };
}
