// Bundle the same React entry point for file:// without module or font requests.
import { build } from "vite";
import { writeFile } from "node:fs/promises";

const { output } = await build({
  publicDir: false,
  build: {
    write: false,
    assetsInlineLimit: Number.MAX_SAFE_INTEGER,
    cssCodeSplit: false,
    rollupOptions: { output: { inlineDynamicImports: true } },
  },
});
const chunks = output.filter(item => item.type === "chunk");
const styles = output.filter(item => item.fileName.endsWith(".css"));
if (chunks.length !== 1 || styles.length !== 1)
  throw new Error("Expected one offline script and stylesheet");
const script = chunks[0].code.replace(/<\/script/gi, "<\\/script");
const css = styles[0].source.replace(/<\/style/gi, "<\\/style");
await writeFile("../src/neuratrace/web_dist/snapshot.html", `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:">
<title>NeuraTrace</title><style>${css}</style></head>
<body><div id="root"></div>
<script id="nt-report" type="application/json">__NT_REPORT__</script>
<script type="module">${script}</script></body></html>`);
