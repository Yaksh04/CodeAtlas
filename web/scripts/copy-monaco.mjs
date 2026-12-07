// The code editor loads its own files at run time. Serve them from here rather than a public
// CDN, so the page works offline and loads nothing from third parties.
import { cpSync, existsSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const from = join(root, "node_modules", "monaco-editor", "min", "vs");
const to = join(root, "public", "monaco", "vs");

if (!existsSync(from)) {
  console.error("monaco-editor is not installed: run `npm install` first");
  process.exit(1);
}
rmSync(to, { recursive: true, force: true });
cpSync(from, to, { recursive: true });
