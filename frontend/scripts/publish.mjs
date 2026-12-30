// After `next build`: copies the static export (out/) to ../web, which FastAPI serves.
// It also stores a fingerprint of the source, so `npm run check-export` (and CI) can tell
// when somebody changed the frontend without rebuilding it.
import { createHash } from "node:crypto";
import { cpSync, existsSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const web = join(root, "..", "web");
const stamp = join(web, "source.sha256");

function filesIn(path) {
  return readdirSync(join(root, path), { withFileTypes: true }).flatMap((entry) => {
    const child = `${path}/${entry.name}`;
    return entry.isDirectory() ? filesIn(child) : [child];
  });
}

function fingerprint() {
  const files = ["app", "components", "hooks", "utils"].flatMap(filesIn);
  const hash = createHash("sha256");
  for (const file of [...files, "next.config.ts", "package-lock.json"].sort()) {
    const text = readFileSync(join(root, file), "utf8").replaceAll("\r\n", "\n"); // the same on Windows
    hash.update(`${file}\0${text}\0`);
  }
  return hash.digest("hex");
}

if (process.argv.includes("--check")) {
  const built = existsSync(stamp) ? readFileSync(stamp, "utf8").trim() : "";
  if (built !== fingerprint()) {
    console.error("web/ is out of date. Run `npm run build` in frontend/ and commit web/.");
    process.exit(1);
  }
  console.log("web/ matches the frontend source.");
} else {
  rmSync(web, { recursive: true, force: true });
  // One page: its HTML, icon and assets. The export's other files serve client-side navigation and 404s.
  for (const name of ["index.html", "icon.svg", "_next"]) cpSync(join(root, "out", name), join(web, name), { recursive: true });
  writeFileSync(stamp, fingerprint() + "\n");
  console.log("Published the static export to web/.");
}
