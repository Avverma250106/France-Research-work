const fs = require("node:fs");
const path = require("node:path");

const source = path.join(__dirname, "..", "node_modules", "maplibre-gl");
const destination = path.join(
  __dirname,
  "..",
  "sim",
  "static",
  "vendor",
  "maplibre-gl",
);

fs.mkdirSync(destination, { recursive: true });
for (const filename of ["maplibre-gl.js", "maplibre-gl.css", "LICENSE.txt"]) {
  fs.copyFileSync(
    path.join(source, "dist", filename),
    path.join(destination, filename),
  );
}
