#!/usr/bin/env node
/**
 * Zero-dependency COOP/COEP local static server for CoGlue3R Single-HTML Web App.
 * Serves:
 *   /                 -> apps/web/coglue3r_web.html
 *   /models/<file>    -> release_artifacts/<file>
 *   /assets/glb/<f>   -> assets/glb/<f>
 *   /api/manifest     -> JSON listing local .tflite & .glb assets with exact byte sizes
 */

const fs = require("fs");
const http = require("http");
const path = require("path");

const REPO_ROOT = path.resolve(__dirname, "..", "..");

function parseArgs(argv) {
  const opts = {
    port: 8787,
    host: "127.0.0.1",
    modelsDir: path.join(REPO_ROOT, "release_artifacts"),
    assetsDir: path.join(REPO_ROOT, "assets", "glb"),
    htmlPath: path.join(__dirname, "coglue3r_web.html"),
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--port" && argv[i + 1]) opts.port = Number(argv[++i]);
    else if (a === "--host" && argv[i + 1]) opts.host = argv[++i];
    else if (a === "--models-dir" && argv[i + 1]) opts.modelsDir = path.resolve(argv[++i]);
    else if (a === "--assets-dir" && argv[i + 1]) opts.assetsDir = path.resolve(argv[++i]);
  }
  return opts;
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".tflite": "application/octet-stream",
  ".glb": "model/gltf-binary",
  ".ply": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
};

function setIsolationHeaders(res) {
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  res.setHeader("Cross-Origin-Embedder-Policy", "credentialless");
  res.setHeader("Cross-Origin-Resource-Policy", "cross-origin");
  res.setHeader("Cache-Control", "no-store");
}

function listDirFiles(dir, exts) {
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((f) => exts.some((ext) => f.toLowerCase().endsWith(ext)))
    .sort()
    .map((name) => {
      const st = fs.statSync(path.join(dir, name));
      return { name, bytes: st.size, mb: Number((st.size / (1024 * 1024)).toFixed(3)) };
    });
}

function safeResolve(baseDir, relPath) {
  const clean = path.normalize(decodeURIComponent(relPath)).replace(/^(\.\.(\/|\\|$))+/, "");
  const full = path.join(baseDir, clean);
  if (!full.startsWith(path.resolve(baseDir) + path.sep) && full !== path.resolve(baseDir)) return null;
  return full;
}

function sendFile(req, res, filePath) {
  if (!filePath || !fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    setIsolationHeaders(res);
    res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Not found");
    return;
  }
  const st = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  setIsolationHeaders(res);
  res.writeHead(200, {
    "Content-Type": MIME[ext] || "application/octet-stream",
    "Content-Length": st.size,
  });
  if (req.method === "HEAD") {
    res.end();
    return;
  }
  fs.createReadStream(filePath).pipe(res);
}

const opts = parseArgs(process.argv);
const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url || "/", `http://${req.headers.host || "127.0.0.1"}`);
  const pathname = urlObj.pathname;

  if (pathname === "/" || pathname === "/index.html" || pathname === "/coglue3r_web.html") {
    sendFile(req, res, opts.htmlPath);
    return;
  }
  if (pathname === "/api/manifest") {
    const payload = {
      models: listDirFiles(opts.modelsDir, [".tflite"]),
      glbAssets: listDirFiles(opts.assetsDir, [".glb"]),
      wasm32LimitBytes: 250 * 1024 * 1024,
    };
    const body = JSON.stringify(payload, null, 2);
    setIsolationHeaders(res);
    res.writeHead(200, {
      "Content-Type": "application/json; charset=utf-8",
      "Content-Length": Buffer.byteLength(body),
    });
    res.end(body);
    return;
  }
  if (pathname.startsWith("/models/")) {
    sendFile(req, res, safeResolve(opts.modelsDir, pathname.slice("/models/".length)));
    return;
  }
  if (pathname.startsWith("/assets/glb/")) {
    sendFile(req, res, safeResolve(opts.assetsDir, pathname.slice("/assets/glb/".length)));
    return;
  }
  setIsolationHeaders(res);
  res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
  res.end("Not found");
});

server.listen(opts.port, opts.host, () => {
  console.log(`[coglue3r-web] http://${opts.host}:${opts.port}/`);
  console.log(`[coglue3r-web] models: ${opts.modelsDir}`);
  console.log(`[coglue3r-web] glb:    ${opts.assetsDir}`);
});
