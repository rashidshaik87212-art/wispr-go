// Wispr Go — local server (Node 18+, zero npm dependencies).
// Serves index.html and provides natural neural TTS:
//   1. ElevenLabs (if ELEVENLABS_API_KEY has text_to_speech permission)
//   2. Local Kokoro-82M ONNX neural TTS fallback (Hindi + English, no API credits needed)
const fs = require("fs");
const http = require("http");
const path = require("path");
const { spawn } = require("child_process");
const readline = require("readline");

const ENV_PATH = path.join(__dirname, ".env");
if (fs.existsSync(ENV_PATH)) {
  fs.readFileSync(ENV_PATH, "utf8")
    .split(/\r?\n/)
    .forEach((line) => {
      const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$/);
      if (m && !process.env[m[1]]) {
        process.env[m[1]] = m[2].replace(/^['"]|['"]$/g, "");
      }
    });
}

const KEY = process.env.ELEVENLABS_API_KEY || "";
const VOICE = process.env.ELEVENLABS_VOICE_ID || "EXAVITQu4vr4xnSDxMaL";
const PORT = Number(process.env.PORT || 8080);

// ElevenLabs circuit-breaker state (re-checks every 60s if key failed auth/permission)
let elevenLabsError = null;
let elevenLabsBlockedUntil = 0;

// Persistent Kokoro Python worker state
const VENV_PY = path.join(__dirname, ".venv", "bin", "python");
const WORKER_PY = path.join(__dirname, "tts_worker.py");
const MODEL_FILE = path.join(__dirname, "models", "kokoro-v1.0.int8.onnx");

let worker = null;
let workerReady = false;
let workerStarting = null;
let nextReqId = 1;
const pendingWorkerReqs = new Map();

function startKokoroWorker() {
  if (workerStarting) return workerStarting;
  if (!fs.existsSync(VENV_PY) || !fs.existsSync(WORKER_PY) || !fs.existsSync(MODEL_FILE)) {
    console.warn(
      "Kokoro natural voice is OFF — .venv/bin/python or the model is missing, so replies use the robotic browser voice.\n" +
      "  Fix: python3.12 -m venv .venv && .venv/bin/pip install kokoro-onnx soundfile"
    );
    return Promise.resolve(false);
  }

  workerStarting = new Promise((resolve) => {
    const child = spawn(VENV_PY, [WORKER_PY], {
      cwd: __dirname,
      env: process.env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    worker = child;
    workerReady = false;

    const rl = readline.createInterface({ input: child.stdout });
    const readyTimeout = setTimeout(() => {
      if (!workerReady) resolve(false);
    }, 15000);

    rl.on("line", (line) => {
      let msg;
      try {
        msg = JSON.parse(line);
      } catch (_) {
        return;
      }
      if (msg.ready) {
        workerReady = true;
        clearTimeout(readyTimeout);
        console.log("Kokoro neural TTS worker ready");
        resolve(true);
        return;
      }
      const pending = pendingWorkerReqs.get(msg.id);
      if (pending) {
        pendingWorkerReqs.delete(msg.id);
        clearTimeout(pending.timer);
        if (msg.ok && msg.wav_b64) {
          pending.resolve(Buffer.from(msg.wav_b64, "base64"));
        } else {
          pending.reject(new Error(msg.error || "kokoro_failed"));
        }
      }
    });

    child.stderr.on("data", (chunk) => {
      const txt = chunk.toString().trim();
      if (txt && !txt.includes("telemetry_1ds.cc")) {
        console.error("[Kokoro]", txt);
      }
    });

    child.on("exit", (code) => {
      clearTimeout(readyTimeout);
      worker = null;
      workerReady = false;
      workerStarting = null;
      for (const [id, pending] of pendingWorkerReqs.entries()) {
        clearTimeout(pending.timer);
        pending.reject(new Error("worker_exited"));
        pendingWorkerReqs.delete(id);
      }
      if (code !== 0) {
        console.error(
          `Kokoro worker exited with code ${code} — natural voice is OFF, replies fall back to the browser voice.\n` +
          "  If the error above is an ImportError, rebuild the venv: rm -rf .venv && python3.12 -m venv .venv && .venv/bin/pip install kokoro-onnx soundfile"
        );
      }
      resolve(false);
    });
  });

  return workerStarting;
}

async function synthesizeKokoro(text, lang) {
  const ready = workerReady || (await startKokoroWorker());
  if (!ready || !worker || !worker.stdin.writable) {
    throw new Error("kokoro_unavailable");
  }
  const id = nextReqId++;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pendingWorkerReqs.delete(id);
      reject(new Error("kokoro_timeout"));
    }, 20000);
    pendingWorkerReqs.set(id, { resolve, reject, timer });
    worker.stdin.write(JSON.stringify({ id, text, lang }) + "\n");
  });
}

async function synthesizeElevenLabs(text) {
  if (!KEY) return null;
  if (Date.now() < elevenLabsBlockedUntil) return null;

  const r = await fetch(
    `https://api.elevenlabs.io/v1/text-to-speech/${VOICE}?output_format=mp3_44100_128`,
    {
      method: "POST",
      headers: { "xi-api-key": KEY, "Content-Type": "application/json" },
      body: JSON.stringify({
        text: String(text).slice(0, 500),
        model_id: "eleven_multilingual_v2",
        voice_settings: {
          stability: 0.35,
          similarity_boost: 0.75,
          style: 0.45,
          use_speaker_boost: true,
        },
      }),
    }
  );

  if (r.ok) {
    elevenLabsError = null;
    elevenLabsBlockedUntil = 0;
    return Buffer.from(await r.arrayBuffer());
  }

  const errBody = await r.text();
  if (r.status === 401 || r.status === 403) {
    let reason = `HTTP ${r.status}`;
    try {
      const parsed = JSON.parse(errBody);
      reason = parsed?.detail?.message || parsed?.detail?.status || reason;
    } catch (_) {}
    if (elevenLabsError !== reason) {
      console.warn("ElevenLabs TTS unavailable (falling back to Kokoro neural voice):", reason);
    }
    elevenLabsError = reason;
    elevenLabsBlockedUntil = Date.now() + 60_000;
    return null;
  }

  throw new Error(`ElevenLabs ${r.status}: ${errBody}`);
}

const server = http.createServer(async (req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") {
    res.statusCode = 204;
    return res.end();
  }

  if (req.url === "/api/health") {
    const elOk = Boolean(KEY) && Date.now() >= elevenLabsBlockedUntil && !elevenLabsError;
    res.setHeader("Content-Type", "application/json");
    return res.end(
      JSON.stringify({
        // only claim server TTS when an engine can actually answer — otherwise the page wastes a round-trip per reply
        tts: Boolean(workerReady || elOk),
        engine: elOk ? "elevenlabs" : workerReady ? "kokoro" : "browser",
        kokoro: workerReady,
        elevenlabs: {
          configured: Boolean(KEY),
          ok: elOk,
          error: elevenLabsError,
        },
      })
    );
  }

  if (req.url === "/api/tts" && req.method === "POST") {
    let body = "";
    for await (const chunk of req) body += chunk;
    try {
      const { text, lang } = JSON.parse(body);
      const cleanText = String(text || "").slice(0, 500).trim();
      if (!cleanText) {
        res.statusCode = 400;
        return res.end("empty text");
      }

      // 1. Try ElevenLabs first if configured and permitted
      try {
        const elAudio = await synthesizeElevenLabs(cleanText);
        if (elAudio) {
          res.setHeader("Content-Type", "audio/mpeg");
          res.setHeader("X-TTS-Engine", "elevenlabs");
          res.setHeader("Cache-Control", "no-store");
          return res.end(elAudio);
        }
      } catch (elErr) {
        console.warn("ElevenLabs transient error, using Kokoro:", elErr.message);
      }

      // 2. Local Kokoro ONNX neural TTS fallback (natural Hindi + English voice)
      const wav = await synthesizeKokoro(cleanText, lang || "hi-IN");
      res.setHeader("Content-Type", "audio/wav");
      res.setHeader("X-TTS-Engine", "kokoro");
      res.setHeader("Cache-Control", "no-store");
      return res.end(wav);
    } catch (e) {
      console.error("TTS failed:", e.message || e);
      res.statusCode = 502;
      return res.end("tts failed");
    }
  }

  const filePath = path.join(__dirname, "index.html");
  if (!fs.existsSync(filePath)) {
    res.statusCode = 404;
    return res.end("index.html not found");
  }
  res.setHeader("Content-Type", "text/html; charset=utf-8");
  res.end(fs.readFileSync(filePath));
});

// Warm up Kokoro worker at server startup so first click is instant
startKokoroWorker();

process.on("SIGINT", () => {
  if (worker) worker.kill();
  process.exit(0);
});
process.on("SIGTERM", () => {
  if (worker) worker.kill();
  process.exit(0);
});

server.listen(PORT, () => console.log(`Wispr Go on http://localhost:${PORT}`));
