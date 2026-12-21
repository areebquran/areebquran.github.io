// Speech recognition worker: Whisper small (8-bit) on onnxruntime-web, run in the visitor's browser.
// small hears recitation far better than base: the words, and when each word is said.
let asr = null;
const BASE = new URL('./', self.location.href).href;
// The heavy files come from hosts meant for them, so many visitors do not use up this site's bandwidth.
// If one cannot be reached, the copy on this site is used.
const HF = 'https://huggingface.co/Xenova/whisper-small/resolve/2d67713f236afa48a18992566e7647f6ca848e13/';
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0-dev.20250409-89f8206ba4/dist/ort-wasm-simd-threaded.jsep.wasm';

async function load() {
  const T = await import(BASE + 'lib/transformers.js');
  const { env, pipeline } = T;
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = BASE + 'models/';
  env.useBrowserCache = false;
  env.backends.onnx.wasm.wasmPaths = { mjs: BASE + 'lib/ort-jsep.js', wasm: await reachable(ORT) ? ORT : BASE + 'lib/ort-jsep.wasm' };
  env.backends.onnx.wasm.numThreads = 1;
  // the model's two files are gzipped and stored in parts small enough for GitHub's upload limit;
  // the parts are joined, then unzipped by the browser
  const M = 'ms/', parts = (p, n) => Array.from({ length: n }, (_, i) => `${M}${p}${i}.bin`);
  const map = {
    'onnx/encoder_model_quantized.onnx': parts('enc', 3),
    'onnx/decoder_model_merged_quantized.onnx': parts('dec', 5),
  };
  let got = 0;
  async function read(urls, total) {
    const chunks = [];
    for (const u of urls) {
      const r = await cached(u);
      if (!r.ok) throw new Error('missing ' + u);
      const reader = r.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value); got += value.length;
        self.postMessage({ type: 'progress', loaded: got, total });
      }
    }
    return chunks;
  }
  env.useCustomCache = true;
  env.customCache = {
    async match(key) {
      const k = String(key);
      const hit = Object.keys(map).find(n => k.endsWith(n));
      const name = k.split('/models/').pop().replace(/^whisper\//, '');
      const urls = hit ? map[hit] : (k.includes('/models/') && !name.includes('/') ? [M + name] : null);
      if (!urls) return undefined;
      if (hit) {
        try { return new Response(new Blob(await read([HF + hit], 256e6))); } catch { got = 0; }
      }
      const chunks = await read(urls.map(u => BASE + u), 167e6);
      if (!hit) return new Response(new Blob(chunks));
      const body = new Blob(chunks).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Response(await new Response(body).blob());
    },
    async put() {},
  };
  asr = await pipeline('automatic-speech-recognition', 'whisper', { dtype: { encoder_model: 'q8', decoder_model_merged: 'q8' }, device: 'wasm' });
}

async function reachable(url) { try { return (await fetch(url, { method: 'HEAD', signal: AbortSignal.timeout(5000) })).ok; } catch { return false; } }

// the model is kept in the browser after the first visit, so it is downloaded once
async function cached(url) {
  try {
    const c = await caches.open('areeb-asr-small-2');
    const hit = await c.match(url); if (hit) return hit;
    const r = await fetch(url); if (r.ok) { try { await c.put(url, r.clone()); } catch {} } return r;
  } catch { return fetch(url); }
}
self.onmessage = async e => {
  const m = e.data;
  try {
    if (m.type === 'load') { if (!asr) await load(); self.postMessage({ type: 'ready' }); return; }
    if (m.type === 'transcribe') {
      if (!asr) await load();
      const dur = m.pcm.length / 16000;
      const o = { language: 'arabic', task: 'transcribe', no_repeat_ngram_size: 4, repetition_penalty: 1.15,
        max_new_tokens: Math.min(220, Math.ceil(dur * 5) + 10), chunk_length_s: dur > 29 ? 30 : undefined };
      // word times, so the text can be written with the reciter; plain text if the model cannot give them
      let r, chunks = null;
      try { r = await asr(m.pcm, { ...o, return_timestamps: 'word' }); chunks = (r.chunks || []).map(c => [String(c.text || '').trim(), c.timestamp[0], c.timestamp[1]]); }
      catch { r = await asr(m.pcm, o); }
      self.postMessage({ type: 'text', id: m.id, text: r.text || '', chunks });
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: String(err && err.message || err) });
  }
};
