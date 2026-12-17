import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs';
import {
  SKELETON, letterboxRatio, rgbaToBgrTensor, pickTopPerson, cocoToHpeec,
  hpeecNormalize, mlpCorrectProbability, largestDeviation,
} from './pipeline.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;

const $ = (id) => document.getElementById(id);
const video = $('video');
const overlay = $('overlay');
const ctx = overlay.getContext('2d');
const input = document.createElement('canvas');
const inputCtx = input.getContext('2d', { willReadFrequently: true });

const KPT_THR = 0.3;
const EMA = 0.3;
const HINT_JOINTS = [...Array(12).keys()]; // head, shoulders, arms

let mlp = null;
let models = [];
let session = null;
let backend = '';
let modelSize = 416;
let running = false;
let busy = false;
let smoothProb = null;
let badSince = null;
let frameTimes = [];
let inferTimes = [];

function setStatus(kind, title, description) {
  const panel = $('statusPanel');
  panel.classList.remove('is-warning', 'is-drifting', 'is-good');
  if (kind) panel.classList.add(`is-${kind}`);
  $('statusTitle').textContent = title;
  $('statusDescription').textContent = description;
}

function setScore(p) {
  $('scoreLabel').textContent = p === null ? '—' : p.toFixed(2);
  $('scoreFill').style.width = p === null ? '0%' : `${Math.round(p * 100)}%`;
}

async function loadModel(key) {
  const m = models.find((x) => x.key === key);
  $('cameraMessage').hidden = false;
  $('cameraMessage').textContent = `Loading ${m.label}…`;
  session = null;
  for (const ep of ['webgpu', 'wasm']) {
    try {
      session = await ort.InferenceSession.create(m.file, { executionProviders: [ep] });
      backend = ep === 'webgpu' ? 'WebGPU' : `WASM (${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? 's' : ''})`;
      break;
    } catch (err) {
      console.warn(`${ep} unavailable:`, err);
    }
  }
  if (!session) throw new Error('could not create an ONNX session');
  modelSize = m.size;
  input.width = input.height = modelSize;
  inferTimes = [];
  $('backendTag').textContent = `${backend} · ${modelSize}px`;
  $('cameraMessage').hidden = running;
}

function drawPose(person, warn) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!person) return;
  const { keypoints: k, scores: s } = person;
  ctx.lineWidth = Math.max(3, overlay.width / 240);
  ctx.lineCap = 'round';
  ctx.strokeStyle = warn ? '#ff6979' : '#41d6a4';
  for (const [a, b] of SKELETON) {
    if (s[a] < KPT_THR || s[b] < KPT_THR) continue;
    ctx.beginPath();
    ctx.moveTo(k[a][0], k[a][1]);
    ctx.lineTo(k[b][0], k[b][1]);
    ctx.stroke();
  }
  k.forEach(([x, y], j) => {
    if (s[j] < KPT_THR) return;
    ctx.beginPath();
    ctx.arc(x, y, Math.max(4, overlay.width / 200), 0, Math.PI * 2);
    ctx.fillStyle = j <= 4 ? '#829dff' : warn ? '#ff6979' : '#41d6a4';
    ctx.fill();
  });
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : 0;
}

function updatePosture(person, now) {
  if (!person) {
    smoothProb = null;
    badSince = null;
    setScore(null);
    $('warningBanner').hidden = true;
    setStatus(null, 'Looking for a person', 'Sit facing the camera with your head, shoulders and arms visible.');
    $('timerText').textContent = 'No person detected';
    drawPose(null, false);
    return;
  }
  const x = hpeecNormalize(cocoToHpeec(person.keypoints));
  const p = mlpCorrectProbability(mlp, x);
  smoothProb = smoothProb === null ? p : (1 - EMA) * smoothProb + EMA * p;
  setScore(smoothProb);

  const threshold = Number($('thresholdSlider').value);
  const delay = Number($('delaySlider').value) * 1000;
  let warn = false;
  if (smoothProb >= threshold) {
    badSince = null;
    setStatus('good', 'Posture looks correct', 'The classifier considers your current posture correct.');
    $('timerText').textContent = 'No sustained incorrect posture';
  } else {
    if (badSince === null) badSince = now;
    const elapsed = now - badSince;
    if (elapsed >= delay) {
      warn = true;
      const hint = largestDeviation(mlp, x, HINT_JOINTS);
      $('hintText').textContent = `Largest deviation from an average correct posture: your ${hint.name}.`;
      setStatus('warning', 'Adjust your posture', 'Incorrect posture has been detected for a sustained period.');
      $('timerText').textContent = `Incorrect for ${(elapsed / 1000).toFixed(1)}s`;
    } else {
      setStatus('drifting', 'Posture changing', 'Waiting to see whether this is brief or sustained.');
      $('timerText').textContent = `Warning in ${((delay - elapsed) / 1000).toFixed(1)}s if this continues`;
    }
  }
  $('warningBanner').hidden = !warn;
  drawPose(person, warn);
}

async function processFrame(now) {
  const w = video.videoWidth;
  const h = video.videoHeight;
  const ratio = letterboxRatio(w, h, modelSize);
  inputCtx.fillStyle = 'rgb(114,114,114)';
  inputCtx.fillRect(0, 0, modelSize, modelSize);
  inputCtx.drawImage(video, 0, 0, Math.round(w * ratio), Math.round(h * ratio));
  const rgba = inputCtx.getImageData(0, 0, modelSize, modelSize).data;
  const tensor = new ort.Tensor('float32', rgbaToBgrTensor(rgba, modelSize), [1, 3, modelSize, modelSize]);

  const t0 = performance.now();
  const out = await session.run({ input: tensor });
  inferTimes.push(performance.now() - t0);
  if (inferTimes.length > 30) inferTimes.shift();

  const person = pickTopPerson(out.dets.data, out.keypoints.data, ratio);
  updatePosture(person, now);

  frameTimes.push(now);
  while (frameTimes.length && now - frameTimes[0] > 1000) frameTimes.shift();
  $('fps').textContent = `${frameTimes.length} FPS`;
  $('inferenceMs').textContent = `${median(inferTimes).toFixed(0)} ms / frame (model)`;
}

function loop(now) {
  if (!running) return;
  if (!busy && session && video.readyState >= 2) {
    busy = true;
    processFrame(now).catch((err) => {
      console.error(err);
      $('cameraMessage').hidden = false;
      $('cameraMessage').textContent = `Inference failed: ${err.message}`;
    }).finally(() => { busy = false; });
  }
  requestAnimationFrame(loop);
}

async function startCamera() {
  $('startBtn').disabled = true;
  $('startBtn').textContent = 'Starting…';
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    video.srcObject = stream;
    await video.play();
    $('cameraStage').style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    $('placeholder').hidden = true;
    $('cameraMessage').hidden = true;
    $('startBtn').textContent = 'Camera running';
    running = true;
    requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    $('cameraMessage').hidden = false;
    $('cameraMessage').textContent = `Could not start the camera: ${err.message}`;
    $('startBtn').disabled = false;
    $('startBtn').textContent = 'Try again';
  }
}

async function init() {
  try {
    [models, mlp] = await Promise.all([
      fetch('models/models.json').then((r) => r.json()),
      fetch('models/hpeec_mlp.json').then((r) => r.json()),
    ]);
    for (const m of models) $('modelSelect').add(new Option(m.label, m.key));
    await loadModel(models[0].key);
    $('cameraMessage').hidden = true;
  } catch (err) {
    console.error(err);
    $('cameraMessage').hidden = false;
    $('cameraMessage').textContent = `Could not load models: ${err.message}. Run "python -m posture.export_web" and serve this folder with serve.py.`;
  }
}

$('startBtn').addEventListener('click', startCamera);
$('modelSelect').addEventListener('change', async (e) => {
  busy = true;
  try { await loadModel(e.target.value); } finally { busy = false; }
});
$('delaySlider').addEventListener('input', (e) => {
  $('delayValue').textContent = `${Number(e.target.value).toFixed(1)}s`;
});
$('thresholdSlider').addEventListener('input', (e) => {
  $('thresholdValue').textContent = Number(e.target.value).toFixed(2);
});

init();
