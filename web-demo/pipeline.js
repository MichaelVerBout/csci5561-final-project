// Pre/post-processing shared by the browser app and the Node check script.
// Mirrors rtmo_sp/onnx_runner.py (RTMO) and posture/hpeec.py (classifier).

export const SKELETON = [
  [15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12],
  [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2],
  [1, 3], [2, 4], [3, 5], [4, 6],
];

// Letterbox scale used when drawing a frame into the size x size input
// (top-left aligned, gray padding), as in MMPose's BottomupResize.
export function letterboxRatio(srcW, srcH, size) {
  return Math.min(size / srcH, size / srcW);
}

// RGBA pixels of the letterboxed size x size canvas -> BGR, CHW, 0-255.
export function rgbaToBgrTensor(rgba, size) {
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    out[i] = rgba[4 * i + 2];
    out[plane + i] = rgba[4 * i + 1];
    out[2 * plane + i] = rgba[4 * i];
  }
  return out;
}

// dets: (K, 5) flat, keypoints: (K, 17, 3) flat. Returns the best person in
// original image coordinates, or null below the score threshold.
export function pickTopPerson(dets, kpts, ratio, scoreThr = 0.3) {
  const k = dets.length / 5;
  let best = 0;
  for (let i = 1; i < k; i++) if (dets[5 * i + 4] > dets[5 * best + 4]) best = i;
  const score = dets[5 * best + 4];
  if (score < scoreThr) return null;
  const keypoints = [];
  const scores = [];
  for (let j = 0; j < 17; j++) {
    const o = (best * 17 + j) * 3;
    keypoints.push([kpts[o] / ratio, kpts[o + 1] / ratio]);
    scores.push(kpts[o + 2]);
  }
  const bbox = [0, 1, 2, 3].map((c) => dets[5 * best + c] / ratio);
  return { score, bbox, keypoints, scores };
}

// COCO-17 (x, y) -> HPEEC's 15 coco_25 joints as (y, x); neck and mid-hip
// are midpoints of the shoulders and hips.
export function cocoToHpeec(kp) {
  const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const joints = [kp[0], kp[1], kp[2], kp[3], kp[4], mid(kp[5], kp[6]),
    kp[5], kp[6], kp[7], kp[8], kp[9], kp[10], kp[11], kp[12],
    mid(kp[11], kp[12])];
  return joints.map(([x, y]) => [y, x]);
}

// One min/max over all 30 values, flattened as [y0, x0, y1, x1, ...].
export function hpeecNormalize(jointsYX) {
  const flat = jointsYX.flat();
  const lo = Math.min(...flat);
  const hi = Math.max(...flat);
  const range = Math.max(hi - lo, 1);
  return flat.map((v) => (v - lo) / range);
}

function linear(layer, x) {
  return layer.weight.map((row, i) =>
    row.reduce((acc, w, j) => acc + w * x[j], layer.bias[i]));
}

// HPEEC MLP (30 -> 64 -> 32 -> 2, ReLU, sigmoid). Returns P(correct).
export function mlpCorrectProbability(mlp, x) {
  const relu = (v) => v.map((a) => Math.max(a, 0));
  const sigmoid = (v) => v.map((a) => 1 / (1 + Math.exp(-a)));
  const [l1, l2, l3] = mlp.layers;
  const out = sigmoid(linear(l3, relu(linear(l2, relu(linear(l1, x))))));
  return out[1] / Math.max(out[0] + out[1], 1e-6);
}

// Joint farthest from the average correct posture (in HPEEC's normalised
// space), a simplified version of HPEEC's feedback module.
export function largestDeviation(mlp, x, candidates) {
  let best = -1;
  let bestDist = -1;
  for (const j of candidates) {
    const [my, mx] = mlp.mean_correct_yx[j];
    const d = Math.hypot(x[2 * j] - my, x[2 * j + 1] - mx);
    if (d > bestDist) { bestDist = d; best = j; }
  }
  return { joint: best, name: mlp.joint_names[best], distance: bestDist };
}
