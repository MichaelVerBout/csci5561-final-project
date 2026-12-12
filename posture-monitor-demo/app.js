// Prototype posture monitor. All posture comparison logic is implemented here.
// MediaPipe provides keypoints only; this does not run the ACM paper's ViTPose/MLP.
const visionBundleUrl = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";

const modelUrl = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task";
const wasmUrl = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const cameraStage = document.getElementById("cameraStage");
const placeholder = document.getElementById("placeholder");
const cameraMessage = document.getElementById("cameraMessage");
const warningBanner = document.getElementById("warningBanner");
const startBtn = document.getElementById("startBtn");
const calibrateBtn = document.getElementById("calibrateBtn");
const statusPanel = document.getElementById("statusPanel");
const statusTitle = document.getElementById("statusTitle");
const statusDescription = document.getElementById("statusDescription");
const stateDot = document.getElementById("stateDot");
const scoreLabel = document.getElementById("scoreLabel");
const scoreFill = document.getElementById("scoreFill");
const timerText = document.getElementById("timerText");
const fpsLabel = document.getElementById("fps");
const landmarksCount = document.getElementById("landmarksCount");
const delaySlider = document.getElementById("delaySlider");
const delayValue = document.getElementById("delayValue");
const sensitivitySlider = document.getElementById("sensitivitySlider");
const sensitivityValue = document.getElementById("sensitivityValue");

let poseLandmarker = null;
let baseline = null;
let calibration = null;
let warningStart = null;
let smoothScore = null;
let lastVideoTime = -1;
let lastFrameTime = 0;
let frameCount = 0;
let fpsWindowStart = 0;

// Keypoint indices follow MediaPipe's 33-landmark Pose convention.
const POSE_LINES = [
  [0, 11], [0, 12], [11, 12], [11, 13], [12, 14],
  [13, 15], [14, 16], [11, 23], [12, 24], [23, 24]
];

function setStatus(kind, title, description) {
  statusPanel.classList.remove("is-warning", "is-drifting", "is-good");
  if (kind) statusPanel.classList.add(`is-${kind}`);
  statusTitle.textContent = title;
  statusDescription.textContent = description;
  stateDot.style.background = kind === "warning" ? "#ff6979" :
    kind === "drifting" ? "#ffc36a" : kind === "good" ? "#41d6a4" : "#7b8ba7";
}

function setScore(score) {
  scoreLabel.textContent = score === null ? "—" : `${Math.round(score)}%`;
  scoreFill.style.width = score === null ? "0%" : `${score}%`;
}

function visible(point) {
  return point && (point.visibility === undefined || point.visibility > 0.55);
}

function midpoint(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

// Use ratios relative to shoulder width instead of fixed pixel coordinates.
// This helps tolerate small changes in camera distance and position.
function getPostureFeatures(points) {
  const nose = points[0];
  const leftShoulder = points[11];
  const rightShoulder = points[12];

  if (![nose, leftShoulder, rightShoulder].every(visible)) return null;
  const shoulderWidth = distance(leftShoulder, rightShoulder);
  if (shoulderWidth < 0.075) return null;

  const center = midpoint(leftShoulder, rightShoulder);
  const features = {
    headHeight: (center.y - nose.y) / shoulderWidth,
    headOffset: (nose.x - center.x) / shoulderWidth,
    shoulderTilt: (leftShoulder.y - rightShoulder.y) / shoulderWidth
  };

  // Optional features are included only when the landmarks are visible.
  if (visible(points[2]) && visible(points[5])) {
    features.faceScale = distance(points[2], points[5]) / shoulderWidth;
  }
  if (visible(points[23]) && visible(points[24])) {
    const hipCenter = midpoint(points[23], points[24]);
    features.torsoShift = (center.x - hipCenter.x) / shoulderWidth;
  }
  return features;
}

function averageFeatures(samples) {
  const average = {};
  for (const name of Object.keys(samples[0])) {
    const values = samples.map(sample => sample[name]).filter(Number.isFinite);
    if (values.length >= Math.max(5, samples.length * 0.7)) {
      average[name] = values.reduce((sum, value) => sum + value, 0) / values.length;
    }
  }
  return average;
}

// This is a deliberately simple baseline classifier, not a medical measurement.
// A drop in head height or an increase in face size can indicate leaning forward;
// sideways head/torso shifts and shoulder tilt contribute additional penalties.
function calculateScore(current, reference) {
  const headDrop = Math.max(0, reference.headHeight - current.headHeight) / 0.20;
  const headShift = Math.abs(current.headOffset - reference.headOffset) / 0.18;
  const shoulderChange = Math.abs(current.shoulderTilt - reference.shoulderTilt) / 0.14;
  let penalty = headDrop * 48 + headShift * 25 + shoulderChange * 14;

  if (Number.isFinite(current.faceScale) && Number.isFinite(reference.faceScale)) {
    penalty += Math.max(0, current.faceScale - reference.faceScale) / 0.12 * 20;
  }
  if (Number.isFinite(current.torsoShift) && Number.isFinite(reference.torsoShift)) {
    penalty += Math.abs(current.torsoShift - reference.torsoShift) / 0.22 * 16;
  }
  return Math.max(0, Math.min(100, 100 - penalty));
}

function drawPose(points, warning) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!points) return;

  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = Math.max(3, overlay.width / 240);
  ctx.strokeStyle = warning ? "#ff6979" : "#41d6a4";

  for (const [from, to] of POSE_LINES) {
    if (!visible(points[from]) || !visible(points[to])) continue;
    ctx.beginPath();
    ctx.moveTo(points[from].x * overlay.width, points[from].y * overlay.height);
    ctx.lineTo(points[to].x * overlay.width, points[to].y * overlay.height);
    ctx.stroke();
  }
  for (const [index, point] of points.entries()) {
    if (!visible(point)) continue;
    // Include the head and upper-body landmarks rather than a full-body skeleton.
    if (![0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24].includes(index)) continue;
    ctx.beginPath();
    ctx.arc(point.x * overlay.width, point.y * overlay.height, Math.max(4, overlay.width / 200), 0, Math.PI * 2);
    ctx.fillStyle = index <= 8 ? "#829dff" : warning ? "#ff6979" : "#41d6a4";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#071321";
    ctx.stroke();
  }
}

function handleFrame(points, now) {
  const features = points ? getPostureFeatures(points) : null;
  const poseValid = features !== null;
  calibrateBtn.disabled = !poseValid || calibration !== null;
  warningBanner.hidden = true;
  landmarksCount.textContent = points ? `${points.filter(visible).length} landmarks` : "0 landmarks";

  if (!poseValid) {
    warningStart = null;
    smoothScore = null;
    setScore(null);
    timerText.textContent = "Move into frame so your head and shoulders are visible.";
    setStatus(null, "Looking for pose", "Make sure your head and shoulders are visible to the camera.");
    drawPose(points, false);
    return;
  }

  if (calibration) {
    calibration.samples.push(features);
    const elapsed = now - calibration.start;
    setStatus(null, "Calibrating…", "Hold your preferred upright position for a moment.");
    timerText.textContent = `Capturing reference: ${Math.min(100, Math.round(elapsed / 1500 * 100))}%`;
    setScore(null);
    if (elapsed >= 1500 && calibration.samples.length >= 8) {
      baseline = averageFeatures(calibration.samples);
      calibration = null;
      warningStart = null;
      smoothScore = null;
      calibrateBtn.disabled = false;
      setStatus("good", "Reference saved", "Now lean forward or sideways to test posture detection.");
      timerText.textContent = "Monitoring for sustained deviation";
    }
    drawPose(points, false);
    return;
  }

  if (!baseline) {
    setStatus(null, "Ready to calibrate", "Sit in your preferred upright position, then press Calibrate Posture.");
    timerText.textContent = "No posture reference saved";
    setScore(null);
    drawPose(points, false);
    return;
  }

  const rawScore = calculateScore(features, baseline);
  smoothScore = smoothScore === null ? rawScore : 0.76 * smoothScore + 0.24 * rawScore;
  setScore(smoothScore);

  // Higher sensitivity means a smaller deviation is needed for a warning.
  const thresholds = { 1: 58, 2: 72, 3: 83 };
  const threshold = thresholds[Number(sensitivitySlider.value)];
  const delay = Number(delaySlider.value) * 1000;
  const outsideReference = smoothScore < threshold;

  if (!outsideReference) {
    warningStart = null;
    setStatus("good", "Posture looks good", "Your current position is close to the calibrated reference.");
    timerText.textContent = "No sustained deviation detected";
  } else {
    if (warningStart === null) warningStart = now;
    const elapsed = now - warningStart;
    if (elapsed >= delay) {
      warningBanner.hidden = false;
      setStatus("warning", "Adjust your posture", "You have been outside the reference position for a sustained period.");
      timerText.textContent = `Deviation detected for ${(elapsed / 1000).toFixed(1)}s`;
    } else {
      setStatus("drifting", "Posture changing", "Waiting to see whether this is a brief movement or prolonged deviation.");
      timerText.textContent = `Warning in ${Math.max(0, (delay - elapsed) / 1000).toFixed(1)}s if this continues`;
    }
  }
  drawPose(points, !warningBanner.hidden);
}

function renderLoop(now) {
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    try {
      const result = poseLandmarker.detectForVideo(video, now);
      handleFrame(result.landmarks[0] ?? null, now);
    } catch (error) {
      console.error("Pose detection error:", error);
      cameraMessage.hidden = false;
      cameraMessage.textContent = "Pose detection stopped. Refresh the page to restart.";
      return;
    }

    frameCount++;
    if (now - fpsWindowStart > 1000) {
      fpsLabel.textContent = `${(frameCount * 1000 / (now - fpsWindowStart)).toFixed(0)} FPS`;
      frameCount = 0;
      fpsWindowStart = now;
    }
  }
  requestAnimationFrame(renderLoop);
}

async function startCamera() {
  startBtn.disabled = true;
  startBtn.textContent = "Starting…";
  cameraMessage.hidden = false;
  cameraMessage.textContent = "Loading pose estimation model…";

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("This browser cannot access the camera. Use Chrome or Safari at http://localhost:8000.");
    }
    // Load the browser SDK on demand, so network failures can be shown in the UI.
    const { FilesetResolver, PoseLandmarker } = await import(visionBundleUrl);
    const vision = await FilesetResolver.forVisionTasks(wasmUrl);
    const options = {
      baseOptions: { modelAssetPath: modelUrl, delegate: "GPU" },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    };

    try {
      poseLandmarker = await PoseLandmarker.createFromOptions(vision, options);
    } catch (gpuError) {
      console.warn("GPU delegate unavailable; trying CPU:", gpuError);
      options.baseOptions.delegate = "CPU";
      poseLandmarker = await PoseLandmarker.createFromOptions(vision, options);
    }

    cameraMessage.textContent = "Waiting for camera permission…";
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 540 } }
    });
    video.srcObject = stream;
    await video.play();
    cameraStage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    placeholder.hidden = true;
    cameraMessage.hidden = true;
    startBtn.textContent = "Camera running";
    lastFrameTime = performance.now();
    fpsWindowStart = lastFrameTime;
    requestAnimationFrame(renderLoop);
  } catch (error) {
    console.error("Could not start camera:", error);
    cameraMessage.textContent = `Could not start: ${error.message || String(error)}`;
    startBtn.disabled = false;
    startBtn.textContent = "Try again";
    setStatus(null, "Camera unavailable", "Check camera permission, internet access, and the browser console.");
  }
}

startBtn.addEventListener("click", startCamera);
calibrateBtn.addEventListener("click", () => {
  calibration = { start: performance.now(), samples: [] };
  baseline = null;
  warningStart = null;
  smoothScore = null;
  warningBanner.hidden = true;
  calibrateBtn.disabled = true;
});
delaySlider.addEventListener("input", () => {
  delayValue.textContent = `${Number(delaySlider.value).toFixed(1)}s`;
});
sensitivitySlider.addEventListener("input", () => {
  sensitivityValue.textContent = ({1:"Relaxed", 2:"Normal", 3:"Sensitive"})[Number(sensitivitySlider.value)];
});
