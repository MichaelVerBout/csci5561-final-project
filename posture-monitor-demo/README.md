# Vision-Based Posture Monitoring — Class Demo

A small browser-based demonstration of live pose keypoint detection, user-specific posture calibration, and warnings after a sustained departure from the calibration position.

## Run on your Mac

1. Unzip this folder.
2. Open Terminal and change into the `posture-monitor-demo` folder.
3. Run:

   ```bash
   python3 -m http.server 8000
   ```

4. Open **http://localhost:8000** in **Chrome** (recommended; Safari should also work).
5. Click **Start camera**, allow the webcam, and wait for the keypoints to appear.
6. Sit in your preferred upright position and click **Calibrate posture**. Hold still for about 1.5 seconds.
7. Lean or slouch for about 2 seconds. The interface should turn red and show a warning. Return to your reference position to clear it.

Press `Ctrl+C` in Terminal to stop the local server. Close the browser tab to stop webcam capture.

### If something doesn't work

- **No camera:** Allow camera access for the browser under macOS System Settings → Privacy & Security → Camera, and approve the website permission prompt. Close apps using the same webcam.
- **Nothing loads:** The first load requires internet access for the MediaPipe browser package and model. Keep a connection during the classroom demonstration.
- **No keypoints:** Sit far enough away for your head and shoulders to fit on screen, with adequate lighting.
- **Warning too hard/easy to trigger:** Adjust **Detection sensitivity** and **Time before warning**. The demo intentionally uses basic heuristic thresholds that have not been validated.
- **Another service already uses port 8000:** Run `python3 -m http.server 8001` and use `http://localhost:8001` instead.
- **Troubleshooting:** Open Chrome DevTools (View → Developer → JavaScript Console) to see network or webcam errors.

## What this demo does

- **MediaPipe Pose Landmarker (pretrained):** Detects up to 33 body landmarks from webcam video, running entirely in the browser.
- **Our prototype:** Captures a personalized posture reference from ~1.5 seconds of frames; compares normalized head/shoulder/optional hip measurements to that reference; smooths the resulting score; activates a warning after a sustained deviation.
- **Output:** Keypoint visualization, approximate reference-similarity score, warning state, and live frame rate.

The percentage is an approximate **similarity to the calibration pose**, not a medically meaningful posture score. Different camera angles and occlusion can cause false classifications. Calibrate again after changing the camera position.

## Relationship to the project paper

This is an **intermediate progress demo**, *not* a reproduction or integration of the ACM paper's trained ViTPose + MLP approach. It follows the same general keypoint-based classification direction, but uses MediaPipe keypoints and a simple custom heuristic for immediate browser compatibility.

Next steps: run and compare the published method on our own recorded data, test different classifiers and calibration approaches, and evaluate false warnings and detection latency. The recent published method must be run on our own video as required by the assignment.

- Dibenedetto et al., “Human Pose Estimation for Explainable Corrective Feedbacks in Office Spaces,” ACM UMAP Adjunct 2024: https://doi.org/10.1145/3631700.3665184
- Paper code: https://github.com/GaetanoDibenedetto/Explainable-Corrective-Feedbacks
- Google MediaPipe Pose Landmarker documentation: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
- MediaPipe Tasks Vision browser package: https://www.npmjs.com/package/@mediapipe/tasks-vision

No user footage is recorded or uploaded by this demo. The browser downloads model resources from Google's public model hosting and JavaScript/WASM from jsDelivr; pose inference runs locally after loading.
