# PupilTouch — MacBook Pupil Gaze & Lighting-Aware Touch Demo

Live Demo (Cloudflare Workers): **https://pupil-touch-demo.td-sedov.workers.dev**

A zero-dependency web application that explores replacing (or augmenting) a touchscreen on MacBooks using real-time webcam pupil tracking, a mandatory room-lighting baseline before every session, continuous ambient light drift monitoring, and multi-dot gaze calibration.

## Key Features

1. **Mandatory Startup Camera & Room Lighting Baseline**
   - Probes webcam (`getUserMedia`), display touch capabilities (`maxTouchPoints`), and hardware `AmbientLightSensor` (falling back transparently to real-time optical camera photometry on macOS browsers).
   - Locks a fresh default room lighting baseline on every open (measuring face brightness, left/right glare asymmetry, contrast quality, and color warmth) before allowing calibration or pointing measurements.
   - Continuously watches ambient lighting during calibration and live use, alerting you with a one-click re-baseline whenever room light shifts.
2. **Multi-Dot Calibration (5 / 9 / 13 Dots)**
   - Uses Timm & Barth (2011) radial-gradient sub-pixel pupil localization with corneal glint suppression and adaptive per-eye contrast gain.
   - Rejects blink frames and MAD outliers, then fits a Z-score Ridge Regression model with Leave-One-Dot-Out cross-validation to select optimal feature complexity and regularization (`λ`).
3. **Gaze-Touch Demo Screen**
   - Floating `OneEuroFilter2D`-smoothed gaze circle tracks where you look with low fixation jitter and crisp saccade tracking.
   - Supports **Dwell-to-Tap**, **Spacebar tap**, optional **Double-Blink tap**, and **Refine on Click**, across a Point & Target Arena and MacBook Touch Controls.
   - Includes a pixel-level **Virtual Camera Simulator** with switchable room-lighting presets (*Even Daylight*, *Dim Night Room*, *Left Window Glare*, *Warm Desk Lamp*, *Harsh Backlight*) that runs through the exact same computer-vision and lighting-drift pipeline.

## Project Structure

- `public/index.html`, `public/styles.css`, `public/_headers` — Frontend app shell, light/dark adaptive styling, and camera/sensor `Permissions-Policy` headers.
- `public/src/vision.js` — Optical photometry, `LightingBaselineManager`, `detectPupilInROI`, `PupilTracker`, and `SyntheticCameraFeed`.
- `public/src/calibration.js` — `GazeCalibrator` (LODO-CV Ridge Regression) and `OneEuroFilter2D`.
- `public/src/app.js` — 3-step interactive application controller.
- `worker.js` — Cloudflare Worker serving static assets via `ASSETS` binding + `/api/health`.
- `tests/engine.test.mjs` — Automated Node.js unit tests for pupil localization, lighting drift, calibration accuracy, blink detection, and smoothing.

## Local Development & Tests

```bash
# Run CV & calibration unit tests
npm test

# Serve locally on http://localhost:8000 (for native webcam testing)
npm run dev
```
