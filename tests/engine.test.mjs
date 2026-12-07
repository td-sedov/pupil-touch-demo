import test from 'node:test';
import assert from 'node:assert/strict';

import {
  analyzeFrameLighting,
  LightingBaselineManager,
  detectPupilInROI,
  rgbaToGray,
  PupilTracker,
} from '../public/src/vision.js';
import {
  CALIBRATION_LAYOUTS,
  extractGazeFeatures,
  filterOutlierSamples,
  GazeCalibrator,
  OneEuroFilter2D,
} from '../public/src/calibration.js';

/**
 * Helper: synthesize a realistic 320x240 RGBA face frame in pure JS (no Canvas needed)
 * so we can test the entire computer vision pipeline deterministically in Node.
 */
function renderPureSyntheticFace({
  width = 320,
  height = 240,
  gazeX = 0.5,
  gazeY = 0.5,
  lumaScale = 1.0,
  leftShade = 1.0,
  rightShade = 1.0,
  warmR = 1.0,
  warmB = 1.0,
  blinking = false,
  glint = true,
} = {}) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  const cx = width * 0.5;
  const cy = height * 0.49;
  const faceRx = width * 0.195;
  const faceRy = height * 0.31;

  const eyeY = cy - faceRy * 0.24;
  const eyeSpan = faceRx * 0.42;
  const lx = cx - eyeSpan;
  const rx = cx + eyeSpan;
  const eyeRx = 14.5;
  const eyeRy = blinking ? 1.4 : 7.8;

  const pShiftX = (gazeX - 0.5) * 11.5;
  const pShiftY = (gazeY - 0.5) * 5.2;

  const clamp255 = (v) => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const sideT = x / width;
      const shade = (leftShade * (1 - sideT) + rightShade * sideT) * lumaScale;

      // Default room background
      let r = 148 * shade * warmR;
      let g = 148 * shade;
      let b = 148 * shade * warmB;

      // Face oval
      const fx = (x - cx) / faceRx;
      const fy = (y - cy) / faceRy;
      if (fx * fx + fy * fy <= 1.0) {
        r = 212 * shade * warmR;
        g = 172 * shade;
        b = 144 * shade * warmB;

        // Check left or right eye
        for (const ex of [lx, rx]) {
          const exn = (x - ex) / eyeRx;
          const eyn = (y - eyeY) / eyeRy;
          if (exn * exn + eyn * eyn <= 1.0) {
            if (blinking) {
              r = 165 * shade * warmR;
              g = 132 * shade;
              b = 112 * shade * warmB;
            } else {
              // Sclera
              r = 234 * shade * warmR;
              g = 234 * shade;
              b = 234 * shade * warmB;

              const px = ex + pShiftX;
              const py = eyeY + pShiftY;
              const dist = Math.hypot(x - px, y - py);
              if (dist <= 5.6) {
                // Iris
                r = 56 * shade * warmR;
                g = 44 * shade;
                b = 36 * shade * warmB;
              }
              if (dist <= 3.0) {
                // Pupil
                r = 14 * shade;
                g = 14 * shade;
                b = 16 * shade;
              }
              if (glint && Math.hypot(x - (px - 1.3), y - (py - 1.3)) <= 1.1) {
                // Corneal reflection glint
                r = 250;
                g = 250;
                b = 250;
              }
            }
          }
        }
      }

      const idx = (y * width + x) * 4;
      rgba[idx] = clamp255(r);
      rgba[idx + 1] = clamp255(g);
      rgba[idx + 2] = clamp255(b);
      rgba[idx + 3] = 255;
    }
  }

  return {
    rgba,
    trueLeftPupil: { x: lx + pShiftX, y: eyeY + pShiftY },
    trueRightPupil: { x: rx + pShiftX, y: eyeY + pShiftY },
  };
}

test('Timm & Barth detectPupilInROI tracks pupil sub-pixel position with corneal glint & varying lighting', () => {
  const cases = [
    { gazeX: 0.2, gazeY: 0.3, lumaScale: 1.0, label: 'upper-left daylight' },
    { gazeX: 0.85, gazeY: 0.75, lumaScale: 1.0, label: 'lower-right daylight' },
    { gazeX: 0.5, gazeY: 0.5, lumaScale: 0.48, label: 'center dim room' },
    { gazeX: 0.75, gazeY: 0.25, lumaScale: 1.15, leftShade: 1.25, rightShade: 0.65, label: 'uneven side glare' },
  ];

  for (const tc of cases) {
    const { rgba, trueLeftPupil, trueRightPupil } = renderPureSyntheticFace(tc);
    const gray = rgbaToGray(rgba, 320, 240);

    const leftROI = { x: 105, y: 80, w: 40, h: 24 };
    const rightROI = { x: 175, y: 80, w: 40, h: 24 };

    const leftRes = detectPupilInROI(gray, 320, 240, leftROI, {
      gamma: tc.lumaScale < 0.7 ? 0.75 : 1.0,
    });
    const rightRes = detectPupilInROI(gray, 320, 240, rightROI, {
      gamma: tc.lumaScale < 0.7 ? 0.75 : 1.0,
    });

    const errL = Math.hypot(leftRes.frameX - trueLeftPupil.x, leftRes.frameY - trueLeftPupil.y);
    const errR = Math.hypot(rightRes.frameX - trueRightPupil.x, rightRes.frameY - trueRightPupil.y);

    assert.ok(errL < 2.2, `${tc.label} left pupil error too high: ${errL.toFixed(2)}px`);
    assert.ok(errR < 2.2, `${tc.label} right pupil error too high: ${errR.toFixed(2)}px`);
    assert.ok(leftRes.confidence > 0.45, `${tc.label} left confidence too low: ${leftRes.confidence}`);
  }
});

test('Lighting photometry & LightingBaselineManager detects room brightness & glare shifts cleanly', () => {
  const mgr = new LightingBaselineManager({ sampleTarget: 10, sustainMs: 800 });

  // 1. Capture startup baseline under even daylight
  const baseFrame = renderPureSyntheticFace({ lumaScale: 1.0 }).rgba;
  let cap;
  for (let i = 0; i < 10; i++) {
    const m = analyzeFrameLighting(baseFrame, 320, 240);
    cap = mgr.addBaselineSample(m);
  }
  assert.equal(cap.complete, true);
  assert.equal(cap.baseline.status, 'optimal');

  // 2. Stable frames should NOT trigger rebaseline
  let evalStable;
  for (let i = 0; i < 12; i++) {
    evalStable = mgr.monitor(analyzeFrameLighting(baseFrame, 320, 240), 1000 + i * 100);
  }
  assert.equal(evalStable.state, 'stable');
  assert.equal(evalStable.needsRebaseline, false);

  // 3. Dim room lighting change MUST trigger sustained rebaseline alert
  const dimFrame = renderPureSyntheticFace({ lumaScale: 0.42 }).rgba;
  let evalDim;
  for (let i = 0; i < 30; i++) {
    evalDim = mgr.monitor(analyzeFrameLighting(dimFrame, 320, 240), 3000 + i * 100);
  }
  assert.equal(evalDim.state, 'changed');
  assert.equal(evalDim.needsRebaseline, true);
  assert.ok(evalDim.driftPct >= 26, `expected driftPct >= 26, got ${evalDim.driftPct}`);

  // 4. Side glare shift also detected when starting from even baseline
  const mgr2 = new LightingBaselineManager({ sampleTarget: 8, sustainMs: 600 });
  for (let i = 0; i < 8; i++) {
    mgr2.addBaselineSample(analyzeFrameLighting(baseFrame, 320, 240));
  }
  const glareFrame = renderPureSyntheticFace({ leftShade: 1.35, rightShade: 0.55 }).rgba;
  let evalGlare;
  for (let i = 0; i < 30; i++) {
    evalGlare = mgr2.monitor(analyzeFrameLighting(glareFrame, 320, 240), 5000 + i * 100);
  }
  assert.equal(evalGlare.needsRebaseline, true);
  assert.match(evalGlare.reason, /left|glare|light/i);
});

test('End-to-end PupilTracker + 9-Point GazeCalibrator achieves low screen error', () => {
  const tracker = new PupilTracker();
  const calibrator = new GazeCalibrator();

  // Warm up tracker face box on center frame
  const warmup = renderPureSyntheticFace({ gazeX: 0.5, gazeY: 0.5 }).rgba;
  const baselineLighting = analyzeFrameLighting(warmup, 320, 240);
  for (let i = 0; i < 8; i++) {
    tracker.processFrame(warmup, 320, 240, { ...baselineLighting, gamma: 1.0, leftEyeGain: 1.0, rightEyeGain: 1.0 }, 1000 + i * 33);
  }

  // Record 9 calibration dots using the real CV tracker!
  const layout = CALIBRATION_LAYOUTS.standard9;
  let t = 2000;
  for (const dot of layout) {
    const samples = [];
    for (let s = 0; s < 10; s++) {
      const jitterX = (s % 3 - 1) * 0.008;
      const jitterY = (Math.floor(s / 3) - 1) * 0.008;
      const { rgba } = renderPureSyntheticFace({
        gazeX: dot.nx + jitterX,
        gazeY: dot.ny + jitterY,
      });
      const tr = tracker.processFrame(
        rgba,
        320,
        240,
        { ...baselineLighting, gamma: 1.0, leftEyeGain: 1.0, rightEyeGain: 1.0 },
        t
      );
      t += 33;
      samples.push(extractGazeFeatures(tr));
    }
    // Inject 1 deliberate bad outlier sample to verify MAD filtering rejects it
    samples.push([0.99, -0.99, 0, 0, 0, 0, 0, 0.98, 0.98, -0.98]);
    const keptCount = calibrator.recordDot(dot.id, dot.nx, dot.ny, samples);
    assert.ok(keptCount <= 10, `MAD filter should drop deliberate outlier (kept ${keptCount})`);
  }

  const report = calibrator.train();
  assert.ok(report, 'Calibration report should be produced');
  assert.ok(
    report.cvErrorPct < 12,
    `Leave-one-dot-out CV error should be < 12%, got ${report.cvErrorPct}%`
  );

  // Predict held-out test point (0.28, 0.72)
  const testFrame = renderPureSyntheticFace({ gazeX: 0.28, gazeY: 0.72 }).rgba;
  const trTest = tracker.processFrame(
    testFrame,
    320,
    240,
    { ...baselineLighting, gamma: 1.0, leftEyeGain: 1.0, rightEyeGain: 1.0 },
    t + 50
  );
  const pred = calibrator.predict(extractGazeFeatures(trTest));
  const distErr = Math.hypot(pred.nx - 0.28, pred.ny - 0.72);
  assert.ok(
    distErr < 0.1,
    `Predicted (${pred.nx.toFixed(2)}, ${pred.ny.toFixed(2)}) too far from (0.28, 0.72): err=${distErr.toFixed(3)}`
  );
});

test('Blink detection triggers cleanly on closed eyelids', () => {
  const tracker = new PupilTracker();
  const open = renderPureSyntheticFace({ gazeX: 0.5, gazeY: 0.5, blinking: false }).rgba;
  const closed = renderPureSyntheticFace({ gazeX: 0.5, gazeY: 0.5, blinking: true }).rgba;

  let t = 1000;
  for (let i = 0; i < 15; i++) {
    const r = tracker.processFrame(open, 320, 240, null, t);
    assert.equal(r.isBlink, false);
    t += 33;
  }

  const blinkFrame = tracker.processFrame(closed, 320, 240, null, t);
  assert.equal(blinkFrame.isBlink, true, 'Closed eye frame should be flagged as blink');
});

test('OneEuroFilter2D damps steady jitter and tracks fast saccades', () => {
  const filter = new OneEuroFilter2D(1.1, 0.12);
  // Steady fixation around 0.5 with ±0.03 noise
  let maxDev = 0;
  let t = 0;
  for (let i = 0; i < 40; i++) {
    const noise = i % 2 === 0 ? 0.03 : -0.03;
    const out = filter.filter(0.5 + noise, 0.5 - noise, t);
    if (i > 10) {
      maxDev = Math.max(maxDev, Math.abs(out.x - 0.5));
    }
    t += 33;
  }
  assert.ok(maxDev < 0.015, `Expected jitter attenuation < 0.015, got ${maxDev.toFixed(4)}`);

  // Fast saccade to 0.9 — should reach near target quickly within 6 frames (~200ms)
  let out;
  for (let i = 0; i < 6; i++) {
    out = filter.filter(0.9, 0.2, t);
    t += 33;
  }
  assert.ok(out.x > 0.78, `Expected fast saccade convergence > 0.78, got ${out.x.toFixed(3)}`);
});
