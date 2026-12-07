/**
 * Vision, Optical Photometry, Adaptive Lighting Baseline,
 * Timm & Barth Sub-Pixel Pupil Detector, and Synthetic Camera Simulator.
 * Pure vanilla ES module — zero external dependencies.
 */

export const FRAME_W = 320;
export const FRAME_H = 240;

const PATCH_W = 36;
const PATCH_H = 22;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function median(arr) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) * 0.5;
}

/**
 * Analyze room & face lighting directly from a webcam RGBA frame,
 * optionally enriched by hardware AmbientLightSensor lux readings.
 */
export function analyzeFrameLighting(rgba, width, height, hardwareLux = null) {
  const step = 2;
  let totalLuma = 0;
  let totalCount = 0;
  let overexposed = 0;
  let underexposed = 0;

  let faceLumaSum = 0;
  let faceLumaSqSum = 0;
  let faceCount = 0;
  let leftSum = 0;
  let leftCount = 0;
  let rightSum = 0;
  let rightCount = 0;
  let rSum = 0;
  let bSum = 0;

  const fx0 = Math.floor(width * 0.24);
  const fx1 = Math.floor(width * 0.76);
  const fy0 = Math.floor(height * 0.14);
  const fy1 = Math.floor(height * 0.78);
  const fMidX = Math.floor(width * 0.5);

  for (let y = 0; y < height; y += step) {
    const inFaceY = y >= fy0 && y <= fy1;
    const rowOffset = y * width * 4;
    for (let x = 0; x < width; x += step) {
      const i = rowOffset + x * 4;
      const r = rgba[i];
      const g = rgba[i + 1];
      const b = rgba[i + 2];
      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

      totalLuma += luma;
      totalCount++;
      if (luma > 240) overexposed++;
      if (luma < 22) underexposed++;

      if (inFaceY && x >= fx0 && x <= fx1) {
        faceLumaSum += luma;
        faceLumaSqSum += luma * luma;
        faceCount++;
        rSum += r;
        bSum += b;
        if (x < fMidX) {
          leftSum += luma;
          leftCount++;
        } else {
          rightSum += luma;
          rightCount++;
        }
      }
    }
  }

  const meanLuma = totalCount ? totalLuma / totalCount : 0;
  const faceLuma = faceCount ? faceLumaSum / faceCount : meanLuma;
  const faceVar = faceCount
    ? Math.max(0, faceLumaSqSum / faceCount - faceLuma * faceLuma)
    : 0;
  const contrastStd = Math.sqrt(faceVar);

  const leftLuma = leftCount ? leftSum / leftCount : faceLuma;
  const rightLuma = rightCount ? rightSum / rightCount : faceLuma;
  const lrBalance = (rightLuma - leftLuma) / Math.max(25, faceLuma);

  const overexposedPct = totalCount ? (overexposed / totalCount) * 100 : 0;
  const underexposedPct = totalCount ? (underexposed / totalCount) * 100 : 0;
  const warmth = bSum > 1 ? rSum / bSum : 1.0;

  const estLux = Math.round(
    clamp(6 * Math.pow(Math.max(1, meanLuma) / 18, 2.15), 2, 2400)
  );
  const effectiveLux =
    typeof hardwareLux === 'number' && Number.isFinite(hardwareLux)
      ? Math.round(hardwareLux)
      : estLux;

  // Classify room illumination quality for pupil tracking
  let status = 'optimal';
  let label = 'Even Lighting';
  let advisory = 'Balanced room light — ideal contrast for pupil tracking.';
  let score = 95;

  if (faceLuma < 52 || underexposedPct > 55) {
    status = 'dim';
    label = 'Low Light';
    advisory =
      'Room is dim. Raise MacBook screen brightness or turn on a front light for sharper pupil edges.';
    score = clamp(Math.round((faceLuma / 55) * 58), 18, 58);
  } else if (overexposedPct > 16 || faceLuma > 220) {
    status = 'bright';
    label = 'Harsh / Backlit';
    advisory =
      'Strong glare or bright backlight detected. Angle away from windows behind you.';
    score = clamp(Math.round(82 - overexposedPct * 1.4), 25, 68);
  } else if (Math.abs(lrBalance) >= 0.2) {
    status = 'uneven';
    label = lrBalance < 0 ? 'Left-Side Glare' : 'Right-Side Glare';
    advisory = `Light is stronger on the ${
      lrBalance < 0 ? 'left' : 'right'
    } side of your face. Per-eye gain compensation is active.`;
    score = clamp(Math.round(88 - Math.abs(lrBalance) * 95), 42, 78);
  } else if (contrastStd < 16) {
    status = 'low-contrast';
    label = 'Low Contrast';
    advisory = 'Face contrast is flat — ensure camera lens is clean and clear.';
    score = 62;
  } else {
    const lumaPenalty = Math.abs(faceLuma - 130) * 0.14;
    const balancePenalty = Math.abs(lrBalance) * 45;
    score = clamp(Math.round(98 - lumaPenalty - balancePenalty), 72, 99);
  }

  return {
    meanLuma,
    faceLuma,
    leftLuma,
    rightLuma,
    lrBalance,
    contrastStd,
    overexposedPct,
    underexposedPct,
    warmth,
    estLux,
    hardwareLux,
    effectiveLux,
    status,
    label,
    advisory,
    score,
  };
}

/**
 * Manages the mandatory startup lighting baseline and continuous drift watchdog.
 * Never persists an old session's baseline across app launches.
 */
export class LightingBaselineManager {
  constructor(options = {}) {
    this.sampleTarget = options.sampleTarget ?? 28;
    this.warnThreshold = options.warnThreshold ?? 0.16;
    this.alertThreshold = options.alertThreshold ?? 0.26;
    this.sustainMs = options.sustainMs ?? 1100;

    this.reset();
  }

  reset() {
    this.samples = [];
    this.baseline = null;
    this.smoothed = null;
    this.driftHighSince = null;
    this.lastEvaluation = {
      hasBaseline: false,
      driftPct: 0,
      state: 'uncalibrated',
      reason: 'Default lighting baseline required before measurement.',
      needsRebaseline: false,
    };
  }

  startSampling() {
    this.samples = [];
    this.driftHighSince = null;
  }

  /**
   * Push a lighting reading during baseline capture.
   * Returns { progress, complete, baseline }.
   */
  addBaselineSample(metrics) {
    this.samples.push(metrics);
    const progress = clamp(this.samples.length / this.sampleTarget, 0, 1);

    if (this.samples.length >= this.sampleTarget) {
      const meanLuma = median(this.samples.map((s) => s.meanLuma));
      const faceLuma = median(this.samples.map((s) => s.faceLuma));
      const lrBalance = median(this.samples.map((s) => s.lrBalance));
      const contrastStd = median(this.samples.map((s) => s.contrastStd));
      const warmth = median(this.samples.map((s) => s.warmth));
      const estLux = Math.round(median(this.samples.map((s) => s.estLux)));
      const hwSamples = this.samples
        .map((s) => s.hardwareLux)
        .filter((v) => typeof v === 'number' && Number.isFinite(v));
      const hardwareLux = hwSamples.length ? Math.round(median(hwSamples)) : null;

      // Adaptive gamma & per-eye gain derived from locked room lighting
      const gamma =
        faceLuma < 78 ? 0.72 : faceLuma > 188 ? 1.24 : clamp(1.0 + (faceLuma - 128) / 260, 0.82, 1.18);
      const leftEyeGain = clamp(1.0 - lrBalance * 0.45, 0.75, 1.35);
      const rightEyeGain = clamp(1.0 + lrBalance * 0.45, 0.75, 1.35);

      const representative = this.samples[this.samples.length - 1];
      this.baseline = {
        capturedAt: Date.now(),
        meanLuma,
        faceLuma,
        lrBalance,
        contrastStd,
        warmth,
        estLux,
        hardwareLux,
        effectiveLux: hardwareLux ?? estLux,
        status: representative.status,
        label: representative.label,
        advisory: representative.advisory,
        score: representative.score,
        gamma,
        leftEyeGain,
        rightEyeGain,
      };
      this.smoothed = { ...this.baseline };
      this.driftHighSince = null;
      this.lastEvaluation = {
        hasBaseline: true,
        driftPct: 0,
        state: 'stable',
        reason: 'Room lighting matches locked baseline.',
        needsRebaseline: false,
      };
      return { progress: 1, complete: true, baseline: this.baseline };
    }

    return { progress, complete: false, baseline: null };
  }

  /**
   * Update continuous drift monitor on every frame after baseline is locked.
   */
  monitor(currentMetrics, nowMs = Date.now()) {
    if (!this.baseline) {
      return this.lastEvaluation;
    }

    const alpha = 0.12;
    if (!this.smoothed) {
      this.smoothed = { ...currentMetrics };
    } else {
      this.smoothed = {
        meanLuma: this.smoothed.meanLuma + alpha * (currentMetrics.meanLuma - this.smoothed.meanLuma),
        faceLuma: this.smoothed.faceLuma + alpha * (currentMetrics.faceLuma - this.smoothed.faceLuma),
        lrBalance: this.smoothed.lrBalance + alpha * (currentMetrics.lrBalance - this.smoothed.lrBalance),
        contrastStd:
          this.smoothed.contrastStd + alpha * (currentMetrics.contrastStd - this.smoothed.contrastStd),
        warmth: this.smoothed.warmth + alpha * (currentMetrics.warmth - this.smoothed.warmth),
        hardwareLux:
          typeof currentMetrics.hardwareLux === 'number'
            ? typeof this.smoothed.hardwareLux === 'number'
              ? this.smoothed.hardwareLux + alpha * (currentMetrics.hardwareLux - this.smoothed.hardwareLux)
              : currentMetrics.hardwareLux
            : null,
      };
    }

    const b = this.baseline;
    const c = this.smoothed;

    const dMean = (c.meanLuma - b.meanLuma) / Math.max(26, b.meanLuma);
    const dFace = (c.faceLuma - b.faceLuma) / Math.max(26, b.faceLuma);
    const dBalance = c.lrBalance - b.lrBalance;
    const dWarmth = (c.warmth - b.warmth) / Math.max(0.45, b.warmth);

    let dHardwareLux = 0;
    if (typeof b.hardwareLux === 'number' && typeof c.hardwareLux === 'number') {
      dHardwareLux = Math.abs(Math.log2((c.hardwareLux + 10) / (b.hardwareLux + 10))) * 0.65;
    }

    const components = [
      {
        mag: Math.abs(dFace),
        msg:
          dFace > 0
            ? `Face illumination grew ${Math.round(Math.abs(dFace) * 100)}% brighter`
            : `Face illumination dropped ${Math.round(Math.abs(dFace) * 100)}% darker`,
      },
      {
        mag: Math.abs(dMean),
        msg:
          dMean > 0
            ? `Room lighting increased by ${Math.round(Math.abs(dMean) * 100)}%`
            : `Room lighting dimmed by ${Math.round(Math.abs(dMean) * 100)}%`,
      },
      {
        mag: Math.abs(dBalance) * 2.1,
        msg:
          dBalance < 0
            ? 'New glare or light shifted onto the left side'
            : 'New glare or light shifted onto the right side',
      },
      {
        mag: Math.abs(dWarmth) * 0.85,
        msg:
          dWarmth > 0
            ? 'Light color shifted warmer (indoor lamp)'
            : 'Light color shifted cooler (daylight / screen)',
      },
      {
        mag: dHardwareLux,
        msg: 'Hardware ambient light sensor reported a room brightness jump',
      },
    ];

    components.sort((a, bComp) => bComp.mag - a.mag);
    const dominant = components[0];
    const driftScore = dominant.mag;
    const driftPct = clamp(Math.round(driftScore * 100), 0, 100);

    let state = 'stable';
    let needsRebaseline = false;
    let reason = 'Room lighting matches locked baseline.';

    if (driftScore >= this.alertThreshold) {
      if (this.driftHighSince === null) {
        this.driftHighSince = nowMs;
      }
      const elapsed = nowMs - this.driftHighSince;
      if (elapsed >= this.sustainMs) {
        state = 'changed';
        needsRebaseline = true;
        reason = `${dominant.msg} — re-baseline recommended before measuring.`;
      } else {
        state = 'shifting';
        reason = `${dominant.msg} — confirming ambient change…`;
      }
    } else if (driftScore >= this.warnThreshold) {
      this.driftHighSince = null;
      state = 'shifting';
      reason = `${dominant.msg}.`;
    } else {
      this.driftHighSince = null;
    }

    this.lastEvaluation = {
      hasBaseline: true,
      driftPct,
      driftScore,
      state,
      reason,
      needsRebaseline,
    };
    return this.lastEvaluation;
  }
}

/**
 * Convert RGBA frame into grayscale Uint8Array (BT.709).
 */
export function rgbaToGray(rgba, width, height, outBuffer = null) {
  const len = width * height;
  const gray = outBuffer && outBuffer.length === len ? outBuffer : new Uint8Array(len);
  for (let i = 0, p = 0; i < len; i++, p += 4) {
    gray[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
  }
  return gray;
}

/**
 * Timm & Barth (2011) gradient-based sub-pixel pupil/iris center localization.
 * Robust across illumination changes because it relies on normalized radial gradient vectors.
 */
export function detectPupilInROI(gray, frameW, frameH, roi, options = {}) {
  const gamma = options.gamma ?? 1.0;
  const eyeGain = options.eyeGain ?? 1.0;
  const W = PATCH_W;
  const H = PATCH_H;
  const size = W * H;

  const patch = new Float32Array(size);
  const rx = clamp(roi.x, 0, frameW - 2);
  const ry = clamp(roi.y, 0, frameH - 2);
  const rw = clamp(roi.w, 6, frameW - rx - 1);
  const rh = clamp(roi.h, 6, frameH - ry - 1);

  // 1. Bilinear resample ROI -> 36x22 patch with baseline gamma & gain compensation
  for (let py = 0; py < H; py++) {
    const sy = ry + (py / (H - 1)) * rh;
    const y0 = sy | 0;
    const y1 = Math.min(y0 + 1, frameH - 1);
    const fy = sy - y0;
    const row0 = y0 * frameW;
    const row1 = y1 * frameW;

    for (let px = 0; px < W; px++) {
      const sx = rx + (px / (W - 1)) * rw;
      const x0 = sx | 0;
      const x1 = Math.min(x0 + 1, frameW - 1);
      const fx = sx - x0;

      const v00 = gray[row0 + x0];
      const v10 = gray[row0 + x1];
      const v01 = gray[row1 + x0];
      const v11 = gray[row1 + x1];

      const raw =
        (v00 * (1 - fx) + v10 * fx) * (1 - fy) +
        (v01 * (1 - fx) + v11 * fx) * fy;

      const gained = clamp(raw * eyeGain, 0, 255);
      const corrected =
        gamma === 1.0 ? gained : Math.pow(gained / 255, gamma) * 255;
      patch[py * W + px] = corrected;
    }
  }

  // 2. Corneal specular glint suppression (bright pinpoints inside dark pupil)
  const deglinted = new Float32Array(patch);
  for (let y = 2; y < H - 2; y++) {
    for (let x = 2; x < W - 2; x++) {
      const idx = y * W + x;
      const val = patch[idx];
      // Ring of 8 neighbors at radius 2
      const ringAvg =
        (patch[(y - 2) * W + x] +
          patch[(y + 2) * W + x] +
          patch[y * W + (x - 2)] +
          patch[y * W + (x + 2)] +
          patch[(y - 2) * W + (x - 2)] +
          patch[(y - 2) * W + (x + 2)] +
          patch[(y + 2) * W + (x - 2)] +
          patch[(y + 2) * W + (x + 2)]) *
        0.125;

      if (ringAvg < 125 && val - ringAvg > 42) {
        deglinted[idx] = ringAvg;
      }
    }
  }

  // 3. Adaptive percentile contrast normalization (3rd..97th percentile)
  const sorted = Float32Array.from(deglinted).sort();
  const pLo = sorted[Math.floor(size * 0.03)];
  const pMid = sorted[Math.floor(size * 0.5)];
  const pHi = sorted[Math.floor(size * 0.97)];
  const span = pHi - pLo;

  const norm = new Float32Array(size);
  const invSpan = span > 8 ? 255 / span : 0;
  for (let i = 0; i < size; i++) {
    norm[i] = span > 8 ? clamp((deglinted[i] - pLo) * invSpan, 0, 255) : 128;
  }

  // 4. 3x3 Gaussian blur for stable darkness weight and gradients
  const smooth = new Float32Array(size);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const i = y * W + x;
      smooth[i] =
        (norm[i - W - 1] +
          2 * norm[i - W] +
          norm[i - W + 1] +
          2 * norm[i - 1] +
          4 * norm[i] +
          2 * norm[i + 1] +
          norm[i + W - 1] +
          2 * norm[i + W] +
          norm[i + W + 1]) /
        16;
    }
  }
  for (let x = 0; x < W; x++) {
    smooth[x] = norm[x];
    smooth[(H - 1) * W + x] = norm[(H - 1) * W + x];
  }
  for (let y = 0; y < H; y++) {
    smooth[y * W] = norm[y * W];
    smooth[y * W + (W - 1)] = norm[y * W + (W - 1)];
  }

  // 5. Sobel gradients + adaptive magnitude threshold
  const gx = new Float32Array(size);
  const gy = new Float32Array(size);
  const mag = new Float32Array(size);
  let magSum = 0;
  let magSqSum = 0;
  let magCount = 0;

  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const i = y * W + x;
      const dx =
        -smooth[i - W - 1] +
        smooth[i - W + 1] -
        2 * smooth[i - 1] +
        2 * smooth[i + 1] -
        smooth[i + W - 1] +
        smooth[i + W + 1];
      const dy =
        -smooth[i - W - 1] -
        2 * smooth[i - W] -
        smooth[i - W + 1] +
        smooth[i + W - 1] +
        2 * smooth[i + W] +
        smooth[i + W + 1];
      const m = Math.hypot(dx, dy);
      gx[i] = dx;
      gy[i] = dy;
      mag[i] = m;
      magSum += m;
      magSqSum += m * m;
      magCount++;
    }
  }

  const magMean = magCount ? magSum / magCount : 0;
  const magStd = magCount
    ? Math.sqrt(Math.max(0, magSqSum / magCount - magMean * magMean))
    : 0;
  const gradThresh = magMean + 0.3 * magStd;

  // Sparse strong edge list
  const edges = [];
  for (let y = 2; y < H - 2; y++) {
    for (let x = 2; x < W - 2; x++) {
      const i = y * W + x;
      const m = mag[i];
      if (m > gradThresh && m > 12) {
        edges.push({ x, y, ux: gx[i] / m, uy: gy[i] / m });
      }
    }
  }

  // 6. Evaluate Timm & Barth radial objective inside elliptical eye interior
  const scores = new Float32Array(size);
  let bestScore = -1;
  let bestX = W * 0.5;
  let bestY = H * 0.5;

  const cxMin = 4;
  const cxMax = W - 5;
  const cyMin = 3;
  const cyMax = H - 4;
  const halfW = W * 0.5;
  const halfH = H * 0.5;

  for (let cy = cyMin; cy <= cyMax; cy++) {
    const ny = (cy - halfH) / (halfH * 0.85);
    for (let cx = cxMin; cx <= cxMax; cx++) {
      const nx = (cx - halfW) / (halfW * 0.88);
      if (nx * nx + ny * ny > 1.05) continue;

      const darkVal = 255 - smooth[cy * W + cx];
      const darkWeight = Math.pow(clamp(darkVal / 255, 0, 1), 1.65);
      if (darkWeight < 0.04) continue;

      let voteSum = 0;
      let voteCount = 0;

      for (let k = 0; k < edges.length; k++) {
        const e = edges[k];
        const dx = e.x - cx;
        const dy = e.y - cy;
        const d2 = dx * dx + dy * dy;
        // Restrict votes to plausible iris/pupil radii inside the 36x22 patch
        if (d2 < 3.2 || d2 > 135) continue;
        const invD = 1 / Math.sqrt(d2);
        const dot = (dx * e.ux + dy * e.uy) * invD;
        if (dot > 0) {
          voteSum += dot * dot;
          voteCount++;
        }
      }

      if (voteCount < 4) continue;
      // Normalize by total available edges (not just positive hits) so true closed rings dominate
      const radialCoherence = voteSum / Math.max(12, edges.length * 0.45);
      const centerPrior = 0.86 + 0.14 * Math.exp(-(nx * nx * 0.5 + ny * ny * 0.6));
      const score = radialCoherence * darkWeight * centerPrior;

      scores[cy * W + cx] = score;
      if (score > bestScore) {
        bestScore = score;
        bestX = cx;
        bestY = cy;
      }
    }
  }

  // 7. Sub-pixel parabolic peak interpolation + local dark-core centroid blend
  let subX = bestX;
  let subY = bestY;
  if (bestX > cxMin && bestX < cxMax) {
    const sL = scores[bestY * W + (bestX - 1)];
    const sC = scores[bestY * W + bestX];
    const sR = scores[bestY * W + (bestX + 1)];
    const denom = 2 * (sL - 2 * sC + sR);
    if (Math.abs(denom) > 1e-6) {
      subX = bestX + clamp((sL - sR) / denom, -0.5, 0.5);
    }
  }
  if (bestY > cyMin && bestY < cyMax) {
    const sU = scores[(bestY - 1) * W + bestX];
    const sC = scores[bestY * W + bestX];
    const sD = scores[(bestY + 1) * W + bestX];
    const denom = 2 * (sU - 2 * sC + sD);
    if (Math.abs(denom) > 1e-6) {
      subY = bestY + clamp((sU - sD) / denom, -0.5, 0.5);
    }
  }

  // Local dark centroid within r = 3.5 px around Timm & Barth peak
  let cSumW = 0;
  let cSumX = 0;
  let cSumY = 0;
  const rLim = 3;
  const x0 = Math.max(2, Math.round(subX) - rLim);
  const x1 = Math.min(W - 3, Math.round(subX) + rLim);
  const y0 = Math.max(2, Math.round(subY) - rLim);
  const y1 = Math.min(H - 3, Math.round(subY) + rLim);

  let coreMin = 255;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const lum = smooth[y * W + x];
      if (lum < coreMin) coreMin = lum;
      const w = Math.pow(clamp((220 - lum) / 220, 0, 1), 2.5);
      cSumW += w;
      cSumX += x * w;
      cSumY += y * w;
    }
  }

  let finalX = subX;
  let finalY = subY;
  if (cSumW > 0.25) {
    const centX = cSumX / cSumW;
    const centY = cSumY / cSumW;
    finalX = subX * 0.72 + centX * 0.28;
    finalY = subY * 0.72 + centY * 0.28;
  }

  // Compute raw dark-core contrast (drops sharply when eyelids close during a blink)
  const rawCenter = deglinted[Math.round(finalY) * W + Math.round(finalX)];
  const rawDarkContrast = Math.max(0, pMid - rawCenter);

  const confidence = clamp(
    (span > 16 ? 0.35 : (span / 16) * 0.35) +
      clamp(bestScore * 2.2, 0, 0.45) +
      clamp(rawDarkContrast / 70, 0, 0.2),
    0,
    1
  );

  // Normalized coordinates in [-1, 1] inside the ROI
  const relX = (finalX / (W - 1)) * 2 - 1;
  const relY = (finalY / (H - 1)) * 2 - 1;

  // Coordinates back in full frame space
  const frameX = rx + (finalX / (W - 1)) * rw;
  const frameY = ry + (finalY / (H - 1)) * rh;

  return {
    patchX: finalX,
    patchY: finalY,
    relX,
    relY,
    frameX,
    frameY,
    score: Math.max(0, bestScore),
    contrastSpan: span,
    rawDarkContrast,
    confidence,
  };
}

/**
 * Full-frame Face + Bilateral Eye ROI Tracker + Pupil & Blink Detector.
 */
export class PupilTracker {
  constructor() {
    this.grayBuf = new Uint8Array(FRAME_W * FRAME_H);
    this.reset();
  }

  reset() {
    this.faceBox = null;
    this.eyeLineOffset = 0.37; // anatomical ratio within face box
    this.eyeLineFrames = 0;
    this.manualOffset = { dx: 0, dy: 0 };
    this.openEyeContrastEma = 42;
    this.openEyeScoreEma = 0.22;
    this.inBlink = false;
    this.blinkStartMs = 0;
    this.lastBlinkEndMs = 0;
    this.lastValidPupils = null;
  }

  nudgeEyeAnchor(dx, dy) {
    this.manualOffset.dx = clamp(this.manualOffset.dx + dx, -30, 30);
    this.manualOffset.dy = clamp(this.manualOffset.dy + dy, -25, 25);
  }

  resetEyeAnchor() {
    this.manualOffset = { dx: 0, dy: 0 };
    this.faceBox = null;
    this.eyeLineFrames = 0;
  }

  /**
   * Estimate face bounding box via lighting-adapted YCbCr skin segmentation
   * with fallback to guided central head framing.
   */
  _estimateFaceBox(rgba, width, height, lightingBaseline) {
    const warmth = lightingBaseline?.warmth ?? 1.05;
    const crShift = clamp((warmth - 1.05) * 14, -10, 12);
    const cbShift = clamp((1.05 - warmth) * 10, -8, 10);

    const step = 2;
    const xBins = new Uint16Array(width);
    const yBins = new Uint16Array(height);
    let skinCount = 0;

    const minX = Math.floor(width * 0.14);
    const maxX = Math.floor(width * 0.86);
    const minY = Math.floor(height * 0.06);
    const maxY = Math.floor(height * 0.9);

    for (let y = minY; y < maxY; y += step) {
      const rowOff = y * width * 4;
      for (let x = minX; x < maxX; x += step) {
        const i = rowOff + x * 4;
        const r = rgba[i];
        const g = rgba[i + 1];
        const b = rgba[i + 2];

        const Y = 0.299 * r + 0.587 * g + 0.114 * b;
        const Cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b - cbShift;
        const Cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b - crShift;

        if (Y > 28 && Cb >= 74 && Cb <= 132 && Cr >= 130 && Cr <= 178) {
          xBins[x]++;
          yBins[y]++;
          skinCount++;
        }
      }
    }

    const defaultBox = {
      x: width * 0.31,
      y: height * 0.18,
      w: width * 0.38,
      h: height * 0.6,
      detected: false,
    };

    if (skinCount < 320) {
      return this.faceBox ? { ...this.faceBox, detected: false } : defaultBox;
    }

    const quantile = (bins, total, q) => {
      const target = total * q;
      let acc = 0;
      for (let i = 0; i < bins.length; i++) {
        acc += bins[i];
        if (acc >= target) return i;
      }
      return bins.length - 1;
    };

    const qx0 = quantile(xBins, skinCount, 0.1);
    const qx1 = quantile(xBins, skinCount, 0.9);
    const qy0 = quantile(yBins, skinCount, 0.08);
    const qy1 = quantile(yBins, skinCount, 0.88);

    let fw = (qx1 - qx0) * 1.18;
    let fh = (qy1 - qy0) * 1.18;
    const cx = (qx0 + qx1) * 0.5;
    const cy = (qy0 + qy1) * 0.5;

    fw = clamp(fw, width * 0.24, width * 0.58);
    fh = clamp(fh, fw * 1.15, fw * 1.58);
    fh = clamp(fh, height * 0.35, height * 0.82);

    const cand = {
      x: clamp(cx - fw * 0.5, 4, width - fw - 4),
      y: clamp(cy - fh * 0.5, 4, height - fh - 4),
      w: fw,
      h: fh,
      detected: true,
    };

    if (!this.faceBox) {
      this.faceBox = cand;
    } else {
      // Soft deadband suppresses micro-jitter from pupil movement inside eyes
      const dx = cand.x - this.faceBox.x;
      const dy = cand.y - this.faceBox.y;
      const dw = cand.w - this.faceBox.w;
      const dh = cand.h - this.faceBox.h;
      const move = Math.hypot(dx, dy) + Math.hypot(dw, dh) * 0.5;
      const a = move < 1.8 ? 0.03 : 0.22;
      this.faceBox = {
        x: this.faceBox.x + a * dx,
        y: this.faceBox.y + a * dy,
        w: this.faceBox.w + a * dw,
        h: this.faceBox.h + a * dh,
        detected: true,
      };
    }

    return this.faceBox;
  }

  /**
   * Lock vertical eye-band ratio during initial neutral alignment so vertical
   * eye ROIs never chase pupil up/down motion during gaze tracking.
   */
  _refineEyeBand(gray, width, height, face) {
    if (this.eyeLineFrames >= 18) return;

    const yStart = Math.max(4, Math.floor(face.y + face.h * 0.25));
    const yEnd = Math.min(height - 6, Math.floor(face.y + face.h * 0.47));
    const lx0 = Math.max(2, Math.floor(face.x + face.w * 0.18));
    const lx1 = Math.min(width - 2, Math.floor(face.x + face.w * 0.44));
    const rx0 = Math.max(2, Math.floor(face.x + face.w * 0.56));
    const rx1 = Math.min(width - 2, Math.floor(face.x + face.w * 0.82));

    let bestY = face.y + face.h * this.eyeLineOffset;
    let bestMetric = -1;

    for (let y = yStart; y <= yEnd; y += 2) {
      const row = y * width;
      let lMin = 255, lMax = 0, rMin = 255, rMax = 0;
      for (let x = lx0; x < lx1; x++) {
        const v = gray[row + x];
        if (v < lMin) lMin = v;
        if (v > lMax) lMax = v;
      }
      for (let x = rx0; x < rx1; x++) {
        const v = gray[row + x];
        if (v < rMin) rMin = v;
        if (v > rMax) rMax = v;
      }
      const contrast = Math.min(lMax - lMin, rMax - rMin);
      const symmetry = 1 - Math.abs(lMin - rMin) / 140;
      const ratio = (y - face.y) / face.h;
      const prior = 1 - Math.abs(ratio - 0.37) * 1.4;
      const metric = contrast * Math.max(0.2, symmetry) * Math.max(0.4, prior);
      if (metric > bestMetric) {
        bestMetric = metric;
        bestY = y;
      }
    }

    if (bestMetric > 14) {
      const measuredRatio = clamp((bestY - face.y) / face.h, 0.27, 0.45);
      const blend = this.eyeLineFrames < 4 ? 0.4 : 0.16;
      this.eyeLineOffset = this.eyeLineOffset * (1 - blend) + measuredRatio * blend;
      this.eyeLineFrames++;
    }
  }

  /**
   * Process one webcam RGBA frame and return complete face, eye ROI,
   * sub-pixel pupil, head pose, and blink telemetry.
   */
  processFrame(rgba, width, height, lightingBaseline = null, nowMs = Date.now()) {
    const gray = rgbaToGray(rgba, width, height, this.grayBuf);
    const face = this._estimateFaceBox(rgba, width, height, lightingBaseline);
    this._refineEyeBand(gray, width, height, face);

    const eyeYCenter = face.y + face.h * this.eyeLineOffset + this.manualOffset.dy;
    const eyeW = face.w * 0.29;
    const eyeH = face.h * 0.175;

    const leftROI = {
      x: clamp(face.x + face.w * 0.305 - eyeW * 0.5 + this.manualOffset.dx, 2, width - eyeW - 2),
      y: clamp(eyeYCenter - eyeH * 0.5, 2, height - eyeH - 2),
      w: eyeW,
      h: eyeH,
    };

    const rightROI = {
      x: clamp(face.x + face.w * 0.695 - eyeW * 0.5 + this.manualOffset.dx, 2, width - eyeW - 2),
      y: clamp(eyeYCenter - eyeH * 0.5, 2, height - eyeH - 2),
      w: eyeW,
      h: eyeH,
    };

    const gamma = lightingBaseline?.gamma ?? 1.0;
    const leftEyeGain = lightingBaseline?.leftEyeGain ?? 1.0;
    const rightEyeGain = lightingBaseline?.rightEyeGain ?? 1.0;

    const left = detectPupilInROI(gray, width, height, leftROI, {
      gamma,
      eyeGain: leftEyeGain,
    });
    const right = detectPupilInROI(gray, width, height, rightROI, {
      gamma,
      eyeGain: rightEyeGain,
    });

    // Blink detection: compare current binocular dark-core contrast & Timm-Barth score
    // against rolling open-eye baseline
    const avgContrast = (left.rawDarkContrast + right.rawDarkContrast) * 0.5;
    const avgScore = (left.score + right.score) * 0.5;
    const isBlink =
      (avgContrast < this.openEyeContrastEma * 0.42 && avgScore < this.openEyeScoreEma * 0.48) ||
      (left.confidence < 0.28 && right.confidence < 0.28);

    let doubleBlinkEvent = false;
    let blinkEvent = false;

    if (!isBlink) {
      this.openEyeContrastEma =
        this.openEyeContrastEma * 0.96 + Math.max(18, avgContrast) * 0.04;
      this.openEyeScoreEma =
        this.openEyeScoreEma * 0.96 + Math.max(0.08, avgScore) * 0.04;

      if (this.inBlink) {
        const dur = nowMs - this.blinkStartMs;
        if (dur >= 55 && dur <= 520) {
          blinkEvent = true;
          if (nowMs - this.lastBlinkEndMs <= 680) {
            doubleBlinkEvent = true;
            this.lastBlinkEndMs = 0;
          } else {
            this.lastBlinkEndMs = nowMs;
          }
        }
        this.inBlink = false;
      }
    } else if (!this.inBlink) {
      this.inBlink = true;
      this.blinkStartMs = nowMs;
    }

    // Normalized head pose features (invariant to resolution)
    const headPose = {
      hx: ((face.x + face.w * 0.5) / width) * 2 - 1,
      hy: ((face.y + face.h * 0.5) / height) * 2 - 1,
      hs: face.w / width - 0.36,
    };

    const confidence = isBlink
      ? 0.1
      : clamp((left.confidence + right.confidence) * 0.5, 0, 1);

    const result = {
      face,
      leftROI,
      rightROI,
      left,
      right,
      headPose,
      isBlink,
      blinkEvent,
      doubleBlinkEvent,
      confidence,
    };

    if (!isBlink && confidence > 0.35) {
      this.lastValidPupils = { left, right, headPose };
    }

    return result;
  }
}

/**
 * Room lighting presets for the Virtual Camera / Eye Simulator so the entire
 * photometry, drift-detection, Timm & Barth pupil detector, and calibration pipeline
 * can be exercised end-to-end even without webcam permissions.
 */
export const SIM_LIGHTING_PRESETS = {
  daylight: {
    id: 'daylight',
    name: 'Even Daylight',
    bgLuma: 150,
    skinBase: [214, 174, 146],
    leftShade: 1.0,
    rightShade: 1.0,
    warmthR: 1.0,
    warmthB: 1.0,
    backlight: 0,
    simLux: 420,
  },
  dim: {
    id: 'dim',
    name: 'Dim Night Room',
    bgLuma: 30,
    skinBase: [96, 80, 74],
    leftShade: 0.96,
    rightShade: 0.96,
    warmthR: 0.94,
    warmthB: 1.12,
    backlight: 0,
    simLux: 35,
  },
  sideGlare: {
    id: 'sideGlare',
    name: 'Left Window Glare',
    bgLuma: 165,
    skinBase: [216, 178, 150],
    leftShade: 1.32,
    rightShade: 0.62,
    warmthR: 1.0,
    warmthB: 1.06,
    backlight: 0.12,
    simLux: 680,
  },
  warmLamp: {
    id: 'warmLamp',
    name: 'Warm Desk Lamp',
    bgLuma: 112,
    skinBase: [224, 162, 114],
    leftShade: 0.88,
    rightShade: 1.14,
    warmthR: 1.24,
    warmthB: 0.72,
    backlight: 0,
    simLux: 210,
  },
  backlit: {
    id: 'backlit',
    name: 'Harsh Backlight',
    bgLuma: 248,
    skinBase: [132, 108, 92],
    leftShade: 0.95,
    rightShade: 0.95,
    warmthR: 0.98,
    warmthB: 1.06,
    backlight: 0.95,
    simLux: 1450,
  },
};

/**
 * Pure pixel-level synthetic webcam renderer.
 * Draws a realistic face with lighting-shaded skin, sclera, iris, pupil, corneal glint,
 * natural head micro-motion, and blinks directly onto an RGBA buffer / Canvas2D.
 */
export class SyntheticCameraFeed {
  constructor(width = FRAME_W, height = FRAME_H) {
    this.width = width;
    this.height = height;
    this.presetId = 'daylight';
    this.gazeNormX = 0.5; // 0..1 screen space the virtual user is looking at
    this.gazeNormY = 0.5;
    this.blinkTimer = 0;
    this.forceBlinkUntil = 0;
    this.frameCount = 0;
  }

  setLightingPreset(presetId) {
    if (SIM_LIGHTING_PRESETS[presetId]) {
      this.presetId = presetId;
    }
  }

  setTargetGaze(nx, ny) {
    this.gazeNormX = clamp(nx, 0, 1);
    this.gazeNormY = clamp(ny, 0, 1);
  }

  triggerBlink(nowMs = Date.now()) {
    this.forceBlinkUntil = nowMs + 180;
  }

  /**
   * Render into a Canvas2D context (browser) and return ImageData.
   */
  renderToContext(ctx, nowMs = Date.now()) {
    const w = this.width;
    const h = this.height;
    const p = SIM_LIGHTING_PRESETS[this.presetId] || SIM_LIGHTING_PRESETS.daylight;
    this.frameCount++;

    // Subtle organic breathing & head sway
    const t = nowMs * 0.001;
    const headDx = Math.sin(t * 0.7) * 2.2 + (this.gazeNormX - 0.5) * 4.5;
    const headDy = Math.cos(t * 0.5) * 1.6 + (this.gazeNormY - 0.5) * 3.0;
    const isBlinking =
      nowMs < this.forceBlinkUntil ||
      Math.sin(t * 0.95) > 0.988;

    // Background with room illumination gradient
    const bgGrad = ctx.createLinearGradient(0, 0, w, h);
    const bgL = clamp(Math.round(p.bgLuma * p.leftShade), 8, 255);
    const bgR = clamp(Math.round(p.bgLuma * p.rightShade), 8, 255);
    bgGrad.addColorStop(
      0,
      `rgb(${clamp(Math.round(bgL * p.warmthR), 0, 255)}, ${bgL}, ${clamp(
        Math.round(bgL * p.warmthB),
        0,
        255
      )})`
    );
    bgGrad.addColorStop(
      1,
      `rgb(${clamp(Math.round(bgR * p.warmthR), 0, 255)}, ${bgR}, ${clamp(
        Math.round(bgR * p.warmthB),
        0,
        255
      )})`
    );
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Optional bright window halo in backlit mode
    if (p.backlight > 0.2) {
      const rad = ctx.createRadialGradient(w * 0.5, h * 0.35, 18, w * 0.5, h * 0.35, w * 0.65);
      rad.addColorStop(0, `rgba(255,255,255,${p.backlight})`);
      rad.addColorStop(1, 'rgba(255,255,255,0)');
      ctx.fillStyle = rad;
      ctx.fillRect(0, 0, w, h);
    }

    const cx = w * 0.5 + headDx;
    const cy = h * 0.49 + headDy;
    const faceRx = w * 0.195;
    const faceRy = h * 0.31;

    // Neck & shoulders
    ctx.fillStyle = `rgb(${Math.round(p.skinBase[0] * 0.78)}, ${Math.round(
      p.skinBase[1] * 0.78
    )}, ${Math.round(p.skinBase[2] * 0.78)})`;
    ctx.fillRect(cx - 20, cy + faceRy * 0.78, 40, 55);

    // Head oval with directional left/right room lighting
    const faceGrad = ctx.createLinearGradient(cx - faceRx, cy, cx + faceRx, cy);
    const col = (shade) =>
      `rgb(${clamp(Math.round(p.skinBase[0] * shade * p.warmthR), 10, 255)}, ${clamp(
        Math.round(p.skinBase[1] * shade),
        10,
        255
      )}, ${clamp(Math.round(p.skinBase[2] * shade * p.warmthB), 10, 255)})`;

    faceGrad.addColorStop(0, col(p.leftShade * 0.92));
    faceGrad.addColorStop(0.5, col((p.leftShade + p.rightShade) * 0.52));
    faceGrad.addColorStop(1, col(p.rightShade * 0.92));

    ctx.beginPath();
    ctx.ellipse(cx, cy, faceRx, faceRy, 0, 0, Math.PI * 2);
    ctx.fillStyle = faceGrad;
    ctx.fill();

    // Subtle facial shading (nose bridge & lips)
    ctx.strokeStyle = `rgba(60, 42, 34, 0.25)`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy - 8);
    ctx.lineTo(cx - 3, cy + 16);
    ctx.lineTo(cx + 3, cy + 16);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy + 32, 12, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.stroke();

    // Eyes!
    const eyeY = cy - faceRy * 0.24;
    const eyeSpan = faceRx * 0.42;
    const eyeW = 14.5;
    const eyeH = isBlinking ? 1.5 : 7.8;

    // Realistic eye-ball rotation offset mapped from screen gaze (0..1)
    const microNoiseX = Math.sin(t * 17.3) * 0.18;
    const microNoiseY = Math.cos(t * 13.7) * 0.14;
    const pupilShiftX = (this.gazeNormX - 0.5) * 12.2 + microNoiseX;
    const pupilShiftY = (this.gazeNormY - 0.5) * 6.0 + microNoiseY;

    const drawEye = (ex, shade) => {
      // Eyebrow
      ctx.strokeStyle = `rgb(${Math.round(48 * shade)}, ${Math.round(
        38 * shade
      )}, ${Math.round(32 * shade)})`;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(ex - 13, eyeY - 12);
      ctx.quadraticCurveTo(ex, eyeY - 16, ex + 13, eyeY - 11.5);
      ctx.stroke();

      if (isBlinking) {
        ctx.strokeStyle = `rgb(${Math.round(70 * shade)}, ${Math.round(
          52 * shade
        )}, ${Math.round(44 * shade)})`;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(ex - eyeW, eyeY);
        ctx.quadraticCurveTo(ex, eyeY + 2, ex + eyeW, eyeY);
        ctx.stroke();
        return;
      }

      // Sclera (almond clip)
      ctx.save();
      ctx.beginPath();
      ctx.ellipse(ex, eyeY, eyeW, eyeH, 0, 0, Math.PI * 2);
      ctx.clip();

      const scleraL = clamp(Math.round(234 * shade), 70, 252);
      ctx.fillStyle = `rgb(${clamp(Math.round(scleraL * p.warmthR), 60, 255)}, ${scleraL}, ${clamp(
        Math.round(scleraL * p.warmthB),
        60,
        255
      )})`;
      ctx.fillRect(ex - eyeW - 2, eyeY - eyeH - 2, eyeW * 2 + 4, eyeH * 2 + 4);

      const px = ex + pupilShiftX;
      const py = eyeY + pupilShiftY;

      // Iris
      ctx.beginPath();
      ctx.arc(px, py, 5.8, 0, Math.PI * 2);
      ctx.fillStyle = `rgb(${Math.round(58 * shade)}, ${Math.round(
        44 * shade
      )}, ${Math.round(34 * shade)})`;
      ctx.fill();

      // Pupil
      ctx.beginPath();
      ctx.arc(px, py, 3.1, 0, Math.PI * 2);
      ctx.fillStyle = `rgb(${Math.round(14 * shade)}, ${Math.round(
        14 * shade
      )}, ${Math.round(16 * shade)})`;
      ctx.fill();

      // Corneal specular glint (tests glint suppression!)
      ctx.beginPath();
      ctx.arc(px - 1.4, py - 1.4, 1.1, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255,255,255,0.92)';
      ctx.fill();

      ctx.restore();

      // Eyelid crease
      ctx.strokeStyle = `rgba(45, 32, 26, 0.55)`;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.ellipse(ex, eyeY, eyeW, eyeH, 0, 0, Math.PI * 2);
      ctx.stroke();
    };

    drawEye(cx - eyeSpan, p.leftShade);
    drawEye(cx + eyeSpan, p.rightShade);

    return ctx.getImageData(0, 0, w, h);
  }
}
