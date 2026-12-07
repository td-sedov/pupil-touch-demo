/**
 * Multi-Dot Gaze Calibration Engine (Z-Score Ridge Regression with Leave-One-Dot-Out
 * Cross-Validation, MAD Outlier Rejection, and One-Euro Adaptive Filter).
 * Pure vanilla ES module — zero external dependencies.
 */

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function median(arr) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) * 0.5;
}

/**
 * Calibration dot layouts in normalized [0..1] viewport coordinates.
 */
export const CALIBRATION_LAYOUTS = {
  quick5: [
    { id: 0, label: 'Center', nx: 0.5, ny: 0.5 },
    { id: 1, label: 'Top-Left', nx: 0.1, ny: 0.14 },
    { id: 2, label: 'Top-Right', nx: 0.9, ny: 0.14 },
    { id: 3, label: 'Bottom-Right', nx: 0.9, ny: 0.86 },
    { id: 4, label: 'Bottom-Left', nx: 0.1, ny: 0.86 },
  ],
  standard9: [
    { id: 0, label: 'Center', nx: 0.5, ny: 0.5 },
    { id: 1, label: 'Top-Left', nx: 0.09, ny: 0.13 },
    { id: 2, label: 'Top-Center', nx: 0.5, ny: 0.13 },
    { id: 3, label: 'Top-Right', nx: 0.91, ny: 0.13 },
    { id: 4, label: 'Mid-Right', nx: 0.91, ny: 0.5 },
    { id: 5, label: 'Bottom-Right', nx: 0.91, ny: 0.87 },
    { id: 6, label: 'Bottom-Center', nx: 0.5, ny: 0.87 },
    { id: 7, label: 'Bottom-Left', nx: 0.09, ny: 0.87 },
    { id: 8, label: 'Mid-Left', nx: 0.09, ny: 0.5 },
  ],
  extended13: [
    { id: 0, label: 'Center', nx: 0.5, ny: 0.5 },
    { id: 1, label: 'Top-Left', nx: 0.08, ny: 0.12 },
    { id: 2, label: 'Top-Center', nx: 0.5, ny: 0.12 },
    { id: 3, label: 'Top-Right', nx: 0.92, ny: 0.12 },
    { id: 4, label: 'Upper-Mid-Left', nx: 0.29, ny: 0.31 },
    { id: 5, label: 'Upper-Mid-Right', nx: 0.71, ny: 0.31 },
    { id: 6, label: 'Mid-Right', nx: 0.92, ny: 0.5 },
    { id: 7, label: 'Lower-Mid-Right', nx: 0.71, ny: 0.69 },
    { id: 8, label: 'Bottom-Right', nx: 0.92, ny: 0.88 },
    { id: 9, label: 'Bottom-Center', nx: 0.5, ny: 0.88 },
    { id: 10, label: 'Bottom-Left', nx: 0.08, ny: 0.88 },
    { id: 11, label: 'Lower-Mid-Left', nx: 0.29, ny: 0.69 },
    { id: 12, label: 'Mid-Left', nx: 0.08, ny: 0.5 },
  ],
};

/**
 * Convert a PupilTracker frame output into an orthogonal 10-D normalized gaze feature vector:
 * [0] mx       - binocular horizontal pupil center
 * [1] my       - binocular vertical pupil center
 * [2] lx - rx  - horizontal vergence / asymmetry
 * [3] ly - ry  - vertical ocular roll difference
 * [4] hx       - head horizontal offset
 * [5] hy       - head vertical offset
 * [6] hs       - head distance/scale proxy
 * [7] mx * mx  - horizontal spherical curvature
 * [8] my * my  - vertical spherical curvature
 * [9] mx * my  - cross curvature
 */
export function extractGazeFeatures(track) {
  const lx = track.left.relX;
  const ly = track.left.relY;
  const rx = track.right.relX;
  const ry = track.right.relY;
  const mx = (lx + rx) * 0.5;
  const my = (ly + ry) * 0.5;
  const hx = track.headPose?.hx ?? 0;
  const hy = track.headPose?.hy ?? 0;
  const hs = track.headPose?.hs ?? 0;

  return [
    mx,
    my,
    lx - rx,
    ly - ry,
    hx,
    hy,
    hs,
    mx * mx,
    my * my,
    mx * my,
  ];
}

/**
 * Reject outlier feature samples inside a single calibration dot burst using MAD
 * on the primary binocular pupil axes (mx, my).
 */
export function filterOutlierSamples(featureList) {
  if (featureList.length <= 4) return featureList;
  const mxs = featureList.map((f) => f[0]);
  const mys = featureList.map((f) => f[1]);
  const medX = median(mxs);
  const medY = median(mys);
  const dists = featureList.map((f) => Math.hypot(f[0] - medX, f[1] - medY));
  const medD = median(dists);
  const thresh = Math.max(0.05, medD * 2.6);

  const kept = featureList.filter((_, idx) => dists[idx] <= thresh);
  return kept.length >= 3 ? kept : featureList;
}

/**
 * Solve linear system A * x = b via Gaussian elimination with partial pivoting.
 */
export function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) {
      M[col][col] += 1e-6;
    } else if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / pivot;
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) {
      sum -= M[i][j] * x[j];
    }
    x[i] = sum / M[i][i];
  }
  return x;
}

/**
 * Fit a standardized (Z-score) Ridge Regression model with unpenalized intercept
 * over a selected feature dimension slice [0..dimCount-1].
 */
export function fitRidgeModel(rows, targets, lambda = 0.1, dimCount = null) {
  const n = rows.length;
  const d = dimCount ?? rows[0].length;

  const mean = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) mean[j] += rows[i][j];
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  const std = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const diff = rows[i][j] - mean[j];
      std[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    std[j] = Math.sqrt(std[j] / n);
    if (std[j] < 1e-5) std[j] = 1.0;
  }

  let yMean = 0;
  for (let i = 0; i < n; i++) yMean += targets[i];
  yMean /= n;

  const XtX = Array.from({ length: d }, () => new Array(d).fill(0));
  const Xty = new Array(d).fill(0);

  const zRow = new Array(d);
  for (let i = 0; i < n; i++) {
    const yc = targets[i] - yMean;
    for (let j = 0; j < d; j++) {
      zRow[j] = (rows[i][j] - mean[j]) / std[j];
    }
    for (let j = 0; j < d; j++) {
      Xty[j] += zRow[j] * yc;
      for (let k = j; k < d; k++) {
        XtX[j][k] += zRow[j] * zRow[k];
      }
    }
  }
  for (let j = 0; j < d; j++) {
    for (let k = 0; k < j; k++) XtX[j][k] = XtX[k][j];
    XtX[j][j] += lambda * n;
  }

  const weights = solveLinearSystem(XtX, Xty);

  return {
    weights,
    mean,
    std,
    yMean,
    lambda,
    dimCount: d,
    predict(feat) {
      let y = yMean;
      for (let j = 0; j < d; j++) {
        y += ((feat[j] - mean[j]) / std[j]) * weights[j];
      }
      return y;
    },
  };
}

/**
 * Full Gaze Calibrator with multi-dot sample management, Leave-One-Dot-Out
 * Cross-Validation for automatic model-order & regularization selection, and live refinement.
 */
export class GazeCalibrator {
  constructor() {
    this.reset();
  }

  reset() {
    this.dots = []; // [{ id, nx, ny, samples: number[][] }]
    this.liveAnchors = []; // [{ nx, ny, feat: number[] }]
    this.modelX = null;
    this.modelY = null;
    this.report = null;
    this.calibratedAt = null;
  }

  isCalibrated() {
    return Boolean(this.modelX && this.modelY);
  }

  recordDot(id, nx, ny, rawFeatureSamples) {
    const clean = filterOutlierSamples(rawFeatureSamples);
    const existingIdx = this.dots.findIndex((d) => d.id === id);
    const entry = { id, nx, ny, samples: clean };
    if (existingIdx >= 0) {
      this.dots[existingIdx] = entry;
    } else {
      this.dots.push(entry);
    }
    return clean.length;
  }

  /**
   * Optional implicit refinement when the user clicks/touches a known coordinate.
   */
  addLiveAnchor(nx, ny, feat) {
    if (!this.dots.length) return;
    this.liveAnchors.push({ nx, ny, feat });
    if (this.liveAnchors.length > 24) {
      this.liveAnchors.shift();
    }
    this.train();
  }

  /**
   * Train X and Y Ridge models using Leave-One-Dot-Out Cross-Validation to pick
   * both the optimal feature complexity (2D binocular linear / 7D head-compensated / 10D quadratic)
   * and the optimal Ridge regularization lambda.
   */
  train() {
    if (this.dots.length < 3) {
      return null;
    }

    const buildDataset = (excludedDotId = null) => {
      const X = [];
      const yX = [];
      const yY = [];
      for (const dot of this.dots) {
        if (dot.id === excludedDotId) continue;
        for (const f of dot.samples) {
          X.push(f);
          yX.push(dot.nx);
          yY.push(dot.ny);
        }
      }
      if (excludedDotId === null) {
        for (const a of this.liveAnchors) {
          X.push(a.feat);
          yX.push(a.nx);
          yY.push(a.ny);
        }
      }
      return { X, yX, yY };
    };

    const candidateConfigs = [
      { dims: 2, label: 'Binocular Linear' },
      { dims: 4, label: 'Stereo Linear' },
      { dims: 7, label: 'Head-Compensated' },
      { dims: 10, label: 'Quadratic + Head' },
    ];
    const candidateLambdas = [0.001, 0.005, 0.02, 0.08, 0.25, 0.8];

    let bestLambda = 0.02;
    let bestDims = 2;
    let bestModelLabel = 'Binocular Linear';
    let bestCvErr = Infinity;

    if (this.dots.length >= 4) {
      for (const cfg of candidateConfigs) {
        // Don't try 10-D quadratic on 4-5 points
        if (cfg.dims > 4 && this.dots.length < 7) continue;

        for (const lam of candidateLambdas) {
          let totalErr = 0;
          let count = 0;
          for (const heldOut of this.dots) {
            const { X, yX, yY } = buildDataset(heldOut.id);
            if (X.length < 4) continue;
            const mX = fitRidgeModel(X, yX, lam, cfg.dims);
            const mY = fitRidgeModel(X, yY, lam, cfg.dims);
            const d = heldOut.samples[0].length;
            const avgF = new Array(d).fill(0);
            for (const f of heldOut.samples) {
              for (let j = 0; j < d; j++) avgF[j] += f[j];
            }
            for (let j = 0; j < d; j++) avgF[j] /= heldOut.samples.length;

            const px = clamp(mX.predict(avgF), 0, 1);
            const py = clamp(mY.predict(avgF), 0, 1);
            totalErr += Math.hypot(px - heldOut.nx, py - heldOut.ny);
            count++;
          }
          const meanErr = count ? totalErr / count : Infinity;
          if (meanErr < bestCvErr) {
            bestCvErr = meanErr;
            bestLambda = lam;
            bestDims = cfg.dims;
            bestModelLabel = cfg.label;
          }
        }
      }
    }

    const full = buildDataset(null);
    this.modelX = fitRidgeModel(full.X, full.yX, bestLambda, bestDims);
    this.modelY = fitRidgeModel(full.X, full.yY, bestLambda, bestDims);
    this.calibratedAt = Date.now();

    let inSampleErr = 0;
    const dotSummaries = this.dots.map((dot) => {
      const d = dot.samples[0].length;
      const avgF = new Array(d).fill(0);
      for (const f of dot.samples) {
        for (let j = 0; j < d; j++) avgF[j] += f[j];
      }
      for (let j = 0; j < d; j++) avgF[j] /= dot.samples.length;
      const predX = clamp(this.modelX.predict(avgF), 0, 1);
      const predY = clamp(this.modelY.predict(avgF), 0, 1);
      const err = Math.hypot(predX - dot.nx, predY - dot.ny);
      inSampleErr += err;
      return {
        id: dot.id,
        targetX: dot.nx,
        targetY: dot.ny,
        predX,
        predY,
        errNorm: err,
        sampleCount: dot.samples.length,
      };
    });

    const meanFitErrorNorm = inSampleErr / this.dots.length;
    const cvErrorNorm = Number.isFinite(bestCvErr) ? bestCvErr : meanFitErrorNorm;
    const qualityScore = clamp(Math.round((1 - cvErrorNorm * 3.0) * 100), 15, 99);

    this.report = {
      dotCount: this.dots.length,
      totalSamples: full.X.length,
      selectedLambda: bestLambda,
      selectedDims: bestDims,
      modelLabel: bestModelLabel,
      cvErrorNorm,
      cvErrorPct: Number((cvErrorNorm * 100).toFixed(1)),
      fitErrorPct: Number((meanFitErrorNorm * 100).toFixed(1)),
      qualityScore,
      dotSummaries,
    };

    return this.report;
  }

  predict(feat) {
    if (!this.modelX || !this.modelY) return null;
    return {
      nx: clamp(this.modelX.predict(feat), -0.04, 1.04),
      ny: clamp(this.modelY.predict(feat), -0.04, 1.04),
    };
  }
}

/**
 * 1D One-Euro adaptive low-pass filter (Casiez et al., CHI 2012).
 * Minimizes jitter during steady eye fixation while maintaining ultra-low lag during saccades.
 */
class OneEuro1D {
  constructor(minCutoff = 1.15, beta = 0.08, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  _alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  reset() {
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  filter(x, tSec) {
    if (this.xPrev === null || this.tPrev === null) {
      this.xPrev = x;
      this.tPrev = tSec;
      this.dxPrev = 0;
      return x;
    }

    const dt = Math.max(1 / 240, tSec - this.tPrev);
    this.tPrev = tSec;

    const dx = (x - this.xPrev) / dt;
    const aD = this._alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;
    this.dxPrev = dxHat;

    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const aX = this._alpha(cutoff, dt);
    const xHat = aX * x + (1 - aX) * this.xPrev;
    this.xPrev = xHat;

    return xHat;
  }
}

export class OneEuroFilter2D {
  constructor(minCutoff = 1.15, beta = 0.08, dCutoff = 1.0) {
    this.fx = new OneEuro1D(minCutoff, beta, dCutoff);
    this.fy = new OneEuro1D(minCutoff, beta, dCutoff);
  }

  setParams(minCutoff, beta) {
    this.fx.minCutoff = minCutoff;
    this.fy.minCutoff = minCutoff;
    this.fx.beta = beta;
    this.fy.beta = beta;
  }

  reset() {
    this.fx.reset();
    this.fy.reset();
  }

  filter(x, y, nowMs = Date.now()) {
    const tSec = nowMs * 0.001;
    return {
      x: this.fx.filter(x, tSec),
      y: this.fy.filter(y, tSec),
    };
  }
}
