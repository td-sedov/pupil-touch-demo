import {
  FRAME_W,
  FRAME_H,
  SIM_LIGHTING_PRESETS,
  analyzeFrameLighting,
  LightingBaselineManager,
  PupilTracker,
  SyntheticCameraFeed,
} from './vision.js';
import {
  CALIBRATION_LAYOUTS,
  extractGazeFeatures,
  GazeCalibrator,
  OneEuroFilter2D,
} from './calibration.js';

const DWELL_ARC_CIRCUMF = 2 * Math.PI * 23; // r = 23 in SVG

const MEDIA_TRACKS = [
  '01 · Ambient Focus',
  '02 · Rain on Glass',
  '03 · Analog Drift',
  '04 · Late Studio',
];

const ARENA_TARGETS = [
  { x: 50, y: 50 },
  { x: 20, y: 28 },
  { x: 80, y: 28 },
  { x: 78, y: 74 },
  { x: 22, y: 74 },
  { x: 50, y: 24 },
  { x: 50, y: 78 },
  { x: 28, y: 50 },
  { x: 74, y: 50 },
];

// DOM References
const $ = (id) => document.getElementById(id);

const els = {
  displayModeLabel: $('displayModeLabel'),
  navStepBaseline: $('navStepBaseline'),
  navStepCalibrate: $('navStepCalibrate'),
  navStepDemo: $('navStepDemo'),
  lightingStatusChip: $('lightingStatusChip'),
  lightingChipText: $('lightingChipText'),
  togglePipBtn: $('togglePipBtn'),
  toggleThemeBtn: $('toggleThemeBtn'),

  lightingAlertBanner: $('lightingAlertBanner'),
  lightingAlertReason: $('lightingAlertReason'),
  quickRebaselineBtn: $('quickRebaselineBtn'),
  alertRecalibrateBtn: $('alertRecalibrateBtn'),
  dismissAlertBtn: $('dismissAlertBtn'),

  viewBaseline: $('viewBaseline'),
  viewCalibrate: $('viewCalibrate'),
  viewDemo: $('viewDemo'),

  startLiveCameraBtn: $('startLiveCameraBtn'),
  startSimCameraBtn: $('startSimCameraBtn'),
  cameraSourceBadge: $('cameraSourceBadge'),
  baselineCanvas: $('baselineCanvas'),
  cameraEmptyOverlay: $('cameraEmptyOverlay'),
  cameraErrorNote: $('cameraErrorNote'),
  nudgeUpBtn: $('nudgeUpBtn'),
  nudgeDownBtn: $('nudgeDownBtn'),
  nudgeLeftBtn: $('nudgeLeftBtn'),
  nudgeRightBtn: $('nudgeRightBtn'),
  resetAnchorBtn: $('resetAnchorBtn'),
  pupilTelemetryText: $('pupilTelemetryText'),
  simLightingBox: $('simLightingBox'),
  simPresetBar: $('simPresetBar'),

  baselineStateTag: $('baselineStateTag'),
  diagCamera: $('diagCamera'),
  diagAls: $('diagAls'),
  diagTouch: $('diagTouch'),
  diagLux: $('diagLux'),
  meterLumaVal: $('meterLumaVal'),
  meterLumaFill: $('meterLumaFill'),
  meterBalanceVal: $('meterBalanceVal'),
  meterBalanceFill: $('meterBalanceFill'),
  meterQualityVal: $('meterQualityVal'),
  meterQualityFill: $('meterQualityFill'),
  lightingAdvisoryBox: $('lightingAdvisoryBox'),
  baselineProgressWrap: $('baselineProgressWrap'),
  baselineProgressFill: $('baselineProgressFill'),
  captureBaselineBtn: $('captureBaselineBtn'),
  proceedToCalBtn: $('proceedToCalBtn'),

  calDotLayer: $('calDotLayer'),
  calIntroCard: $('calIntroCard'),
  calActiveHud: $('calActiveHud'),
  calReportCard: $('calReportCard'),
  calAutoHoldCheck: $('calAutoHoldCheck'),
  startCalRunBtn: $('startCalRunBtn'),
  skipCalBackBtn: $('skipCalBackBtn'),
  calProgressTitle: $('calProgressTitle'),
  calProgressHint: $('calProgressHint'),
  calCaptureNowBtn: $('calCaptureNowBtn'),
  calCancelBtn: $('calCancelBtn'),
  calReportSubtitle: $('calReportSubtitle'),
  repQualityVal: $('repQualityVal'),
  repErrorVal: $('repErrorVal'),
  repModelVal: $('repModelVal'),
  calAccuracyCanvas: $('calAccuracyCanvas'),
  enterDemoBtn: $('enterDemoBtn'),
  recalibrateBtn: $('recalibrateBtn'),

  tabPointCanvas: $('tabPointCanvas'),
  tabTouchControls: $('tabTouchControls'),
  panelPointCanvas: $('panelPointCanvas'),
  panelTouchControls: $('panelTouchControls'),
  optDwellTap: $('optDwellTap'),
  dwellMsLabel: $('dwellMsLabel'),
  optTrail: $('optTrail'),
  optDoubleBlink: $('optDoubleBlink'),
  optRefineClick: $('optRefineClick'),
  optSmoothing: $('optSmoothing'),
  demoRecalBtn: $('demoRecalBtn'),

  gazeCoordsLabel: $('gazeCoordsLabel'),
  targetHitsLabel: $('targetHitsLabel'),
  lastTapLabel: $('lastTapLabel'),
  spawnTargetBtn: $('spawnTargetBtn'),
  clearMarksBtn: $('clearMarksBtn'),
  activeGazeTarget: $('activeGazeTarget'),
  blinkStateLabel: $('blinkStateLabel'),

  brightnessBar: $('brightnessBar'),
  brightnessPctLabel: $('brightnessPctLabel'),
  volumeBar: $('volumeBar'),
  volumePctLabel: $('volumePctLabel'),
  mediaTrackLabel: $('mediaTrackLabel'),
  mediaPrevBtn: $('mediaPrevBtn'),
  mediaPlayBtn: $('mediaPlayBtn'),
  mediaNextBtn: $('mediaNextBtn'),

  gazeCursor: $('gazeCursor'),
  gazeDwellArc: $('gazeDwellArc'),

  pipWidget: $('pipWidget'),
  pipTitle: $('pipTitle'),
  closePipBtn: $('closePipBtn'),
  pipCanvas: $('pipCanvas'),
  pipLuxText: $('pipLuxText'),
  pipDriftText: $('pipDriftText'),
  pipSimRow: $('pipSimRow'),

  webcamVideo: $('webcamVideo'),
  procCanvas: $('procCanvas'),
};

// Core Engine Instances
const lightingMgr = new LightingBaselineManager({
  sampleTarget: 28,
  warnThreshold: 0.16,
  alertThreshold: 0.25,
  sustainMs: 1100,
});
const tracker = new PupilTracker();
const calibrator = new GazeCalibrator();
const gazeFilter = new OneEuroFilter2D(1.15, 0.08);
const simFeed = new SyntheticCameraFeed(FRAME_W, FRAME_H);

const procCtx = els.procCanvas.getContext('2d', { willReadFrequently: true });
const baselineCtx = els.baselineCanvas.getContext('2d');
const pipCtx = els.pipCanvas.getContext('2d');

// Application State
const state = {
  view: 'baseline', // 'baseline' | 'calibrate' | 'demo'
  demoTab: 'point', // 'point' | 'controls'
  source: null, // null | 'webcam' | 'simulator'
  stream: null,
  hardwareLux: null,
  alsAvailable: false,
  alsStatusText: 'Checking…',
  isTouchDevice: false,

  // Baseline capture state
  capturingBaseline: false,
  quickRebaselining: false,
  alertDismissedUntil: 0,

  // Calibration state
  calLayoutKey: 'standard9',
  calRunning: false,
  calDotIdx: 0,
  calDotShownAt: 0,
  calCapturingBurst: false,
  calBurstSamples: [],
  calBurstTarget: 14,

  // Live gaze & dwell state
  lastTrack: null,
  lastLighting: null,
  gazeX: window.innerWidth * 0.5,
  gazeY: window.innerHeight * 0.5,
  dwellTarget: null,
  dwellStartMs: 0,
  dwellCooldownUntil: 0,
  dwellDurationMs: 750,
  trailDots: [],
  lastTrailAt: 0,

  // Demo interactive state
  targetIndex: 0,
  targetHits: 0,
  brightnessStep: 4,
  volumeStep: 3,
  mediaIndex: 0,
  mediaPlaying: false,

  // Virtual camera pointer sync
  pointerNormX: 0.5,
  pointerNormY: 0.5,

  pipVisible: false,
  rafId: null,
  lastUiUpdateMs: 0,
};

// ============================================================================
// Sensor Probing (Display Touch + Hardware AmbientLightSensor)
// ============================================================================
function probePlatformSensors() {
  state.isTouchDevice =
    navigator.maxTouchPoints > 0 ||
    window.matchMedia('(pointer: coarse)').matches;

  els.diagTouch.textContent = state.isTouchDevice
    ? `Touchscreen (${navigator.maxTouchPoints} pts) · Hybrid Mode`
    : 'No Touchscreen (MacBook Gaze-Touch Mode)';
  els.displayModeLabel.textContent = state.isTouchDevice
    ? 'Hybrid Gaze + Touch Replacement Demo'
    : 'MacBook Non-Touchscreen Gaze Replacement';

  if ('AmbientLightSensor' in window) {
    try {
      const sensor = new window.AmbientLightSensor({ frequency: 2 });
      sensor.addEventListener('reading', () => {
        state.alsAvailable = true;
        state.hardwareLux = sensor.illuminance;
        state.alsStatusText = `Hardware ALS (${Math.round(sensor.illuminance)} lux)`;
        els.diagAls.textContent = state.alsStatusText;
      });
      sensor.addEventListener('error', () => {
        state.alsAvailable = false;
        state.hardwareLux = null;
        state.alsStatusText = 'Hardware ALS blocked · Optical Photometry active';
        els.diagAls.textContent = state.alsStatusText;
      });
      sensor.start();
      state.alsStatusText = 'Probing Hardware ALS…';
      els.diagAls.textContent = state.alsStatusText;
    } catch {
      state.alsAvailable = false;
      state.alsStatusText = 'ALS restricted · Optical Photometry active';
      els.diagAls.textContent = state.alsStatusText;
    }
  } else {
    state.alsAvailable = false;
    state.alsStatusText = 'Browser restricts ALS · Optical Photometry active';
    els.diagAls.textContent = state.alsStatusText;
  }
}

// ============================================================================
// Camera & Simulator Source Activation
// ============================================================================
function stopActiveSource() {
  if (state.stream) {
    for (const t of state.stream.getTracks()) t.stop();
    state.stream = null;
  }
  els.webcamVideo.srcObject = null;
}

async function startLiveCamera() {
  stopActiveSource();
  els.cameraErrorNote.textContent = 'Requesting camera permission…';

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    els.cameraErrorNote.innerHTML =
      'Webcam API is unavailable in this browser context. Click <strong>Use Virtual Camera Simulator</strong> to test the full pipeline.';
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30 },
      },
      audio: false,
    });
    state.stream = stream;
    state.source = 'webcam';
    els.webcamVideo.srcObject = stream;
    await els.webcamVideo.play();

    const track = stream.getVideoTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};
    const caps = track.getCapabilities ? track.getCapabilities() : {};
    const camName = track.label ? track.label.replace(/\s*\([^)]*\)\s*/g, '') : 'Webcam';
    const resStr = settings.width && settings.height ? `${settings.width}×${settings.height}` : 'Live';
    const expStr = caps.exposureMode ? ' · Auto-Exposure' : '';

    els.diagCamera.textContent = `${camName} (${resStr}${expStr})`;
    els.cameraSourceBadge.textContent = `Live · ${resStr}`;
    els.cameraEmptyOverlay.classList.add('hidden');
    els.simLightingBox.classList.add('hidden');
    els.pipSimRow.classList.add('hidden');
    els.captureBaselineBtn.disabled = false;
    els.togglePipBtn.disabled = false;

    // Fresh startup baseline required whenever camera starts
    lightingMgr.reset();
    tracker.reset();
    syncStepNav();
    ensureLoopRunning();
  } catch (err) {
    const reason =
      err && err.name === 'NotAllowedError'
        ? 'Camera permission was denied or blocked by browser policy.'
        : err && err.name === 'NotFoundError'
        ? 'No camera device was found on this machine.'
        : `Could not access camera (${err?.name || 'Error'}).`;
    els.cameraErrorNote.innerHTML = `${reason} You can switch to <strong>Use Virtual Camera Simulator</strong> to explore every feature right away.`;
    els.diagCamera.textContent = 'Unavailable';
  }
}

function startSimulatorCamera() {
  stopActiveSource();
  state.source = 'simulator';
  simFeed.setLightingPreset('daylight');
  els.diagCamera.textContent = 'Virtual FaceTime Camera (320×240 · 30fps)';
  els.cameraSourceBadge.textContent = 'Virtual Camera';
  els.cameraEmptyOverlay.classList.add('hidden');
  els.simLightingBox.classList.remove('hidden');
  els.pipSimRow.classList.remove('hidden');
  els.captureBaselineBtn.disabled = false;
  els.togglePipBtn.disabled = false;

  lightingMgr.reset();
  tracker.reset();
  renderSimPresetControls();
  syncStepNav();
  ensureLoopRunning();
}

function renderSimPresetControls() {
  const presets = Object.values(SIM_LIGHTING_PRESETS);
  const makeButtons = (container, className) => {
    container.innerHTML = '';
    for (const p of presets) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `${className}${simFeed.presetId === p.id ? ' active' : ''}`;
      btn.textContent = p.name;
      btn.addEventListener('click', () => {
        simFeed.setLightingPreset(p.id);
        renderSimPresetControls();
      });
      container.appendChild(btn);
    }
  };
  makeButtons(els.simPresetBar, 'preset-pill');
  makeButtons(els.pipSimRow, 'pip-sim-btn');
}

// ============================================================================
// View Navigation & Step Management
// ============================================================================
function syncStepNav() {
  const hasBase = Boolean(lightingMgr.baseline);
  const hasCal = calibrator.isCalibrated();

  els.navStepCalibrate.disabled = !hasBase;
  els.navStepDemo.disabled = !hasBase || !hasCal;

  els.navStepBaseline.classList.toggle('active', state.view === 'baseline');
  els.navStepBaseline.classList.toggle('done', hasBase && state.view !== 'baseline');
  els.navStepCalibrate.classList.toggle('active', state.view === 'calibrate');
  els.navStepCalibrate.classList.toggle('done', hasCal && state.view !== 'calibrate');
  els.navStepDemo.classList.toggle('active', state.view === 'demo');

  els.viewBaseline.classList.toggle('hidden', state.view !== 'baseline');
  els.viewCalibrate.classList.toggle('hidden', state.view !== 'calibrate');
  els.viewDemo.classList.toggle('hidden', state.view !== 'demo');

  // Show gaze circle only on Demo screen when calibrated
  els.gazeCursor.classList.toggle('hidden', !(state.view === 'demo' && hasCal));

  // Auto-open compact pupil monitor on Demo screen (can be closed anytime)
  if (state.view === 'demo' && state.source && !state.pipVisible) {
    setPipVisible(true);
  }
  if (state.view === 'baseline') {
    setPipVisible(false);
  }
}

function switchView(nextView) {
  if (nextView === 'calibrate' && !lightingMgr.baseline) return;
  if (nextView === 'demo' && (!lightingMgr.baseline || !calibrator.isCalibrated())) return;

  if (state.view === 'calibrate' && nextView !== 'calibrate') {
    cancelCalibrationRun();
  }
  state.view = nextView;
  if (nextView === 'calibrate') {
    showCalibrationIntro();
  }
  if (nextView === 'demo') {
    gazeFilter.reset();
    clearDwellState();
  }
  syncStepNav();
}

function setPipVisible(visible) {
  state.pipVisible = visible && Boolean(state.source);
  els.pipWidget.classList.toggle('hidden', !state.pipVisible);
  els.togglePipBtn.textContent = state.pipVisible ? 'Hide Monitor' : 'Pupil Monitor';
}

// ============================================================================
// Lighting Baseline Capture & Drift Alert Handling
// ============================================================================
function startBaselineCapture(inPlace = false) {
  if (!state.source) return;
  state.capturingBaseline = true;
  state.quickRebaselining = inPlace;
  state.alertDismissedUntil = 0;
  lightingMgr.startSampling();

  if (!inPlace) {
    els.baselineProgressWrap.classList.remove('hidden');
    els.baselineProgressFill.style.width = '0%';
    els.captureBaselineBtn.disabled = true;
    els.captureBaselineBtn.textContent = 'Sampling Room Lighting Default…';
    els.baselineStateTag.textContent = 'Sampling…';
  } else {
    els.quickRebaselineBtn.disabled = true;
    els.quickRebaselineBtn.textContent = 'Sampling New Default…';
  }
}

function finishBaselineCapture(baseline) {
  state.capturingBaseline = false;
  const wasInPlace = state.quickRebaselining;
  state.quickRebaselining = false;

  els.baselineProgressWrap.classList.add('hidden');
  els.captureBaselineBtn.disabled = false;
  els.captureBaselineBtn.textContent = 'Re-Capture Room Lighting Default';
  els.proceedToCalBtn.classList.remove('hidden');
  els.baselineStateTag.textContent = `Locked · ${baseline.effectiveLux} lx`;

  els.quickRebaselineBtn.disabled = false;
  els.quickRebaselineBtn.textContent = 'Re-Baseline Lighting Now';
  els.lightingAlertBanner.classList.add('hidden');

  if (wasInPlace) {
    els.lightingChipText.textContent = `Re-Locked · ${baseline.effectiveLux} lx`;
  }
  syncStepNav();
}

function updateLightingUI(metrics, driftEval, nowMs) {
  const luxSuffix = state.alsAvailable ? 'lux (ALS)' : 'est. lux';
  els.diagLux.textContent = `${metrics.effectiveLux} ${luxSuffix} · ${metrics.label}`;

  // Meters
  const lumaPct = Math.min(100, Math.round((metrics.faceLuma / 240) * 100));
  els.meterLumaVal.textContent = `${Math.round(metrics.faceLuma)} / 255`;
  els.meterLumaFill.style.width = `${lumaPct}%`;

  const balPct = Math.max(5, Math.min(95, Math.round(50 + metrics.lrBalance * 95)));
  const balLabel =
    Math.abs(metrics.lrBalance) < 0.08
      ? 'Balanced'
      : metrics.lrBalance < 0
      ? `Left +${Math.round(Math.abs(metrics.lrBalance) * 100)}%`
      : `Right +${Math.round(metrics.lrBalance * 100)}%`;
  els.meterBalanceVal.textContent = balLabel;
  els.meterBalanceFill.style.width = `${balPct}%`;

  els.meterQualityVal.textContent = `${metrics.score} / 100`;
  els.meterQualityFill.style.width = `${metrics.score}%`;

  els.lightingAdvisoryBox.textContent = metrics.advisory;
  els.lightingAdvisoryBox.dataset.tone =
    metrics.status === 'optimal' ? 'optimal' : 'warn';

  // Top status chip & PIP metrics
  els.lightingStatusChip.dataset.state = driftEval.state;
  if (!driftEval.hasBaseline) {
    els.lightingChipText.textContent = 'Baseline Needed';
  } else if (driftEval.state === 'stable') {
    els.lightingChipText.textContent = `Lighting OK · ${metrics.effectiveLux} lx`;
  } else if (driftEval.state === 'shifting') {
    els.lightingChipText.textContent = `Light Shifting (${driftEval.driftPct}%)`;
  } else {
    els.lightingChipText.textContent = `Lighting Changed (${driftEval.driftPct}%)`;
  }

  els.pipLuxText.textContent = `Lux: ${metrics.effectiveLux}`;
  els.pipDriftText.textContent = `Drift: ${driftEval.driftPct}%`;

  // Continuous Lighting Change Alert Banner
  if (
    driftEval.needsRebaseline &&
    !state.capturingBaseline &&
    nowMs > state.alertDismissedUntil
  ) {
    els.lightingAlertReason.textContent = driftEval.reason;
    els.lightingAlertBanner.classList.remove('hidden');
  } else if (!driftEval.needsRebaseline && !state.quickRebaselining) {
    els.lightingAlertBanner.classList.add('hidden');
  }
}

// ============================================================================
// Multi-Dot Calibration Workflow
// ============================================================================
function showCalibrationIntro() {
  state.calRunning = false;
  els.calDotLayer.innerHTML = '';
  els.calIntroCard.classList.remove('hidden');
  els.calActiveHud.classList.add('hidden');
  els.calReportCard.classList.add('hidden');
}

function startCalibrationRun() {
  calibrator.reset();
  state.calRunning = true;
  state.calDotIdx = 0;
  state.calCapturingBurst = false;
  state.calBurstSamples = [];
  state.calDotShownAt = performance.now();

  els.calIntroCard.classList.add('hidden');
  els.calReportCard.classList.add('hidden');
  els.calActiveHud.classList.remove('hidden');

  renderCalibrationDots();
  updateActiveCalHud();
}

function cancelCalibrationRun() {
  state.calRunning = false;
  state.calCapturingBurst = false;
  els.calDotLayer.innerHTML = '';
  showCalibrationIntro();
}

function getActiveCalLayout() {
  return CALIBRATION_LAYOUTS[state.calLayoutKey] || CALIBRATION_LAYOUTS.standard9;
}

function renderCalibrationDots() {
  const layout = getActiveCalLayout();
  els.calDotLayer.innerHTML = '';

  layout.forEach((dot, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'cal-dot';
    btn.id = `calDot-${idx}`;
    btn.style.left = `${dot.nx * 100}%`;
    btn.style.top = `${dot.ny * 100}%`;
    btn.setAttribute('aria-label', `Calibration dot ${idx + 1}: ${dot.label}`);

    if (idx < state.calDotIdx) {
      btn.classList.add('done');
    } else if (idx === state.calDotIdx) {
      btn.classList.add('active');
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('class', 'cal-dot-ring');
      svg.setAttribute('viewBox', '0 0 64 64');
      const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      circle.setAttribute('cx', '32');
      circle.setAttribute('cy', '32');
      circle.setAttribute('r', '29');
      const circ = 2 * Math.PI * 29;
      circle.setAttribute('stroke-dasharray', circ.toFixed(1));
      circle.setAttribute('stroke-dashoffset', circ.toFixed(1));
      circle.id = 'activeCalRingCircle';
      svg.appendChild(circle);
      btn.appendChild(svg);
    }

    btn.addEventListener('click', () => {
      if (state.calRunning && idx === state.calDotIdx) {
        triggerDotBurstCapture();
      }
    });

    els.calDotLayer.appendChild(btn);
  });
}

function updateActiveCalHud() {
  const layout = getActiveCalLayout();
  const dot = layout[state.calDotIdx];
  if (!dot) return;

  els.calProgressTitle.textContent = `Dot ${state.calDotIdx + 1} of ${layout.length} — ${dot.label}`;
  els.calProgressHint.textContent = state.calCapturingBurst
    ? `Measuring pupils (${state.calBurstSamples.length}/${state.calBurstTarget} clean frames)… hold steady`
    : els.calAutoHoldCheck.checked
    ? 'Look directly at the highlighted dot — auto-capturing shortly, or click / press Space.'
    : 'Look directly at the highlighted dot, then click it or press Spacebar.';
}

function triggerDotBurstCapture() {
  if (!state.calRunning || state.calCapturingBurst) return;
  state.calCapturingBurst = true;
  state.calBurstSamples = [];
  const activeEl = document.getElementById(`calDot-${state.calDotIdx}`);
  if (activeEl) activeEl.classList.add('capturing');
  updateActiveCalHud();
}

function stepCalibrationCapture(track, nowPerf) {
  if (!state.calRunning) return;
  const layout = getActiveCalLayout();
  const dot = layout[state.calDotIdx];
  if (!dot) return;

  // In simulator mode, automatically direct virtual pupils at the active dot so calibration measures realistically
  if (state.source === 'simulator') {
    simFeed.setTargetGaze(dot.nx, dot.ny);
  }

  // Optional auto-hold capture after 850ms settle pause so eyes arrive cleanly on the new dot
  if (!state.calCapturingBurst && els.calAutoHoldCheck.checked) {
    const elapsed = nowPerf - state.calDotShownAt;
    if (elapsed >= 850) {
      triggerDotBurstCapture();
    }
  }

  if (!state.calCapturingBurst) return;

  // Skip blink frames or very low confidence frames
  if (!track.isBlink && track.confidence >= 0.3) {
    state.calBurstSamples.push(extractGazeFeatures(track));
  }

  const ratio = Math.min(1, state.calBurstSamples.length / state.calBurstTarget);
  const ringEl = document.getElementById('activeCalRingCircle');
  if (ringEl) {
    const circ = 2 * Math.PI * 29;
    ringEl.setAttribute('stroke-dashoffset', (circ * (1 - ratio)).toFixed(1));
  }
  updateActiveCalHud();

  if (state.calBurstSamples.length >= state.calBurstTarget) {
    calibrator.recordDot(dot.id, dot.nx, dot.ny, state.calBurstSamples);
    state.calCapturingBurst = false;
    state.calBurstSamples = [];
    state.calDotIdx++;
    state.calDotShownAt = nowPerf;

    if (state.calDotIdx >= layout.length) {
      completeCalibrationRun();
    } else {
      renderCalibrationDots();
      updateActiveCalHud();
    }
  }
}

function completeCalibrationRun() {
  state.calRunning = false;
  els.calDotLayer.innerHTML = '';
  els.calActiveHud.classList.add('hidden');

  const report = calibrator.train();
  if (!report) {
    showCalibrationIntro();
    return;
  }

  els.repQualityVal.textContent = `${report.qualityScore}%`;
  els.repErrorVal.textContent = `±${report.cvErrorPct}%`;
  els.repModelVal.textContent = report.modelLabel;
  els.calReportSubtitle.textContent = `Fitted ${report.totalSamples} clean eye samples across ${report.dotCount} dots (Ridge λ=${report.selectedLambda}).`;

  drawCalibrationAccuracyPlot(report);
  els.calReportCard.classList.remove('hidden');
  syncStepNav();
}

function drawCalibrationAccuracyPlot(report) {
  const canvas = els.calAccuracyCanvas;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  const cs = getComputedStyle(document.documentElement);
  const colAccent = cs.getPropertyValue('--accent').trim() || '#1078d4';
  const colSuccess = cs.getPropertyValue('--success').trim() || '#24945e';
  const colMuted = cs.getPropertyValue('--border-strong').trim() || '#888';

  ctx.clearRect(0, 0, w, h);

  const padX = 24;
  const padY = 16;
  const innerW = w - padX * 2;
  const innerH = h - padY * 2;

  for (const d of report.dotSummaries) {
    const tx = padX + d.targetX * innerW;
    const ty = padY + d.targetY * innerH;
    const px = padX + d.predX * innerW;
    const py = padY + d.predY * innerH;

    // Error connector
    ctx.strokeStyle = colMuted;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(px, py);
    ctx.stroke();

    // True dot ring
    ctx.strokeStyle = colAccent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(tx, ty, 6, 0, Math.PI * 2);
    ctx.stroke();

    // Predicted gaze point
    ctx.fillStyle = colSuccess;
    ctx.beginPath();
    ctx.arc(px, py, 3.8, 0, Math.PI * 2);
    ctx.fill();
  }
}

// ============================================================================
// Demo Screen: Gaze Circle, Dwell-to-Tap, Touch Ripples, and MacBook Controls
// ============================================================================
function clearDwellState() {
  if (state.dwellTarget) {
    state.dwellTarget.classList.remove('gaze-hover');
    state.dwellTarget = null;
  }
  state.dwellStartMs = 0;
  els.gazeDwellArc.setAttribute('stroke-dashoffset', DWELL_ARC_CIRCUMF.toFixed(1));
}

function spawnTouchRipple(x, y) {
  const el = document.createElement('div');
  el.className = 'touch-ripple';
  el.style.left = `${x}px`;
  el.style.top = `${y}px`;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 540);
}

function dropArenaMark(clientX, clientY) {
  const rect = els.panelPointCanvas.getBoundingClientRect();
  if (
    clientX < rect.left ||
    clientX > rect.right ||
    clientY < rect.top ||
    clientY > rect.bottom
  ) {
    return;
  }
  const mark = document.createElement('div');
  mark.className = 'touch-mark';
  mark.style.left = `${clientX - rect.left}px`;
  mark.style.top = `${clientY - rect.top}px`;
  els.panelPointCanvas.appendChild(mark);
}

/**
 * Find the nearest interactive touch target under or near the gaze circle
 * (magnetic +14px eye-tracking tolerance makes gaze clicking feel effortless).
 */
function findGazeInteractiveTarget(x, y) {
  const container =
    state.demoTab === 'point' ? els.panelPointCanvas : els.panelTouchControls;
  const candidates = container.querySelectorAll('[data-gaze-interactive="true"]');
  const margin = 14;
  let bestEl = null;
  let bestDist = Infinity;

  for (const el of candidates) {
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    if (
      x >= r.left - margin &&
      x <= r.right + margin &&
      y >= r.top - margin &&
      y <= r.bottom + margin
    ) {
      const cx = (r.left + r.right) * 0.5;
      const cy = (r.top + r.bottom) * 0.5;
      const dist = Math.hypot(x - cx, y - cy);
      if (dist < bestDist) {
        bestDist = dist;
        bestEl = el;
      }
    }
  }
  return bestEl;
}

function fireGazeTap(triggerLabel = 'Gaze') {
  if (state.view !== 'demo') return;
  const x = state.gazeX;
  const y = state.gazeY;
  spawnTouchRipple(x, y);
  els.lastTapLabel.textContent = `${triggerLabel} (${Math.round(x)}, ${Math.round(y)})`;

  const hit = findGazeInteractiveTarget(x, y);
  if (hit) {
    hit.click();
  } else if (state.demoTab === 'point') {
    dropArenaMark(x, y);
  }
}

function updateGazeDemo(track, nowMs) {
  if (state.view !== 'demo' || !calibrator.isCalibrated()) return;

  els.gazeCursor.classList.toggle('blinking', track.isBlink);
  els.blinkStateLabel.textContent = track.isBlink ? 'Blink (Gaze Frozen)' : 'Eyes Open';

  if (track.doubleBlinkEvent && els.optDoubleBlink.checked) {
    fireGazeTap('Double-Blink');
  }

  // Freeze cursor coordinates during a blink to eliminate eyelid downward spikes
  if (!track.isBlink && track.confidence >= 0.28) {
    const feat = extractGazeFeatures(track);
    const pred = calibrator.predict(feat);
    if (pred) {
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const rawX = Math.max(12, Math.min(vw - 12, pred.nx * vw));
      const rawY = Math.max(12, Math.min(vh - 12, pred.ny * vh));
      const smooth = gazeFilter.filter(rawX, rawY, nowMs);
      state.gazeX = smooth.x;
      state.gazeY = smooth.y;
    }
  }

  els.gazeCursor.style.transform = `translate3d(${state.gazeX.toFixed(1)}px, ${state.gazeY.toFixed(1)}px, 0)`;
  els.gazeCoordsLabel.textContent = `${Math.round(state.gazeX)}, ${Math.round(state.gazeY)}`;

  // Optional subtle gaze trail
  if (els.optTrail.checked && !track.isBlink && nowMs - state.lastTrailAt > 48) {
    state.lastTrailAt = nowMs;
    const dot = document.createElement('div');
    dot.className = 'gaze-trail-dot';
    dot.style.left = `${state.gazeX}px`;
    dot.style.top = `${state.gazeY}px`;
    dot.style.opacity = '0.32';
    document.body.appendChild(dot);
    state.trailDots.push(dot);
    setTimeout(() => {
      dot.remove();
      const idx = state.trailDots.indexOf(dot);
      if (idx >= 0) state.trailDots.splice(idx, 1);
    }, 320);
  }

  // Dwell-to-Tap interaction
  const hovered = !track.isBlink ? findGazeInteractiveTarget(state.gazeX, state.gazeY) : null;
  if (hovered !== state.dwellTarget) {
    clearDwellState();
    if (hovered) {
      state.dwellTarget = hovered;
      state.dwellTarget.classList.add('gaze-hover');
      state.dwellStartMs = nowMs;
    }
  }

  if (state.dwellTarget && els.optDwellTap.checked && nowMs >= state.dwellCooldownUntil) {
    const elapsed = nowMs - state.dwellStartMs;
    const pct = Math.min(1, elapsed / state.dwellDurationMs);
    els.gazeDwellArc.setAttribute(
      'stroke-dashoffset',
      (DWELL_ARC_CIRCUMF * (1 - pct)).toFixed(1)
    );
    if (pct >= 1) {
      state.dwellCooldownUntil = nowMs + 950;
      const targetToClick = state.dwellTarget;
      clearDwellState();
      spawnTouchRipple(state.gazeX, state.gazeY);
      els.lastTapLabel.textContent = `Dwell (${Math.round(state.gazeX)}, ${Math.round(state.gazeY)})`;
      targetToClick.click();
    }
  } else {
    els.gazeDwellArc.setAttribute('stroke-dashoffset', DWELL_ARC_CIRCUMF.toFixed(1));
  }
}

// Build interactive MacBook Touch Controls
function initTouchControls() {
  // Quick Toggle Tiles
  els.panelTouchControls.querySelectorAll('.gaze-tile').forEach((tile) => {
    tile.addEventListener('click', () => {
      const next = tile.getAttribute('aria-pressed') !== 'true';
      tile.setAttribute('aria-pressed', String(next));
      const sub = tile.querySelector('.gaze-tile-sub');
      const title = tile.querySelector('.gaze-tile-title').textContent;
      if (title === 'Wi-Fi') sub.textContent = next ? 'Connected' : 'Off';
      else if (title === 'Do Not Disturb') sub.textContent = next ? 'Active' : 'Off';
      else if (title === 'Keyboard Light') sub.textContent = next ? 'Auto' : 'Off';
      else if (title === 'AirDrop') sub.textContent = next ? 'Everyone' : 'Contacts Only';
    });
  });

  // Stepped Brightness & Volume Bars
  const renderBar = (container, currentStep, labelEl, onSelect) => {
    container.innerHTML = '';
    for (let i = 1; i <= 6; i++) {
      const seg = document.createElement('button');
      seg.type = 'button';
      seg.className = `slider-seg${i <= currentStep ? ' filled' : ''}`;
      seg.dataset.gazeInteractive = 'true';
      seg.textContent = `${Math.round((i / 6) * 100)}`;
      seg.addEventListener('click', () => onSelect(i));
      container.appendChild(seg);
    }
    labelEl.textContent = `${Math.round((currentStep / 6) * 100)}%`;
  };

  const refreshBars = () => {
    renderBar(els.brightnessBar, state.brightnessStep, els.brightnessPctLabel, (v) => {
      state.brightnessStep = v;
      refreshBars();
    });
    renderBar(els.volumeBar, state.volumeStep, els.volumePctLabel, (v) => {
      state.volumeStep = v;
      refreshBars();
    });
  };
  refreshBars();

  // Media Deck
  const refreshMedia = () => {
    els.mediaTrackLabel.textContent = `${MEDIA_TRACKS[state.mediaIndex]} — ${
      state.mediaPlaying ? 'Playing' : 'Paused'
    }`;
    els.mediaPlayBtn.textContent = state.mediaPlaying ? 'Pause' : 'Play';
  };
  els.mediaPlayBtn.addEventListener('click', () => {
    state.mediaPlaying = !state.mediaPlaying;
    refreshMedia();
  });
  els.mediaPrevBtn.addEventListener('click', () => {
    state.mediaIndex = (state.mediaIndex - 1 + MEDIA_TRACKS.length) % MEDIA_TRACKS.length;
    refreshMedia();
  });
  els.mediaNextBtn.addEventListener('click', () => {
    state.mediaIndex = (state.mediaIndex + 1) % MEDIA_TRACKS.length;
    refreshMedia();
  });
  refreshMedia();

  // Target Arena Button
  const moveTargetNext = () => {
    state.targetIndex = (state.targetIndex + 1) % ARENA_TARGETS.length;
    const pos = ARENA_TARGETS[state.targetIndex];
    els.activeGazeTarget.style.left = `${pos.x}%`;
    els.activeGazeTarget.style.top = `${pos.y}%`;
    els.activeGazeTarget.textContent = String(state.targetHits + 1);
  };

  els.activeGazeTarget.addEventListener('click', () => {
    state.targetHits++;
    els.targetHitsLabel.textContent = String(state.targetHits);
    els.activeGazeTarget.classList.add('hit');
    setTimeout(() => {
      els.activeGazeTarget.classList.remove('hit');
      moveTargetNext();
    }, 180);
  });

  els.spawnTargetBtn.addEventListener('click', moveTargetNext);
  els.clearMarksBtn.addEventListener('click', () => {
    els.panelPointCanvas.querySelectorAll('.touch-mark').forEach((m) => m.remove());
  });
}

// ============================================================================
// Camera Preview Overlay Drawing (Face Guide, Eye ROIs, Sub-Pixel Crosshairs)
// ============================================================================
function drawVisionOverlay(targetCtx, track, lighting, showFaceGuide) {
  targetCtx.drawImage(els.procCanvas, 0, 0, FRAME_W, FRAME_H);

  // Subtle Face-ID-style alignment oval on Step 1
  if (showFaceGuide) {
    targetCtx.save();
    targetCtx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
    targetCtx.lineWidth = 1.5;
    targetCtx.setLineDash([5, 5]);
    targetCtx.beginPath();
    targetCtx.ellipse(FRAME_W * 0.5, FRAME_H * 0.49, 64, 80, 0, 0, Math.PI * 2);
    targetCtx.stroke();
    targetCtx.restore();
  }

  if (!track) return;

  // Detected face frame
  targetCtx.strokeStyle = track.face.detected
    ? 'rgba(56, 189, 248, 0.45)'
    : 'rgba(251, 191, 36, 0.45)';
  targetCtx.lineWidth = 1.2;
  targetCtx.strokeRect(track.face.x, track.face.y, track.face.w, track.face.h);

  // Left & Right Eye ROIs + Sub-Pixel Pupil Crosshairs
  const drawEyeOverlay = (roi, pupil) => {
    targetCtx.strokeStyle = track.isBlink
      ? 'rgba(245, 158, 11, 0.85)'
      : 'rgba(34, 197, 94, 0.85)';
    targetCtx.lineWidth = 1.4;
    targetCtx.strokeRect(roi.x, roi.y, roi.w, roi.h);

    if (!track.isBlink) {
      const px = pupil.frameX;
      const py = pupil.frameY;
      targetCtx.strokeStyle = '#38bdf8';
      targetCtx.lineWidth = 1.6;
      targetCtx.beginPath();
      targetCtx.moveTo(px - 6, py);
      targetCtx.lineTo(px + 6, py);
      targetCtx.moveTo(px, py - 6);
      targetCtx.lineTo(px, py + 6);
      targetCtx.stroke();

      targetCtx.fillStyle = '#ffffff';
      targetCtx.beginPath();
      targetCtx.arc(px, py, 2, 0, Math.PI * 2);
      targetCtx.fill();
    }
  };

  drawEyeOverlay(track.leftROI, track.left);
  drawEyeOverlay(track.rightROI, track.right);

  // Subtle corner status tag
  if (lighting) {
    targetCtx.fillStyle = 'rgba(15, 23, 42, 0.68)';
    targetCtx.fillRect(8, 8, 128, 22);
    targetCtx.fillStyle = '#f8fafc';
    targetCtx.font = '11px ui-monospace, SFMono-Regular, monospace';
    targetCtx.fillText(
      track.isBlink
        ? 'BLINK DETECTED'
        : `CONF ${Math.round(track.confidence * 100)}% · ${lighting.effectiveLux}lx`,
      14,
      23
    );
  }
}

// ============================================================================
// Main Real-Time Frame Loop (~30fps CV & Gaze Pipeline)
// ============================================================================
function ensureLoopRunning() {
  if (state.rafId !== null) return;
  const tick = (nowPerf) => {
    state.rafId = requestAnimationFrame(tick);
    processFrameStep(nowPerf);
  };
  state.rafId = requestAnimationFrame(tick);
}

function processFrameStep(nowPerf) {
  if (!state.source) return;
  const nowMs = Date.now();
  let imageData = null;

  if (state.source === 'webcam') {
    if (els.webcamVideo.readyState < 2) return;
    // Mirror horizontally so looking left moves left on screen
    procCtx.save();
    procCtx.scale(-1, 1);
    procCtx.drawImage(els.webcamVideo, -FRAME_W, 0, FRAME_W, FRAME_H);
    procCtx.restore();
    imageData = procCtx.getImageData(0, 0, FRAME_W, FRAME_H);
  } else if (state.source === 'simulator') {
    if (!state.calRunning) {
      simFeed.setTargetGaze(state.pointerNormX, state.pointerNormY);
    }
    imageData = simFeed.renderToContext(procCtx, nowMs);
  }

  if (!imageData) return;

  // 1. Optical Photometry (+ Hardware ALS when present)
  const effectiveHwLux =
    state.source === 'simulator'
      ? null
      : state.alsAvailable
      ? state.hardwareLux
      : null;
  const lighting = analyzeFrameLighting(
    imageData.data,
    FRAME_W,
    FRAME_H,
    effectiveHwLux
  );
  state.lastLighting = lighting;

  // 2. Startup / Re-Baseline Sampling OR Continuous Drift Watchdog
  if (state.capturingBaseline) {
    const cap = lightingMgr.addBaselineSample(lighting);
    const pct = Math.round(cap.progress * 100);
    if (!state.quickRebaselining) {
      els.baselineProgressFill.style.width = `${pct}%`;
    } else {
      els.quickRebaselineBtn.textContent = `Sampling… ${pct}%`;
    }
    if (cap.complete) {
      finishBaselineCapture(cap.baseline);
    }
  }
  const driftEval = lightingMgr.monitor(lighting, nowMs);

  // 3. Face, Eye ROI, Sub-Pixel Timm & Barth Pupil & Blink Tracking
  const track = tracker.processFrame(
    imageData.data,
    FRAME_W,
    FRAME_H,
    lightingMgr.baseline,
    nowMs
  );
  state.lastTrack = track;

  // 4. Render Camera Preview(s)
  if (state.view === 'baseline') {
    drawVisionOverlay(baselineCtx, track, lighting, true);
  }
  if (state.pipVisible) {
    drawVisionOverlay(pipCtx, track, lighting, false);
  }

  // 5. Calibration OR Gaze-Touch Demo Pipeline
  if (state.view === 'calibrate' && state.calRunning) {
    stepCalibrationCapture(track, nowPerf);
  } else if (state.view === 'demo') {
    updateGazeDemo(track, nowMs);
  }

  // 6. Throttled UI Telemetry Updates (~8Hz for crisp readable numbers)
  if (nowMs - state.lastUiUpdateMs >= 120) {
    state.lastUiUpdateMs = nowMs;
    updateLightingUI(lighting, driftEval, nowMs);
    els.pupilTelemetryText.textContent = track.isBlink
      ? 'Pupils: Blink'
      : `L(${track.left.relX.toFixed(2)}, ${track.left.relY.toFixed(2)}) · R(${track.right.relX.toFixed(2)}, ${track.right.relY.toFixed(2)})`;
  }
}

// ============================================================================
// Event Wiring
// ============================================================================
function bindEvents() {
  // Navigation
  els.navStepBaseline.addEventListener('click', () => switchView('baseline'));
  els.navStepCalibrate.addEventListener('click', () => switchView('calibrate'));
  els.navStepDemo.addEventListener('click', () => switchView('demo'));
  els.lightingStatusChip.addEventListener('click', () => switchView('baseline'));

  els.togglePipBtn.addEventListener('click', () => setPipVisible(!state.pipVisible));
  els.closePipBtn.addEventListener('click', () => setPipVisible(false));

  // Theme toggle
  els.toggleThemeBtn.addEventListener('click', () => {
    const root = document.documentElement;
    const isDark =
      root.dataset.theme === 'dark' ||
      (!root.dataset.theme && window.matchMedia('(prefers-color-scheme: dark)').matches);
    root.dataset.theme = isDark ? 'light' : 'dark';
    if (calibrator.report) {
      drawCalibrationAccuracyPlot(calibrator.report);
    }
  });

  // Camera & Simulator controls
  els.startLiveCameraBtn.addEventListener('click', startLiveCamera);
  els.startSimCameraBtn.addEventListener('click', startSimulatorCamera);

  // Eye anchor nudges
  els.nudgeUpBtn.addEventListener('click', () => tracker.nudgeEyeAnchor(0, -3));
  els.nudgeDownBtn.addEventListener('click', () => tracker.nudgeEyeAnchor(0, 3));
  els.nudgeLeftBtn.addEventListener('click', () => tracker.nudgeEyeAnchor(-3, 0));
  els.nudgeRightBtn.addEventListener('click', () => tracker.nudgeEyeAnchor(3, 0));
  els.resetAnchorBtn.addEventListener('click', () => tracker.resetEyeAnchor());

  // Baseline capture & alert banner actions
  els.captureBaselineBtn.addEventListener('click', () => startBaselineCapture(false));
  els.proceedToCalBtn.addEventListener('click', () => switchView('calibrate'));

  els.quickRebaselineBtn.addEventListener('click', () => startBaselineCapture(true));
  els.alertRecalibrateBtn.addEventListener('click', () => {
    els.lightingAlertBanner.classList.add('hidden');
    switchView('baseline');
    startBaselineCapture(false);
  });
  els.dismissAlertBtn.addEventListener('click', () => {
    state.alertDismissedUntil = Date.now() + 20000;
    els.lightingAlertBanner.classList.add('hidden');
  });

  // Calibration controls
  document.querySelectorAll('.cal-layout-opt').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.calLayoutKey = btn.dataset.layout;
      document.querySelectorAll('.cal-layout-opt').forEach((b) => {
        b.classList.toggle('btn-primary', b === btn);
      });
    });
  });
  els.startCalRunBtn.addEventListener('click', startCalibrationRun);
  els.skipCalBackBtn.addEventListener('click', () => switchView('baseline'));
  els.calCaptureNowBtn.addEventListener('click', triggerDotBurstCapture);
  els.calCancelBtn.addEventListener('click', cancelCalibrationRun);
  els.enterDemoBtn.addEventListener('click', () => switchView('demo'));
  els.recalibrateBtn.addEventListener('click', showCalibrationIntro);
  els.demoRecalBtn.addEventListener('click', () => switchView('calibrate'));

  // Demo Sub-View Tabs
  els.tabPointCanvas.addEventListener('click', () => {
    state.demoTab = 'point';
    els.tabPointCanvas.classList.add('active');
    els.tabTouchControls.classList.remove('active');
    els.panelPointCanvas.classList.remove('hidden');
    els.panelTouchControls.classList.add('hidden');
    clearDwellState();
  });
  els.tabTouchControls.addEventListener('click', () => {
    state.demoTab = 'controls';
    els.tabTouchControls.classList.add('active');
    els.tabPointCanvas.classList.remove('active');
    els.panelTouchControls.classList.remove('hidden');
    els.panelPointCanvas.classList.add('hidden');
    clearDwellState();
  });

  // Smoothing slider -> One-Euro Filter tuning
  els.optSmoothing.addEventListener('input', () => {
    const v = Number(els.optSmoothing.value); // 1 (snappy) .. 10 (ultra smooth)
    const minCutoff = 2.4 - v * 0.19;
    const beta = 0.22 - v * 0.018;
    gazeFilter.setParams(Math.max(0.35, minCutoff), Math.max(0.015, beta));
  });

  // Keyboard shortcuts (Spacebar triggers Calibration Dot Measure OR Gaze Tap!)
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && !e.repeat) {
      if (state.view === 'calibrate' && state.calRunning) {
        e.preventDefault();
        triggerDotBurstCapture();
      } else if (state.view === 'demo') {
        e.preventDefault();
        fireGazeTap('Space');
      }
    }
  });

  // Track pointer position for Simulator virtual gaze & optional implicit refinement on click
  window.addEventListener('pointermove', (e) => {
    state.pointerNormX = e.clientX / Math.max(1, window.innerWidth);
    state.pointerNormY = e.clientY / Math.max(1, window.innerHeight);
  });

  els.panelPointCanvas.addEventListener('pointerdown', (e) => {
    if (e.target === els.activeGazeTarget || e.target.closest('button')) return;
    if (state.view === 'demo') {
      spawnTouchRipple(e.clientX, e.clientY);
      dropArenaMark(e.clientX, e.clientY);
      if (
        els.optRefineClick.checked &&
        state.lastTrack &&
        !state.lastTrack.isBlink &&
        state.lastTrack.confidence >= 0.4 &&
        state.source === 'webcam'
      ) {
        const nx = e.clientX / Math.max(1, window.innerWidth);
        const ny = e.clientY / Math.max(1, window.innerHeight);
        calibrator.addLiveAnchor(nx, ny, extractGazeFeatures(state.lastTrack));
      }
    }
  });
}

// ============================================================================
// Bootstrap (Always requires fresh default room lighting baseline on open)
// ============================================================================
probePlatformSensors();
initTouchControls();
bindEvents();
syncStepNav();
