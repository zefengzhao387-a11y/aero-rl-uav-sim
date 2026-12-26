'use strict';

const scenarios = {
  multi_goal_obs: { code: '03', name: '百米多目标佯攻', desc: 'DEIM + IMM 全链路 · 三塔百米空旷拦截' },
  low_to_high: { code: '01', name: '百米低空爬升', desc: 'DEIM + IMM 全链路 · 远距窄视场追踪' },
  high_to_low: { code: '02', name: '百米高空俯冲', desc: 'DEIM + IMM 全链路 · 远距低位拦截' },
};
const outcomes = {
  captured: '拦截成功',
  collided: '碰撞障碍物',
  goal_breached: '目标塔失守',
  timeout: '拦截超时',
};
const methods = { ResidualRL: '残差 RL', PIP: '几何 PIP', APN: '比例 APN' };
const sounds = createSound();
const defaults = { scenario: 'multi_goal_obs', wind: 2, noise: 1, seed: 7 };
const motionQuery = matchMedia('(prefers-reduced-motion: reduce)');
const speeds = [0.25, 0.5, 1, 1.5, 2];
const control = {
  ...defaults,
  method: 'ResidualRL',
  opponent: 'PIP',
  split: false,
  cam: 'action',
  previous: 'action',
  theme: 'day',
  scene: 'meadow',
  quality: 'high',
  guides: false,
  trails: true,
  fpv: true,
  live3dDet: false,
  loop: true,
  cinema: false,
  playing: false,
  started: false,
  speed: 1,
  time: 0,
  hold: 0,
  source: '',
  duration: 0,
  loading: false,
  recording: false,
};
const canvas = $('glMain'),
  miniCanvas = $('glFpv');
let renderer, world, weather, station, optics, orbit, fpvCam, meadow, meadowRoot;
let first,
  second,
  bounds,
  beliefs = [],
  qualityDefault;
let width = 0,
  height = 0,
  refreshSize = true,
  refreshFpv = true,
  stageReady = false;
let lastFrame = 0,
  lastMiniFrame = 0,
  lastTelemetry = 0,
  ambient = 0,
  idleBlend = 1;
let toastTimer,
  recorder,
  recordInterval,
  loadTicket = 0,
  staticPromise,
  pack,
  benchmark;
let refreshCharts = [],
  wasPlaying = false;
const padSeed = (n) => '#' + String(n).padStart(2, '0');
const narrowSplit = () => innerWidth <= 625 && innerHeight > 500;
function toast(message, ms = 2300) {
  clearTimeout(toastTimer);
  setText('toast', message);
  $('toast').hidden = false;
  toastTimer = setTimeout(() => ($('toast').hidden = true), ms);
}
function fail(message) {
  $('loader').hidden = false;
  $('loader').classList.remove('done');
  $('retry').hidden = false;
  setText('loadMessage', message);
}
function buttonState(id, active) {
  $(id).setAttribute('aria-pressed', String(active));
}
function loaderDone() {
  $('loader').classList.add('done');
  window.setTimeout(() => {
    $('loader').hidden = true;
  }, 370);
}
function timelineUpdate() {
  const t = Math.min(control.duration, control.time);
  $('scrubber').value = t;
  meter($('scrubber'));
  setText('timeText', clockText(t));
  $('scrubber').setAttribute('aria-valuetext', t.toFixed(2) + ' 秒');
}
function syncUI() {
  const cfg = scenarios[control.scenario];
  setText('missionNo', 'MISSION ' + cfg.code);
  setText('placeName', control.scene === 'meadow' ? '风栖谷' : '海湾试验场');
  document.body.classList.toggle('meadow-mode', control.scene === 'meadow');
  $('cam_field').hidden = control.scene !== 'meadow';
  for (const b of document.querySelectorAll('[data-scene]')) {
    b.setAttribute('aria-pressed', String(control.scene === b.dataset.scene));
  }
  setText('missionName', cfg.name);
  setText('missionDesc', cfg.desc);
  document.body.classList.toggle('pk-mode', control.split);
  document.body.classList.toggle('cinema-mode', control.cinema);
  $('flightHUD').inert = control.cinema;
  $('exitCinema').hidden = !control.cinema;
  $('pipDock').hidden = !control.fpv;
  if ($('live3dDetWrap')) $('live3dDetWrap').hidden = !!pack;
  $('pkRightTitle').textContent = methods[control.opponent];
  buttonState('btnPK', control.split);
  buttonState('loopBtn', control.loop);
  setText('seedText', padSeed(control.seed));
  setText('spdBtn', speeds[control.speed] + '×');
  $('seedQuickBtn').disabled = !!pack && pack.seeds.length < 2;
  $('playBtn').disabled = !first?.ep || control.loading;
  const done = control.time >= control.duration && control.duration > 0;
  setIcon($('playBtn'), control.playing ? 'pause' : done ? 'replay' : 'play');
  setText(
    'playLabel',
    control.playing ? '暂停仿真' : done ? '再次推演' : control.started ? '继续仿真' : '开始仿真'
  );
  document.querySelectorAll('[data-cam]').forEach((b) => buttonState(b.id, b.dataset.cam === control.cam));
  document
    .querySelectorAll('[data-algo]')
    .forEach((b) => buttonState(b.id, b.dataset.algo === (control.split ? 'ResidualRL' : control.method)));
  document
    .querySelectorAll('[data-theme]')
    .forEach((b) => buttonState(b.id, b.dataset.theme === control.theme));
  setText('totalTime', clockText(control.duration));
  $('scrubber').max = control.duration || 1;
  timelineUpdate();
  const muted = control.cinema || control.split;
  if (muted) refreshFpv = true;
  sounds.playing(control.playing && !done);
}
function unpackEpisode(ep) {
  if (!ep?.compact) return ep;
  return {
    ...ep,
    compact: false,
    frames: ep.frames.map((a) => ({
      own: a.slice(0, 3),
      tgt: a.slice(3, 6),
      tgt_vel: [a[6], a[7], 0],
      est: a.slice(8, 11),
      pip: a.slice(11, 14),
      yaw: a[14],
      pitch: a[15],
      roll: a[16],
      in_fov: !!a[17],
      sep: a[18],
      sigma: a[19],
      t_eq: a[20],
      belief: a.slice(21),
    })),
  };
}
async function jsonRequest(url) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 45000);
  try {
    const res = await fetch(url, { signal: controller.signal });
    if (!res.ok) throw new Error('服务返回 ' + res.status);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}
async function loadReplayPack() {
  if (!staticPromise)
    staticPromise = window.AERO_PACK ? Promise.resolve(window.AERO_PACK) : jsonRequest('./sim_pack.json');
  pack = await staticPromise;
  if (!pack?.episodes || !pack.seeds?.length) throw new Error('缺少轨迹数据');
}
async function episodeFor(config, method) {
  const { scenario, wind, noise, seed } = config;
  if (pack) {
    const data = pack.episodes[scenario]?.[method]?.[String(seed)];
    if (!data) throw new Error('没有对应的预录轨迹');
    return unpackEpisode(data);
  }
  const params = new URLSearchParams({ scenario, method, wind, noise, seed });
  return await jsonRequest('./api/simulate?' + params);
}
function setFlight(view, ep) {
  view.ep = ep;
  view.rig.setEpisode(ep);
  let count = 0;
  view.keep = ep.frames.map((f, i) => {
    count += +f.in_fov;
    return ((count * 100) / (i + 1)).toFixed(1);
  });
  view.endAge = -1;
  view.state = sampleFlight(ep, 0);
}
async function runSim(changes = {}, autoplay = true) {
  const ticket = ++loadTicket;
  const config = { ...control, ...changes };
  const resuming = control.playing;
  control.loading = true;
  control.playing = false;
  syncUI();
  const waitNote = setTimeout(() => {
    if (stageReady && ticket === loadTicket) toast('正在推演新航迹…', 16000);
  }, 420);
  try {
    if (!pack && (document.documentElement.dataset.source === 'replay' || window.AERO_PACK))
      await loadReplayPack();
    let a;
    const lead = config.split ? 'ResidualRL' : config.method;
    if (!pack) {
      try {
        a = await episodeFor(config, lead);
      } catch (error) {
        // Only the initial page load can infer a static host. Never silently change a live run into a replay.
        if (control.source === 'live') throw error;
        await loadReplayPack();
      }
    }
    if (pack) {
      config.wind = 2;
      config.noise = 1;
      if (!pack.seeds.includes(config.seed)) config.seed = pack.seeds[0];
      a = await episodeFor(config, lead);
    }
    if (ticket !== loadTicket) return;
    // The live Python endpoint seeds its RNG per request. Load the two methods in order.
    const b = config.split ? await episodeFor(config, config.opponent) : null;
    if (ticket !== loadTicket) return;
    if (!a?.frames?.length || (config.split && !b?.frames?.length)) throw new Error('没有可用帧');
    for (const k of ['scenario', 'method', 'split', 'opponent', 'seed', 'wind', 'noise'])
      control[k] = config[k];
    control.duration = Math.max(durationOf(a), b ? durationOf(b) : 0);
    control.source = pack ? 'replay' : 'live';
    setFlight(first, a);
    station.layout(a);
    // Match both half angles returned by the simulator, even in the expanded feed.
    const sensorRatio = fpvAspect(a);
    $('fpvCard').style.setProperty('--sensor-ratio', String(sensorRatio));
    if (b) {
      if (!second) second = makeView();
      setFlight(second, b);
    }
    if (second) second.rig.group.visible = false;
    first.rig.group.visible = true;
    bounds = frameBounds(b ? [a, b] : [a]);
    beliefs = buildBeliefs(a);
    setText(
      'dataSource',
      pack
        ? '当前使用预录轨迹，共有 ' + pack.seeds.length + ' 组种子。风速与噪声由记录决定。'
        : '当前使用本机仿真服务。修改物理参数后点击「应用并推演」重新计算轨迹。'
    );
    control.started = autoplay;
    control.playing = autoplay;
    control.time = 0;
    control.hold = 0;
    lastFrame = 0;
    refreshFpv = refreshSize = true;
    lastTelemetry = 0;
    $('hudBanner').hidden = true;
    $('toast').hidden = true;
    if (autoplay) sounds.cue('play');
    if ($('drawer').open) syncForm();
  } catch (error) {
    if (ticket !== loadTicket) return;
    if (!first?.ep) throw error;
    control.playing = resuming;
    toast('推演未完成，请检查仿真服务。已保留上一条轨迹。', 4200);
  } finally {
    clearTimeout(waitNote);
    if (ticket === loadTicket) {
      control.loading = false;
      syncUI();
    }
  }
}
function playPause() {
  if (control.loading || !first?.ep) return;
  if (!control.playing && control.time >= control.duration) restart();
  else {
    control.playing = !control.playing;
    if (control.playing) {
      lastFrame = 0;
      control.started = true;
      sounds.cue('play');
    }
    syncUI();
  }
}
function restart() {
  if (!first?.ep || control.loading) return;
  lastFrame = 0;
  control.time = 0;
  control.hold = 0;
  control.playing = control.started = true;
  $('hudBanner').hidden = true;
  refreshFpv = true;
  for (const v of [first, second]) if (v) v.endAge = -1;
  sounds.cue('play');
  syncUI();
}
function scrub(t) {
  control.playing = false;
  control.started = true;
  control.time = clamp(t, 0, control.duration);
  control.hold = 0;
  $('hudBanner').hidden = true;
  refreshFpv = true;
  lastTelemetry = 0;
  for (const v of [first, second]) if (v?.ep) v.endAge = control.time >= durationOf(v.ep) ? 0.92 : -1;
  syncUI();
}
function nextSeed() {
  if (!first?.ep || control.loading || (pack && pack.seeds.length < 2)) return;
  const seed = pack
    ? pack.seeds[(pack.seeds.indexOf(control.seed) + 1) % pack.seeds.length]
    : (control.seed % 60) + 1;
  runSim({ seed });
}
function setCam(mode) {
  if (control.cam === mode) return;
  if (mode !== 'top') control.previous = mode;
  control.cam = mode;
  syncUI();
  sounds.cue('tap');
}
function toggleCinema() {
  control.cinema = !control.cinema;
  syncUI();
  refreshFpv = true;
}
function togglePip() {
  const el = $('pipDock'),
    big = el.classList.toggle('expanded');
  $('fpvCard').setAttribute('aria-expanded', String(big));
  $('fpvCard').setAttribute('aria-label', big ? '缩小机载视角' : '放大机载视角');
  setIcon($('fpvExpand'), big ? 'shrink' : 'expand');
  refreshFpv = true;
}
function createSound() {
  let context,
    master,
    motor,
    hum,
    tone,
    low,
    enabled = false,
    moving = false;
  const bus = () => {
    if (master) master.gain.setTargetAtTime(enabled && !document.hidden ? 0.68 : 0, context.currentTime, 0.048);
  };
  function updateHum() {
    if (motor) motor.gain.setTargetAtTime(moving ? 0.025 : 0.001, context.currentTime, 0.099);
    bus();
  }
  function cue(type) {
    if (!enabled || !context) return;
    const notes = { play: [394, 590], success: [659, 880, 1318], fail: [196, 123], tap: [754] };
    const volume = type === 'tap' ? 0.028 : 0.078;
    (notes[type] || notes.tap).forEach((freq, i) => {
      const osc = context.createOscillator(),
        gain = context.createGain(),
        t = context.currentTime + i * 0.071;
      osc.type = type === 'fail' ? 'triangle' : 'sine';
      osc.frequency.value = freq;
      osc.connect(gain);
      gain.connect(master);
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(volume, t + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + (type === 'tap' ? 0.09 : 0.29));
      osc.start(t);
      osc.stop(t + 0.31);
    });
  }
  return {
    cue,
    visibility: bus,
    playing(v) {
      moving = v;
      updateHum();
    },
    speed(mps) {
      if (!context || !enabled) return;
      const hz = 91 + mps * 4.5;
      hum.frequency.setTargetAtTime(hz, context.currentTime, 0.096);
      tone.frequency.setTargetAtTime(hz * 2.04, context.currentTime, 0.075);
    },
    async toggle() {
      try {
        if (!context) {
          context = new (window.AudioContext || window.webkitAudioContext)();
          master = context.createGain();
          master.gain.value = 0;
          master.connect(context.destination);
          hum = context.createOscillator();
          tone = context.createOscillator();
          hum.type = 'sawtooth';
          tone.type = 'triangle';
          low = context.createBiquadFilter();
          low.type = 'lowpass';
          low.frequency.value = 358;
          motor = context.createGain();
          motor.gain.value = 0;
          hum.connect(low);
          tone.connect(low);
          low.connect(motor);
          motor.connect(master);
          hum.start();
          tone.start();
        }
        await context.resume();
        enabled = !enabled;
        updateHum();
        setIcon($('btnAudio'), enabled ? 'sound' : 'muted');
        buttonState('btnAudio', enabled);
        cue('tap');
        toast(enabled ? '音效已开启' : '音效已关闭', 1300);
      } catch {
        toast('当前浏览器无法开启音效');
      }
    },
  };
}

function screenQuality(value) {
  if (!renderer.capabilities.isWebGL2) value = 'low';
  control.quality = value;
  if (optics) optics.dispose();
  optics = createOptics(renderer, world, weather, value);
  renderer.shadowMap.enabled = true;
  refreshSize = refreshFpv = true;
}
function resizeCanvas() {
  const value = control.quality;
  width = innerWidth;
  height = innerHeight;
  const ratio = value === 'high' ? 1.65 : value === 'medium' ? 1.17 : 1;
  const maxPixels = value === 'high' ? 3850000 : value === 'medium' ? 2090000 : 1100000;
  const dpr = Math.min(devicePixelRatio || 1, ratio, Math.sqrt(maxPixels / (innerWidth * innerHeight)));
  if (Math.abs(renderer.getPixelRatio() - dpr) > 0.0001) renderer.setPixelRatio(dpr);
  renderer.setSize(width, height, false);
  refreshSize = false;
  refreshFpv = true;
}
function makeView() {
  return { rig: createSimRig(world), cam: new THREE.PerspectiveCamera(46, 1, 0.06, 2800), endAge: -1 };
}
function rectangles() {
  if (!control.split) return [{ x: 0, y: 0, w: width, h: height }];
  if (narrowSplit()) {
    const start = control.cinema ? 0 : 48;
    const end = control.cinema ? height : height - document.querySelector('.deck').offsetHeight;
    // Match both targets even when an odd number of logical pixels is available.
    const half = Math.ceil((end - start) / 2);
    return [
      { x: 0, y: start, w: width, h: half, split: true },
      { x: 0, y: end - half, w: width, h: half, split: true },
    ];
  }
  // Keep the render targets the same size on both sides even for odd-sized windows.
  const half = Math.ceil(width / 2);
  return [
    { x: 0, y: 0, w: half, h: height, split: true },
    { x: width - half, y: 0, w: half, h: height, split: true },
  ];
}
function fpvAspect(ep) {
  return Math.tan((ep.fov_h_deg || 40) * RAD) / Math.tan((ep.fov_v_deg || 24) * RAD);
}
function drawMini(st, ep) {
  const w = miniCanvas.clientWidth,
    h = miniCanvas.clientHeight;
  if (!(w && h)) return;
  const dpr = renderer.getPixelRatio(),
    r = clamp(dpr, 0.8, 1.67);
  const fw = Math.min(Math.round(w * r), canvas.width),
    fh = Math.min(Math.round(h * r), canvas.height);
  if (miniCanvas.width !== fw || miniCanvas.height !== fh) {
    miniCanvas.width = fw;
    miniCanvas.height = fh;
  }
  fpvCam.fov = (ep.fov_v_deg || 24) * 2;
  fpvCam.aspect = fpvAspect(ep);
  fpvCam.updateProjectionMatrix();
  fpvCam.position.copy(st.own3);
  fpvCam.quaternion.setFromRotationMatrix(st.camMat);
  first.rig.own.root.visible = false;
  first.rig.overlays.visible = false;
  renderer.setViewport(0, 0, fw / dpr, fh / dpr);
  renderer.setScissor(0, 0, fw / dpr, fh / dpr);
  renderer.setScissorTest(true);
  if (meadowRoot.visible) meadow.update(ep, fpvCam, control.quality);
  renderer.render(world, fpvCam);
  // Copy this small viewport before the main shot replaces it, avoiding a second WebGL context.
  const ctx = miniCanvas.getContext('2d', { alpha: false });
  ctx.drawImage(canvas, 0, canvas.height - fh, fw, fh, 0, 0, fw, fh);
  renderer.setScissorTest(false);
  first.rig.own.root.visible = true;
  first.rig.overlays.visible = true;
  if (control.live3dDet && control.source === 'live') probeLive3dDet();
  drawFpvHud(st, ep, fpvCam);
}
let liveDetBusy = false,
  liveDetLast = 0;
function probeLive3dDet() {
  const now = performance.now();
  if (liveDetBusy || now - liveDetLast < 120) return;
  liveDetBusy = true;
  liveDetLast = now;
  miniCanvas.toBlob(
    async (blob) => {
      try {
        if (!blob) return;
        const res = await fetch('./api/detect', { method: 'POST', body: blob });
        if (res.ok) window._live3dDetResult = await res.json();
      } catch {
      } finally {
        liveDetBusy = false;
      }
    },
    'image/jpeg',
    0.85
  );
}
function advanceView(v, dt) {
  const st = sampleFlight(v.ep, control.time);
  v.state = st;
  v.rig.update(st, ambient, control);
  if (st.finished) {
    if (v.endAge < 0) {
      v.endAge = 0;
      if (v === first && control.playing) sounds.cue(v.ep.outcome === 'captured' ? 'success' : 'fail');
    } else v.endAge += dt;
  } else v.endAge = -1;
}
function updateResult(v) {
  if (!v.state.finished || control.split) {
    $('hudBanner').hidden = true;
    return;
  }
  const ok = v.ep.outcome === 'captured';
  $('hudBanner').classList.toggle('fail', !ok);
  setIcon($('hudBanner'), ok ? 'success' : 'fail');
  setText('resultTitle', outcomes[v.ep.outcome] || '推演结束');
  setText('resultDetail', durationOf(v.ep).toFixed(2) + ' s　最小间距 ' + v.ep.min_sep_m.toFixed(2) + ' m');
  $('hudBanner').hidden = false;
}
function updateStats() {
  if (control.cinema) return;
  if (control.split) {
    for (const [id, v] of [
      ['pkLeftStat', first],
      ['pkRightStat', second],
    ]) {
      const s = v.state;
      setText(
        id,
        s.finished
          ? outcomes[v.ep.outcome] +
              ' · 视场 ' +
              v.ep.fov_keep_pct +
              '% · 最近 ' +
              v.ep.min_sep_m.toFixed(2) +
              ' m'
          : (control.playing ? '推演中' : '已暂停') +
              ' · 视场 ' +
              v.keep[s.idx] +
              '% · 间距 ' +
              s.sep.toFixed(1) +
              ' m'
      );
    }
  } else {
    const st = first.state;
    const icon = st.finished
      ? first.ep.outcome === 'captured'
        ? 'success'
        : 'fail'
      : control.playing
        ? 'live'
        : '';
    $('m_outcome').dataset.state = icon;
    const phaseMap = {
      SENTRY: '高台待命 · 视觉警戒',
      ASSESSING: '视觉锁定 · 评估企图',
      SCRAMBLE: '确认威胁 · 自动起飞',
      INTERCEPT: '高速拦截中',
    };
    setText(
      'm_outcome',
      st.finished
        ? outcomes[first.ep.outcome]
        : control.playing
          ? phaseMap[st.phase] || '推演中'
          : control.started
            ? '已暂停'
            : '高台待命'
    );
    setText('m_sep', st.sep.toFixed(1));
    setText('m_fov', first.keep[st.idx]);
    setText('airspeed', st.velocity.length().toFixed(1));
    setText('altitude', st.own3.y.toFixed(1));
    setText('airspeedWind', Math.hypot(...first.ep.wind_vec).toFixed(1));
    setText('teqBadge', 't_eq  ' + st.tEq.toFixed(2) + ' s');
    const max = Math.max(...st.belief);
    beliefs.forEach((fn, i) => fn(st.belief[i], max === st.belief[i], st.finished));
    drawRadar(first.ep, st, motionQuery.matches ? 0 : ambient);
  }
  drawCompass(first.cam);
  timelineUpdate();
  updateResult(first);
}
function drawFrame(now) {
  const dt = lastFrame ? clamp((now - lastFrame) * 0.001, 0, 0.14) : 0;
  lastFrame = now;
  if (refreshSize) resizeCanvas();
  if (!motionQuery.matches || control.playing) ambient += dt;
  idleBlend = motionQuery.matches ? 0 : control.started ? Math.max(0, idleBlend - dt * 2.1) : 1;
  if (control.playing && !control.loading) {
    if (control.time < control.duration) {
      control.time = Math.min(control.duration, control.time + dt * speeds[control.speed]);
      if (control.time >= control.duration) {
        control.hold = 0;
        if (!control.loop) control.playing = false;
        syncUI();
      }
    } else {
      control.hold += dt;
      if (!control.loop) {
        control.playing = false;
        syncUI();
      } else if (control.hold > 1.95) restart();
    }
  }
  orbit.update(dt);
  weather.update(ambient, control.scene === 'meadow');
  station.update(ambient, control.theme);
  const rects = rectangles(),
    views = control.split ? [first, second] : [first];
  for (const v of views) advanceView(v, dt);
  sounds.speed(first.state.velocity.length());
  first.rig.group.visible = true;
  if (second) second.rig.group.visible = false;
  if (!control.cinema && !control.split && control.fpv && (refreshFpv || now - lastMiniFrame > 40)) {
    drawMini(first.state, first.ep);
    refreshFpv = false;
    lastMiniFrame = now;
  }
  if (narrowSplit() && control.split && !control.cinema) {
    renderer.setViewport(0, 0, width, height);
    renderer.clear(true, true, true);
  }
  const overlay = control.cinema ? null : paintSurface('markers', 1.65);
  views.forEach((v, index) => {
    const rect = rects[index],
      { cam, ep, state, rig } = v;
    cam.aspect = rect.w / rect.h;
    const pose = poseCamera(
      cam,
      state,
      ep,
      control.cam,
      orbit,
      bounds,
      ambient,
      smooth(0, 1, idleBlend),
      control.split
    );
    first.rig.group.visible = index === 0;
    if (second) second.rig.group.visible = index === 1;
    rig.burst.update(state, ep, v.endAge, cam);
    if (meadowRoot.visible) meadow.update(ep, cam, control.quality);
    renderer.shadowMap.needsUpdate = true;
    optics.render(cam, rect.x, height - rect.y - rect.h, rect.w, rect.h, pose.focus, pose.amount);
    if (overlay) drawIndicators(overlay.ctx, cam, ep, state, rect, control.cam);
  });
  if (now - lastTelemetry > 32 || !lastTelemetry) {
    updateStats();
    lastTelemetry = now;
  }
}
function frame(now) {
  if (!stageReady) return;
  if (!document.hidden) {
    const limit = control.playing || control.recording ? 0 : control.quality === 'low' ? 39 : 29;
    if (refreshSize || refreshFpv || now - lastFrame >= limit) drawFrame(now);
  }
  requestAnimationFrame(frame);
}
async function initialize() {
  if (!window.THREE) throw new Error('未找到本地 Three.js 引擎，请检查 static 文件夹。');
  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: true,
  });
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.87;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const gl = renderer.getContext(),
    ext = gl.getExtension('WEBGL_debug_renderer_info');
  const soft = ext && /swiftshader|llvmpipe|software/i.test(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL));
  const mobile = matchMedia('(pointer:coarse)').matches;
  qualityDefault = !renderer.capabilities.isWebGL2 || soft ? 'low' : mobile ? 'medium' : 'high';
  world = new THREE.Scene();
  weather = buildWeather(renderer, world, qualityDefault);
  meadowRoot = new THREE.Group();
  world.add(meadowRoot);
  [station, meadow] = await Promise.all([
    createStation(world, weather.uniforms),
    createMeadow(meadowRoot, weather.uniforms, qualityDefault),
    weather.set(control.theme),
  ]);
  station.bayRoot.visible = weather.coast.visible = false;
  screenQuality(qualityDefault);
  fpvCam = new THREE.PerspectiveCamera(48, 1.78, 0.11, 2800);
  orbit = orbitController(canvas, (x, y) => {
    if (control.cam === 'orbit' || !stageReady) return null;
    const right = control.split && (narrowSplit() ? y >= rectangles()[1].y : x > width / 2);
    setCam('orbit');
    return right ? second : first;
  });
  first = makeView();
  bindControls();
  setText('loadMessage', '正在同步飞行数据');
  await runSim({}, false);
  drawFrame(performance.now());
  stageReady = true;
  loaderDone();
  lastFrame = 0;
  requestAnimationFrame(frame);
}

function activeDialog() {
  return document.querySelector('dialog[open]');
}
function showDialog(dialog) {
  if (activeDialog() || control.loading) return;
  wasPlaying = control.playing;
  control.playing = false;
  syncUI();
  dialog.showModal();
  if (dialog === $('drawer')) {
    $('btnDrawer').setAttribute('aria-expanded', 'true');
    dialog.querySelector('.settings-body').scrollTop = 0;
  }
}
function closeDialog(dialog, resume = true) {
  if (!dialog?.open) return;
  dialog.close();
  if (dialog === $('drawer')) $('btnDrawer').setAttribute('aria-expanded', 'false');
  if (resume && wasPlaying) {
    lastFrame = 0;
    control.playing = true;
  }
  wasPlaying = false;
  syncUI();
}
function selectedOption(name) {
  return $(name).querySelector('input:checked').value;
}
function selectOption(name, value) {
  for (const el of $(name).querySelectorAll('input')) el.checked = el.value === value;
}
function updateFormLabels() {
  const multi = selectedOption('scenario') === 'multi_goal_obs';
  $('wind').disabled = !!pack;
  $('noise').disabled = !!pack || multi;
  $('seed').disabled = !!pack && pack.seeds.length < 2;
  const s = pack ? pack.seeds[Number($('seed').value)] : Number($('seed').value);
  setText('wind_v', Number($('wind').value).toFixed(1) + ' m/s');
  const noise = Number($('noise').value);
  setText('noise_v', multi ? '工况内置' : noise.toFixed((noise * 10) % 1 ? 2 : 1) + '×');
  setText('seed_v', padSeed(s));
  for (const name of ['wind', 'noise', 'seed']) meter($(name));
  $('seed').setAttribute('aria-valuetext', '种子 ' + s);
  setText(
    'parameterHint',
    pack
      ? '预录模式 · 风速和噪声由轨迹固定，可选 ' + pack.seeds.length + ' 组种子。'
      : multi
        ? '多目标工况的噪声固定，单目标工况可调。'
        : ''
  );
}
function syncForm() {
  selectOption('scenario', control.scenario);
  $('wind').value = control.wind;
  $('noise').value = control.noise;
  $('seed').min = pack ? 0 : 1;
  $('seed').max = pack ? pack.seeds.length - 1 : 60;
  $('seed').value = pack ? pack.seeds.indexOf(control.seed) : control.seed;
  $('showTrails').checked = control.trails;
  $('showGuides').checked = control.guides;
  $('showFpv').checked = control.fpv;
  selectOption('quality', control.quality);
  for (const el of $('quality').querySelectorAll('input'))
    el.disabled = !renderer.capabilities.isWebGL2 && el.value !== 'low';
  updateFormLabels();
}
function openSettings() {
  syncForm();
  showDialog($('drawer'));
}
function applyForm() {
  const seed = pack ? pack.seeds[Number($('seed').value)] : Number($('seed').value);
  const options = {
    scenario: selectedOption('scenario'),
    seed,
    wind: Number($('wind').value),
    noise: Number($('noise').value),
  };
  closeDialog($('drawer'), false);
  runSim(options);
}
async function setTheme(name) {
  if (!TIMES[name]) return;
  for (const b of document.querySelectorAll('[data-theme]')) buttonState(b.id, b.dataset.theme === name);
  try {
    if (await weather.set(name)) {
      control.theme = name;
      refreshFpv = true;
      syncUI();
      sounds.cue('tap');
    }
  } catch {
    syncUI();
    toast('环境材质载入失败，已保留当前光照');
  }
}
function switchScene(name) {
  const field = name === 'meadow';
  if (control.scene !== name) {
    window._live3dDetResult = null;
    control.scene = name;
    meadowRoot.visible = field;
    weather.coast.visible = station.bayRoot.visible = !field;
    if (!field && (control.cam === 'field' || control.previous === 'field')) {
      control.previous = 'action';
      if (control.cam === 'field') setCam('action');
    }
    refreshFpv = true;
    sounds.cue('tap');
    syncUI();
  }
  closeDialog($('landscapes'));
}
function resetParams() {
  selectOption('scenario', defaults.scenario);
  $('wind').value = defaults.wind;
  $('noise').value = defaults.noise;
  $('seed').value = pack ? 0 : defaults.seed;
  control.guides = $('showGuides').checked = false;
  control.trails = $('showTrails').checked = true;
  control.fpv = $('showFpv').checked = true;
  selectOption('quality', qualityDefault);
  if (control.quality !== qualityDefault) screenQuality(qualityDefault);
  updateFormLabels();
  syncUI();
  setTheme(control.scene === 'meadow' ? 'day' : 'sunset');
}
async function showChart() {
  const dialog = $('robModal');
  showDialog(dialog);
  const charts = dialog.querySelector('.charts');
  charts.hidden = true;
  setText('chartNote', '正在载入压测数据…');
  try {
    if (!benchmark) benchmark = pack ? pack.robustness : await jsonRequest('./api/robustness');
    if (!benchmark) throw new Error('缺少压测数据');
    if (!dialog.open) return;
    charts.hidden = false;
    setText(
      'chartNote',
      '低空爬升 · 窄视场工况　每个采样点 ' +
        benchmark.n_episodes_per_point +
        ' 局。移动指针或用方向键查看各组数据。'
    );
    refreshCharts = [
      plotSeries('chartWind', benchmark.winds, benchmark.wind_curves, 'cap', ' m/s'),
      plotSeries('chartNoise', benchmark.noises, benchmark.noise_curves, 'fov', '×'),
    ];
  } catch {
    charts.hidden = true;
    setText('chartNote', '当前没有可用的压测数据，请检查压测文件。');
  }
}
async function toggleFull() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (document.documentElement.requestFullscreen) await document.documentElement.requestFullscreen();
    else toast('当前浏览器不支持全屏');
  } catch {
    toast('当前窗口无法切换全屏');
  }
}
function toggleRecord() {
  if (recorder) {
    if (recorder.state === 'recording') recorder.stop();
    return;
  }
  if (!window.MediaRecorder || !canvas.captureStream) {
    toast('此浏览器不支持画面录制');
    return;
  }
  let stream;
  function reset() {
    clearInterval(recordInterval);
    stream?.getTracks().forEach((track) => track.stop());
    recorder = null;
    control.recording = false;
    setText('recordTime', '');
    setIcon($('btnRec'), 'record');
    buttonState('btnRec', false);
    $('btnRec').setAttribute('aria-label', '录制主画面');
    $('btnRec').title = '录制主画面 (V)';
  }
  try {
    // A 30 Hz stream leaves room for the main renderer and avoids frame drops on software encoders.
    stream = canvas.captureStream(30);
    const choices = ['video/webm;codecs=vp8', 'video/webm;codecs=vp9', 'video/webm', 'video/mp4'];
    const type = choices.find((t) => MediaRecorder.isTypeSupported(t));
    const chunks = [];
    recorder = new MediaRecorder(stream, { ...(type ? { mimeType: type } : {}), videoBitsPerSecond: 14000000 });
    const mime = recorder.mimeType || type || 'video/webm';
    const tag = control.split ? 'Comparison' : control.method;
    const name =
      'AERO-RL_' + tag + '_' + control.seed + '_' + Date.now() + (mime.includes('mp4') ? '.mp4' : '.webm');
    recorder.ondataavailable = (e) => {
      if (e.data.size) chunks.push(e.data);
    };
    recorder.onerror = () => {
      reset();
      toast('录制中断，当前浏览器无法完成编码');
    };
    recorder.onstop = () => {
      reset();
      if (!chunks.length) {
        toast('没有可保存的画面');
        return;
      }
      const link = document.createElement('a');
      link.href = URL.createObjectURL(new Blob(chunks, { type: mime }));
      link.download = name;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      toast('已导出主画面录像');
    };
    recorder.start(1000);
    control.recording = true;
    buttonState('btnRec', true);
    setIcon($('btnRec'), 'stop');
    $('btnRec').setAttribute('aria-label', '停止录制并下载');
    $('btnRec').title = '停止录制并下载 (V)';
    const start = performance.now();
    setText('recordTime', '0s');
    recordInterval = setInterval(
      () => setText('recordTime', Math.floor((performance.now() - start) / 1000) + 's'),
      500
    );
    toast('正在录制纯三维画面，按 V 停止并下载', 2600);
  } catch {
    reset();
    toast('浏览器无法启动录制');
  }
}
function bindControls() {
  const actions = {
    playBtn: playPause,
    replayBtn: restart,
    seedQuickBtn: nextSeed,
    spdBtn: () => {
      control.speed = (control.speed + 1) % speeds.length;
      syncUI();
    },
    loopBtn: () => {
      control.loop = !control.loop;
      syncUI();
      toast(control.loop ? '循环播放已开启' : '本次推演结束后暂停', 1450);
    },
    btnPK: () =>
      runSim({
        split: !control.split,
        opponent: control.split
          ? control.opponent
          : control.method === 'ResidualRL'
            ? control.opponent
            : control.method,
      }),
    pkRight: () => runSim({ opponent: control.opponent === 'PIP' ? 'APN' : 'PIP' }),
    fpvCard: togglePip,
    btnRob: showChart,
    btnScene: () => showDialog($('landscapes')),
    btnDrawer: openSettings,
    applyParams: applyForm,
    resetParams,
    btnCinema: toggleCinema,
    exitCinema: toggleCinema,
    btnFull: toggleFull,
    btnAudio: sounds.toggle,
    btnRec: toggleRecord,
    btnHelp: () => showDialog($('help')),
    scope: () => setCam(control.cam === 'top' ? control.previous : 'top'),
  };
  for (const [id, fn] of Object.entries(actions)) $(id).addEventListener('click', fn);
  document
    .querySelectorAll('[data-algo]')
    .forEach((b) => (b.onclick = () => runSim({ method: b.dataset.algo, split: false })));
  document.querySelectorAll('[data-cam]').forEach(
    (b) =>
      (b.onclick = () => {
        if (b.dataset.cam === 'orbit') orbit.reset();
        setCam(b.dataset.cam);
      })
  );
  document.querySelectorAll('[data-scene]').forEach((b) => {
    b.style.setProperty('--cover', 'url("' + assetPath(b.dataset.scene + '-cover.webp') + '")');
    b.onclick = () => switchScene(b.dataset.scene);
  });
  document.querySelectorAll('[data-theme]').forEach((b) => {
    b.style.setProperty('--preview', 'url("' + assetPath(b.dataset.theme + '.webp') + '")');
    b.onclick = () => setTheme(b.dataset.theme);
  });
  for (const [id, key] of [
    ['showTrails', 'trails'],
    ['showGuides', 'guides'],
    ['showFpv', 'fpv'],
    ['live3dDet', 'live3dDet'],
  ]) {
    $(id).onchange = () => {
      control[key] = $(id).checked;
      if (key === 'live3dDet') {
        window._live3dDetResult = null;
        toast(control.live3dDet ? '已开启本机真 3D FPV 实时 DEIM 检测' : '已切回遮挡感知全链路检测', 1800);
      }
      refreshFpv = true;
      syncUI();
    };
  }
  $('quality').onchange = () => screenQuality(selectedOption('quality'));
  for (const id of ['wind', 'noise', 'seed', 'scenario']) $(id).addEventListener('input', updateFormLabels);
  for (const dialog of document.querySelectorAll('dialog')) {
    dialog.querySelector('.close').onclick = () => closeDialog(dialog);
    dialog.addEventListener('cancel', (e) => {
      e.preventDefault();
      closeDialog(dialog);
    });
    dialog.addEventListener('click', (e) => {
      if (e.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom)
        closeDialog(dialog);
    });
  }
  const bar = $('scrubber');
  bar.oninput = () => scrub(Number(bar.value));
  bar.onpointermove = (e) => {
    if (e.pointerType === 'touch') return;
    const k = clamp(e.offsetX / bar.clientWidth);
    $('timeHint').hidden = false;
    $('timeHint').style.left = k * 100 + '%';
    setText('timeHint', clockText(k * control.duration));
  };
  bar.onpointerleave = () => {
    $('timeHint').hidden = true;
  };
  document.addEventListener('fullscreenchange', () => {
    buttonState('btnFull', !!document.fullscreenElement);
    setIcon($('btnFull'), document.fullscreenElement ? 'shrink' : 'expand');
  });
  document.addEventListener('visibilitychange', () => {
    lastFrame = 0;
    sounds.visibility();
  });
  window.addEventListener('resize', () => {
    refreshSize = true;
    if ($('robModal').open) refreshCharts.forEach((f) => f());
  });
  const commands = [
    ['播放 / 暂停', 'SPACE'],
    ['重新播放', 'R'],
    ['参数设置', 'O'],
    ['切换场景', 'B'],
    ['草甸近景', '5'],
    ['下一组种子', 'N'],
    ['追焦 / 电影 / 环绕 / 俯视', '1–4'],
    ['调整倍率', 'S'],
    ['逐帧查看', '← →'],
    ['循环播放', 'L'],
    ['分屏对比', 'P'],
    ['放大机载画面', 'C'],
    ['录制 / 停止', 'V'],
    ['仿真音效', 'M'],
    ['纯净画面', 'H'],
    ['全屏', 'F'],
    ['飞行分析图层', 'G'],
    ['操作说明', '?'],
  ];
  for (const [action, key] of commands) {
    const row = document.createElement('div');
    row.innerHTML = '<span>' + action + '</span><kbd>' + key + '</kbd>';
    $('shortcuts').append(row);
  }
  const keys = {
    KeyB: actions.btnScene,
    Digit5: () => {
      if (control.scene === 'meadow') setCam('field');
    },
    KeyO: openSettings,
    KeyP: actions.btnPK,
    KeyR: restart,
    KeyN: nextSeed,
    KeyM: sounds.toggle,
    KeyF: toggleFull,
    KeyH: toggleCinema,
    KeyS: actions.spdBtn,
    KeyL: actions.loopBtn,
    KeyV: toggleRecord,
    KeyC: () => {
      if (!control.split && control.fpv) togglePip();
    },
    KeyG: () => {
      control.guides = !control.guides;
      toast(control.guides ? '已显示视场、预测点和误差球' : '已关闭分析图层', 1600);
    },
    Digit1: () => setCam('chase'),
    Digit2: () => setCam('action'),
    Digit3: () => {
      orbit.reset();
      setCam('orbit');
    },
    Digit4: () => setCam('top'),
    ArrowRight: () => scrub(control.time + first.ep.dt),
    ArrowLeft: () => scrub(control.time - first.ep.dt),
    Slash: actions.btnHelp,
  };
  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || !stageReady) return;
    if (activeDialog()) return;
    if (e.key === 'Escape' && $('pipDock').classList.contains('expanded') && !control.cinema) {
      togglePip();
      return;
    }
    if (e.key === 'Escape' && control.cinema) {
      toggleCinema();
      return;
    }
    if (e.target === bar && e.key.startsWith('Arrow')) {
      e.preventDefault();
      scrub(control.time + (['ArrowRight', 'ArrowUp'].includes(e.key) ? 1 : -1) * first.ep.dt);
      return;
    }
    // Preserve normal Tab navigation once a control is focused.
    if (e.key === 'Tab' && e.target === document.body && !e.shiftKey && !control.cinema) {
      e.preventDefault();
      openSettings();
      return;
    }
    if (e.repeat && !e.key.startsWith('Arrow')) return;
    if (e.code === 'Space') {
      if (
        e.target.closest('button') &&
        e.target.matches(':focus-visible') &&
        e.target.dataset.keyboard === 'true'
      )
        return;
      e.preventDefault();
      playPause();
      return;
    }
    if (keys[e.code]) {
      e.preventDefault();
      keys[e.code]();
    }
  });
  let keyboard = false;
  document.addEventListener(
    'pointerdown',
    (e) => {
      keyboard = false;
      const button = e.target.closest('button');
      if (button) button.dataset.keyboard = 'false';
    },
    true
  );
  document.addEventListener(
    'keydown',
    (e) => {
      if (e.key === 'Tab') keyboard = true;
    },
    true
  );
  document.addEventListener('focusin', (e) => {
    if (e.target.matches('button')) e.target.dataset.keyboard = String(keyboard);
  });
}
$('retry').onclick = () => location.reload();
canvas.addEventListener('webglcontextlost', (e) => {
  e.preventDefault();
  stageReady = false;
  sounds.playing(false);
  fail('图形设备已暂停。恢复后可重新加载仿真。');
});
initialize().catch((e) => {
  console.error(e);
  if (location.protocol === 'file:' && !window.AERO_PACK)
    fail('请打开项目中的离线演示文件，或通过本机仿真服务访问页面。');
  else if (/WebGL|context/i.test(e.message)) fail('无法启动 WebGL，请开启浏览器硬件加速后重试。');
  else fail('未能加载试验场或仿真数据。请检查本地服务和资源文件。');
});
