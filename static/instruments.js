'use strict';

const $ = (id) => document.getElementById(id);
const icons = {
  hill: '<path d="M2 19 10 5l5 9 3-5 5 10H2zM8 9l2 2 2-2"/><circle cx="18.5" cy="4.5" r="1.6"/>',
  grass: '<path d="M3 20h18M11 20Q9 12 4 9q1 8 7 11M13 20Q11 8 17 4q2 9-4 16M15 20q2-6 7-8-1 6-7 8M10 13 8 4"/>',
  split: '<rect x="2.5" y="4" width="19" height="16" rx="1.7"/><path d="M12 2v20M5.5 12h3m7 0h3"/>',
  graph: '<path d="M3 3v18h18M6 15l5-6 4 3 6-8M17 4h4v4"/>',
  record: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4.5" fill="currentColor" stroke="none"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="1" fill="currentColor"/>',
  muted: '<path d="M3 9h4l5-4v14l-5-4H3zM16 9l6 6m0-6-6 6"/>',
  sound: '<path d="M3 9h4l5-4v14l-5-4H3zM16 8c2.3 2.4 2.3 5.6 0 8m3-11c4.3 4.2 4.3 9.8 0 14"/>',
  cinema: '<path d="M3 8V4h5m8 0h5v4M3 16v4h5m8 0h5v-4M8 12h8"/>',
  expand: '<path d="M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6"/>',
  shrink: '<path d="M9 3v6H3m12-6v6h6M3 15h6v6m12-6h-6v6"/>',
  tune: '<path d="M3 7h4m5 0h9M3 17h9m5 0h4"/><circle cx="9.5" cy="7" r="2.6"/><circle cx="14.5" cy="17" r="2.6"/>',
  pin: '<path d="M12 22C11 20.6 4.6 15 4.6 9.7a7.4 7.4 0 1 1 14.8 0C19.4 15 13 20.6 12 22z"/><circle cx="12" cy="9.7" r="2.6"/>',
  swap: '<path d="M3 8h17l-4-4m5 12H4l4 4"/>',
  success: '<path d="M8 3H5L2 6v5m14-8h3l3 3v5M2 15v3l3 3h4m13-6v3l-3 3h-4M7 12l3 3 7-7"/>',
  fail: '<path d="M12 3 2 20h20zM12 9v5m0 3h.01"/>',
  speed: '<path d="M4 18a10 10 0 1 1 16 0H4Zm8-4 5-6M4.4 10h1.3M12 5v2"/><circle cx="12" cy="14" r="1.25"/>',
  alt: '<path d="M4 20h16M6 12l6-7 6 7M6 17l6-7 6 7"/>',
  wind: '<path d="M3 8h8a3 3 0 1 0-3-3M2 12h17a2.5 2.5 0 1 0-2.5-2.5M5 16h9a2.8 2.8 0 1 1-2.8 2.8"/>',
  sensor: '<path d="M3 16V8h4l2-3h6l2 3h4v10H3z"/><circle cx="12" cy="12" r="3.2"/>',
  intent:
    '<path d="M6 6h3l4 6-4 6H6m7-6h6"/><circle cx="4" cy="6" r="2"/><circle cx="4" cy="18" r="2"/><circle cx="20" cy="12" r="2"/>',
  loop: '<path d="M4 11V9a3 3 0 0 1 3-3h13l-3-3m3 10v2a3 3 0 0 1-3 3H4l3 3M17 9l3-3M7 15l-3 3"/>',
  play: '<path d="M6 3.6v16.8L20 12z" fill="currentColor" stroke-width="1.5"/>',
  pause: '<path fill="currentColor" stroke="none" d="M5 4h5v16H5zm9 0h5v16h-5z"/>',
  replay: '<path d="M4 5v6h6M4 11a8.3 8.3 0 1 1 2.1 7.5"/>',
  dice: '<rect x="3" y="3" width="18" height="18" rx="3" transform="rotate(-12 12 12)"/><path stroke-width="3.2" d="M7 9h.01M12 12h.01M17 15h.01"/>',
  chase: '<path d="M12 2 3 21l9-5 9 5Z"/><path d="m12 6 0 9"/>',
  movie: '<rect x="2.5" y="6" width="13" height="12" rx="2"/><path d="m16 10 6-3v10l-6-3Z"/>',
  orbit:
    '<ellipse cx="12" cy="12" rx="10.9" ry="4.4" transform="rotate(-32 12 12)"/><circle cx="12" cy="12" r="3.6"/><path d="M6 9c1-4 6-6 10-3M8 18c4 2 8 0 10-4"/>',
  top: '<path d="M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
  keyboard:
    '<rect x="1.7" y="5" width="20.6" height="14" rx="2"/><path d="M5 9h.2m3.3 0h.2m3.2 0h.2m3.2 0h.2m3.3 0h.2M5 12.4h.2m3.3 0h.2m3.2 0h.2m3.2 0h.2m3.3 0h.2M8 16h8"/>',
  back: '<path d="M20 12H4m7-7-7 7 7 7"/>',
  close: '<path d="m5 5 14 14M5 19 19 5"/>',
  down: '<path d="m5 9 7 7 7-7"/>',
  sunset: '<path d="M2 17h20M6 21h12M6 17a6 6 0 1 1 12 0M2 8l2 2m18-2-2 2M12 3v5M9 5l3 3 3-3"/>',
  sun: '<circle cx="12" cy="12" r="4.4"/><path d="M2 12h2m8-10v2m8 8h2m-10 8v2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  moon: '<path d="M21 14A9 9 0 0 1 10 3a9 9 0 1 0 11 11z"/><path d="M17 3v6m-3-3h6"/>',
  noise: '<path d="M2 12h3l2-7 4 14 3-10 3 5 2-2h3"/>',
};
function setIcon(el, name) {
  const node = el.matches('i') ? el : el.querySelector('i');
  if (node.dataset.icon === name && node.firstElementChild) return;
  node.dataset.icon = name;
  node.setAttribute('aria-hidden', 'true');
  node.innerHTML =
    '<svg viewBox="0 0 24 24" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" fill="none">' +
    icons[name] +
    '</svg>';
}
document.querySelectorAll('[data-icon]').forEach((el) => setIcon(el, el.dataset.icon));

const AMBER = '#ffc354',
  CYAN = '#81e4e3',
  CORAL = '#ff7860';
const numFont = 'Rajdhani, Bahnschrift, sans-serif';
const cnFont = '"Microsoft YaHei UI","PingFang SC",sans-serif';
function meter(input) {
  const fraction = (Number(input.value) - Number(input.min)) / (Number(input.max) - Number(input.min) || 1);
  input.style.setProperty('--value', (clamp(fraction) * 100).toFixed(3) + '%');
}
function clockText(t) {
  const value = Math.round(Math.max(0, t) * 100);
  return (
    String(Math.floor(value / 6000)).padStart(2, '0') + ':' + ((value % 6000) / 100).toFixed(2).padStart(5, '0')
  );
}
function setText(id, v) {
  const el = $(id);
  if (el.textContent !== v) el.textContent = v;
}
function paintSurface(id, maxRatio = 2) {
  const c = $(id),
    w = c.clientWidth,
    h = c.clientHeight;
  if (!w || !h) return null;
  const ratio = Math.min(devicePixelRatio || 1, maxRatio);
  const width = Math.round(w * ratio),
    height = Math.round(h * ratio);
  if (c.width !== width || c.height !== height) {
    c.width = width;
    c.height = height;
  }
  const ctx = c.getContext('2d');
  ctx.setTransform(width / w, 0, 0, height / h, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
function points(ctx, pts, color, width = 1, fill = false) {
  ctx.beginPath();
  ctx.moveTo(...pts[0]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(...pts[i]);
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  if (fill) ctx.fill();
  else ctx.stroke();
}
function circle(ctx, x, y, r, color, line = 1, fill = false) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, TAU);
  ctx.strokeStyle = color;
  ctx.lineWidth = line;
  ctx.fillStyle = color;
  if (fill) ctx.fill();
  else ctx.stroke();
}
function reticle(ctx, x, y, d, ink, width = 2) {
  for (const s of [-1, 1])
    for (const v of [-1, 1]) {
      points(
        ctx,
        [
          [x + s * d * 0.48, y + v * d],
          [x + s * d, y + v * d],
          [x + s * d, y + v * d * 0.48],
        ],
        ink,
        width
      );
    }
}
function drawCompass(cam) {
  const surface = paintSurface('compass');
  if (!surface) return;
  const { ctx, w } = surface;
  const dir = cam.getWorldDirection(V3());
  const angle = Math.abs(dir.y) > 0.999 ? 0 : (Math.atan2(dir.x, -dir.z) / RAD + 360) % 360;
  setText('headingValue', String(Math.round(angle) % 360).padStart(3, '0') + '°');
  const directions = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  const step = w / 89;
  ctx.save();
  ctx.textAlign = 'center';
  ctx.shadowColor = '#101821ae';
  ctx.shadowBlur = 4;
  for (let i = 5 * Math.floor((angle - 45) / 5); i < angle + 46; i += 5) {
    const x = w * 0.5 + (i - angle) * step,
      degree = (i + 360) % 360;
    const major = degree % 15 === 0,
      cardinal = degree % 45 === 0;
    ctx.fillStyle = cardinal ? AMBER : '#f3f6f5';
    if (major) {
      ctx.font = '700 ' + (cardinal ? 15 : 12) + 'px ' + numFont;
      ctx.fillText(cardinal ? directions[degree / 45] : degree, x, 12);
    }
    ctx.fillRect(x, major ? 16 : 18, cardinal ? 2 : 1, major ? 8 : 4);
  }
  points(
    ctx,
    [
      [w * 0.5 - 4, 24],
      [w * 0.5, 18],
      [w * 0.5 + 4, 24],
    ],
    AMBER,
    1,
    true
  );
  ctx.restore();
}
function drawRadar(ep, st, t) {
  const surface = paintSurface('radar');
  if (!surface) return;
  const { ctx, w } = surface;
  const s = w / 170,
    rad = 73;
  let maxCoord = 31;
  if (ep.frames?.length) {
    const f0 = ep.frames[0];
    maxCoord = Math.max(
      maxCoord,
      Math.hypot(f0.own[0], f0.own[1]) * 1.15,
      Math.hypot(f0.tgt[0], f0.tgt[1]) * 1.15
    );
  }
  for (const g of ep.goals || []) maxCoord = Math.max(maxCoord, Math.hypot(g[0], g[1]) * 1.2);
  const scale = rad / maxCoord;
  ctx.save();
  ctx.translate(w / 2, w / 2);
  ctx.scale(s, s);
  const sky = ctx.createRadialGradient(0, -6, 5, 0, 0, 83);
  sky.addColorStop(0, 'rgba(26,52,62,.77)');
  sky.addColorStop(1, 'rgba(5,14,20,.85)');
  circle(ctx, 0, 0, 82, sky, 1, true);
  circle(ctx, 0, 0, 82, '#e0f4ff6b');
  for (let r of [24, 49, 73]) circle(ctx, 0, 0, r, '#c7ebfa47', 0.8);
  ctx.save();
  ctx.beginPath();
  ctx.arc(0, 0, rad, 0, TAU);
  ctx.clip();
  for (let i = -6; i <= 6; i++) {
    const x = scale * 5 * i;
    points(
      ctx,
      [
        [x, -rad],
        [x, rad],
      ],
      i ? '#e5faff12' : '#e5faff36',
      0.75
    );
    points(
      ctx,
      [
        [-rad, x],
        [rad, x],
      ],
      i ? '#e5faff12' : '#e5faff36',
      0.75
    );
  }
  ctx.save();
  ctx.rotate(t * 0.54);
  const sw = ctx.createLinearGradient(0, -45, 0, 0);
  sw.addColorStop(0, '#ffbe3900');
  sw.addColorStop(1, '#ffce641e');
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.arc(0, 0, rad, -0.79, 0);
  ctx.fillStyle = sw;
  ctx.fill();
  points(
    ctx,
    [
      [0, 0],
      [rad, 0],
    ],
    '#ffcb5d7d'
  );
  ctx.restore();
  for (const [x, y, r] of ep.obstacles || []) {
    ctx.fillStyle = '#9ab0b975';
    ctx.fillRect((x - r) * scale, -(y + r) * scale, 2 * r * scale, 2 * r * scale);
    ctx.strokeStyle = '#d2e7ed57';
    ctx.strokeRect((x - r) * scale, -(y + r) * scale, 2 * r * scale, 2 * r * scale);
  }
  for (const [i, [x, y]] of ep.goals.entries()) {
    const a = x * scale,
      b = -y * scale;
    points(
      ctx,
      [
        [a - 4, b],
        [a, b - 4],
        [a + 4, b],
        [a, b + 4],
        [a - 4, b],
      ],
      AMBER,
      1.5
    );
    ctx.font = '700 12px ' + numFont;
    ctx.fillStyle = AMBER;
    ctx.textAlign = 'center';
    ctx.fillText(String.fromCharCode(65 + i), a, b - 7);
  }
  for (const [key, col] of [
    ['own', CYAN],
    ['tgt', CORAL],
  ]) {
    const pts = ep.frames.slice(0, st.idx + 1).map((f) => [f[key][0] * scale, -f[key][1] * scale]);
    pts.push([st[key + '3'].x * scale, st[key + '3'].z * scale]);
    points(ctx, pts, col, 1.6);
  }
  const tx = st.tgt3.x * scale,
    tz = st.tgt3.z * scale;
  circle(ctx, tx, tz, 5.5, CORAL, 1.4);
  circle(ctx, tx, tz, 2.5, CORAL, 1, true);
  ctx.translate(st.own3.x * scale, st.own3.z * scale);
  ctx.rotate(Math.PI / 2 - st.yaw);
  const cone = ctx.createLinearGradient(0, 0, 0, -46);
  cone.addColorStop(0, '#8ff4eb5e');
  cone.addColorStop(1, '#7df4ed00');
  points(
    ctx,
    [
      [0, 0],
      [-36, -45],
      [36, -45],
    ],
    cone,
    1,
    true
  );
  points(
    ctx,
    [
      [-5, 5],
      [0, -8],
      [5, 5],
      [0, 3],
    ],
    CYAN,
    1,
    true
  );
  ctx.restore();
  for (let i = 1; i < 60; i++) {
    const a = (i * TAU) / 60,
      r = i % 5 === 0 ? 78 : 76;
    points(
      ctx,
      [
        [73 * Math.sin(a), -73 * Math.cos(a)],
        [r * Math.sin(a), -r * Math.cos(a)],
      ],
      i % 5 ? '#daf3ff66' : '#f5ffffbc',
      1
    );
  }
  ctx.fillStyle = AMBER;
  ctx.font = '700 13px ' + numFont;
  ctx.textAlign = 'center';
  ctx.fillText('N', 0, -70);
  ctx.restore();
}

function drawFpvHud(st, ep, cam) {
  const surface = paintSurface('hudFpv');
  if (!surface) return;
  const { ctx, w, h } = surface;
  const lost = !st.inFov;
  const color = lost ? CORAL : CYAN;
  const f = clamp(w / 300, 0.82, 1.35);
  ctx.save();
  ctx.translate(w / 2, h / 2);
  ctx.rotate(-st.roll * RAD);
  ctx.shadowColor = '#07131db8';
  ctx.shadowBlur = 3;
  const hy = ((ep.cam_mount_up_deg ?? 15) - st.pitch) * (h / cam.fov);
  ctx.setLineDash([5, 5]);
  for (const s of [-1, 1])
    points(
      ctx,
      [
        [s * 17, hy],
        [s * w * 0.33, hy],
      ],
      '#ecffffa1'
    );
  ctx.restore();
  ctx.save();
  ctx.lineCap = 'square';
  ctx.shadowColor = '#09121b';
  ctx.shadowBlur = 2.5;
  for (const s of [-1, 1]) {
    points(
      ctx,
      [
        [w / 2 + s * 3, h / 2],
        [w / 2 + s * 13 * f, h / 2],
      ],
      '#f8ffff',
      1.25
    );
    points(
      ctx,
      [
        [w / 2, h / 2 + s * 3],
        [w / 2, h / 2 + s * 9 * f],
      ],
      '#f8ffff',
      1.25
    );
    for (let i = -4; i <= 4; i++) {
      const x = w / 2 + s * w * 0.449,
        y = h / 2 + i * h * 0.072;
      points(
        ctx,
        [
          [x, y],
          [x - s * (i === 0 ? 8 : 4), y],
        ],
        '#f8ffffb3',
        1
      );
    }
  }
  const proj = st.tgt3.clone().project(cam);
  const x = (proj.x + 1) * w * 0.5,
    y = (1 - proj.y) * h * 0.5;
  const liveOn = typeof control !== 'undefined' && control.live3dDet && control.source === 'live';
  const det = liveOn ? window._live3dDetResult || { detected: false, source: 'live_3d_fpv' } : st.det;
  const occluded = !liveOn && !!(det && det.occluded);
  if (det && det.detected && det.bbox) {
    const [bx1, by1, bx2, by2] = det.bbox;
    const sw = det.img_w || 640,
      sh = det.img_h || 360;
    const rx1 = (bx1 / sw) * w,
      ry1 = (by1 / sh) * h,
      rx2 = (bx2 / sw) * w,
      ry2 = (by2 / sh) * h;
    const rw = Math.max(10 * f, rx2 - rx1),
      rh = Math.max(8 * f, ry2 - ry1);
    const rcx = (rx1 + rx2) * 0.5,
      rcy = (ry1 + ry2) * 0.5;
    const boxCol = liveOn ? '#38f5ff' : '#52f7b8';
    ctx.strokeStyle = boxCol;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(rcx - rw * 0.5, rcy - rh * 0.5, rw, rh);
    reticle(ctx, rcx, rcy, Math.max(rw, rh) * 0.65, boxCol, 1.4);
    ctx.fillStyle = boxCol;
    ctx.font = '700 ' + 11 * f + 'px ' + numFont;
    const tag = (liveOn ? '3D-DEIM ' : 'DEIM ') + det.conf.toFixed(2) + ' · ' + st.sep.toFixed(1) + 'm';
    ctx.fillText(tag, clamp(rcx - rw * 0.5, 4, w - 125 * f), clamp(rcy - rh * 0.5 - 5, 13, h - 18));
  } else if (occluded) {
    ctx.fillStyle = '#0a1018ac';
    ctx.fillRect(0, h / 2 - 12, w, 24);
    ctx.fillStyle = AMBER;
    ctx.textAlign = 'center';
    ctx.font = '600 ' + 12 * f + 'px ' + cnFont;
    ctx.fillText('塔楼遮挡 · IMM 盲飞外推', w / 2, h / 2 + 4);
  } else if (!liveOn && !det && !lost && proj.z <= 1 && x >= 0 && x <= w && y >= 0 && y <= h) {
    // Fallback only for legacy non-DEIM packs without det field
    const d = clamp((w * 0.56) / Math.max(1, st.sep), 10 * f, Math.min(w, h) * 0.195);
    reticle(ctx, x, y, d, color, 1.8);
    ctx.fillStyle = color;
    ctx.font = '700 ' + 12 * f + 'px ' + numFont;
    ctx.fillText(st.sep.toFixed(1) + ' m', clamp(x + d + 5, 4, w - 46 * f), clamp(y + 4, 14, h - 20));
  } else {
    ctx.fillStyle = '#0a1018ac';
    ctx.fillRect(0, h / 2 - 12, w, 24);
    ctx.fillStyle = liveOn || det ? AMBER : color;
    ctx.textAlign = 'center';
    ctx.font = '600 ' + 12 * f + 'px ' + cnFont;
    ctx.fillText(
      liveOn ? '真3D画面 · DEIM 未检出' : det && !lost ? 'DEIM 未检出 · IMM 外推' : lost ? '目标离开视场' : '目标在画幅外',
      w / 2,
      h / 2 + 4
    );
  }
  ctx.restore();
  const detLabel = liveOn
    ? det.detected
      ? '3D-DEIM ' + det.conf.toFixed(2)
      : '3D 未检出'
    : occluded
      ? '塔楼遮挡'
      : det
        ? det.detected
          ? 'DEIM ' + det.conf.toFixed(2)
          : lost
            ? '脱锁'
            : 'DEIM 未检出'
        : lost
          ? '脱锁'
          : '已锁定';
  setText('fpvStatus', detLabel);
  $('fpvStatus').classList.toggle('lost', lost || occluded || (det && !det.detected));
  setText('m_att', 'PIT ' + (st.pitch >= 0 ? '+' : '') + st.pitch.toFixed(1) + '°');
  const rm = det && det.range_mode ? det.range_mode + ' · ' : '';
  const immTag = liveOn && det.infer_ms ? det.infer_ms.toFixed(0) + 'ms · ' : rm + (st.immMode ? st.immMode + ' · ' : '');
  const sigTxt = st.stereoValid === false ? '无深度(仅视线)' : 'σ ' + st.sigma.toFixed(1) + ' m';
  setText('uncertainty', immTag + sigTxt);
}
function buildBeliefs(ep) {
  const row = $('beliefBars');
  row.replaceChildren();
  row.classList.toggle('single', ep.goals.length === 1);
  return ep.goals.map((goal, index) => {
    const d = document.createElement('div');
    d.className = 'belief';
    const name = ep.goals.length > 1 ? String.fromCharCode(65 + index) : 'A';
    d.innerHTML = '<span>' + name + '</span><span></span><span class="meter"><span class="fill"></span></span>';
    d.title = '防御塔 ' + name;
    row.appendChild(d);
    let last = -1;
    return (value, high, finished) => {
      d.classList.toggle('high', high);
      d.firstChild.classList.toggle('truth', index === ep.true_goal_idx && finished);
      d.title = '防御塔 ' + name + (finished && index === ep.true_goal_idx ? ' · 实际目标' : '');
      const pct = Math.round(value * 100);
      if (pct === last) return;
      d.children[1].textContent = pct + '%';
      d.lastChild.firstChild.style.transform = 'scaleX(' + clamp(value) + ')';
      last = pct;
    };
  });
}
// An occluded marker is a visual locator only. The simulated sensor state comes from the episode.
function behindTower(cam, point, ep) {
  const start = cam.position,
    dx = point.x - start.x,
    dz = point.z - start.z;
  for (const [x, y, r, h] of ep.obstacles || []) {
    const k = clamp(((x - start.x) * dx + (-y - start.z) * dz) / Math.max(dx * dx + dz * dz, 0.001));
    if (k < 0.001 || k > 0.999 || lerp(start.y, point.y, k) > h + 0.18) continue;
    if (Math.hypot(start.x + dx * k - x, start.z + dz * k + y) < r * 0.84) return true;
  }
  return false;
}
function occlusionMark(ctx, x, y, color) {
  circle(ctx, x, y, 9, '#0c1a20bb', 1, true);
  ctx.setLineDash([2, 2]);
  circle(ctx, x, y, 9, color, 1.2);
  ctx.setLineDash([]);
  points(
    ctx,
    [
      [x - 4, y],
      [x, y - 4],
      [x + 4, y],
      [x, y + 4],
    ],
    color,
    1,
    true
  );
}
function drawIndicators(ctx, cam, ep, st, view, mode) {
  const { x: originX, y: originY, w, h } = view;
  const mini = w < 810 || h < 460;
  const pad = mini ? 22 : 40;
  const project = (p) => {
    const v = p.clone().project(cam);
    return { x: ((1 + v.x) * w) / 2, y: ((1 - v.y) * h) / 2, front: v.z <= 1 && v.z >= -1 };
  };
  ctx.save();
  ctx.translate(originX, originY);
  ctx.beginPath();
  ctx.rect(0, 0, w, h);
  ctx.clip();
  const { x, y, front } = project(st.tgt3);
  const distance = cam.position.distanceTo(st.tgt3);
  const size = clamp(
    (h * 0.47) / (Math.tan(cam.fov * RAD * 0.5) * Math.max(1, distance)),
    mini ? 13 : 19,
    mini ? 32 : 52
  );
  const safeTop = view.split && narrowSplit() ? 19 : minHudHeight(w, h);
  const safeBottom =
    h - (view.split ? 18 : innerWidth <= 625 && innerHeight > 500 ? 165 : innerHeight <= 500 ? 88 : 124);
  const visible = front && x > pad && x < w - pad && y > safeTop && y < safeBottom;
  const cx = visible ? x : clamp(front ? x : w - x, pad, w - pad);
  const cy = visible ? y : clamp(front ? y : h - y, safeTop, safeBottom);
  ctx.shadowColor = 'rgba(7,13,19,.74)';
  ctx.shadowBlur = 3;
  ctx.lineJoin = 'round';
  if (!st.finished) {
    if (visible) {
      reticle(ctx, cx, cy, size, '#fd6244', mini ? 1.8 : 2.4);
      if (behindTower(cam, st.tgt3, ep)) occlusionMark(ctx, cx, cy, CORAL);
      points(
        ctx,
        [
          [cx - 4, cy - size - 9],
          [cx + 4, cy - size - 9],
          [cx, cy - size - 3],
        ],
        CORAL,
        1,
        true
      );
    } else {
      const a = Math.atan2((front ? y : h - y) - h / 2, (front ? x : w - x) - w / 2);
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(a);
      points(
        ctx,
        [
          [-6, -6],
          [5, 0],
          [-6, 6],
          [-3, 0],
        ],
        CORAL,
        1,
        true
      );
      ctx.restore();
    }
    const boxW = mini ? 65 : 87;
    const dx = clamp(cx - boxW * 0.5, 3, w - boxW - 3);
    const dy = cy + size + 32 > safeBottom ? cy - size - 32 : cy + (visible ? size + 7 : 10);
    ctx.shadowBlur = 0;
    ctx.fillStyle = 'rgba(16,20,24,.82)';
    ctx.fillRect(dx, dy, boxW, 21);
    ctx.fillStyle = CORAL;
    ctx.fillRect(dx, dy, 2, 21);
    ctx.font = '700 ' + (mini ? 12 : 14) + 'px ' + numFont;
    ctx.textAlign = 'center';
    ctx.fillStyle = '#f9f8f1';
    ctx.fillText((mini ? '' : 'TGT  ') + st.sep.toFixed(1) + ' m', dx + boxW / 2 + 1, dy + 15);
  }
  if (mode === 'top' || mode === 'orbit' || mode === 'field') {
    const own = project(st.own3);
    if (own.front) {
      const r = clamp(950 / cam.position.distanceTo(st.own3), 13, 48);
      ctx.shadowBlur = 4;
      reticle(ctx, own.x, own.y, r, CYAN, 1.6);
      if (behindTower(cam, st.own3, ep)) occlusionMark(ctx, own.x, own.y, CYAN);
    }
    for (const [i, g] of ep.goals.entries()) {
      const pos = project(to3(g).add(V3(0, 1.65, 0)));
      if (
        !pos.front ||
        pos.x < 16 ||
        pos.x > w - 16 ||
        pos.y < 30 ||
        Math.hypot(pos.x - cx, pos.y - cy) < size + 35 ||
        Math.hypot(pos.x - own.x, pos.y - own.y) < 37
      )
        continue;
      ctx.shadowBlur = 0;
      ctx.fillStyle = '#10161bcc';
      ctx.fillRect(pos.x - 10, pos.y - 24, 20, 19);
      ctx.fillStyle = AMBER;
      ctx.font = '700 14px ' + numFont;
      ctx.textAlign = 'center';
      ctx.fillText(String.fromCharCode(65 + i), pos.x, pos.y - 10);
      points(
        ctx,
        [
          [pos.x - 4, pos.y - 5],
          [pos.x + 4, pos.y - 5],
          [pos.x, pos.y - 1],
        ],
        AMBER,
        1,
        true
      );
    }
  }
  ctx.restore();
}
function minHudHeight(w, h) {
  return h < 340 ? 32 : w < 625 || h < 500 ? 57 : 83;
}
function plotSeries(id, keys, curves, measure, unit) {
  const el = $(id),
    tip = el.nextElementSibling;
  const series = ['ResidualRL', 'PIP', 'APN'],
    colors = [AMBER, CYAN, CORAL];
  const values = series.map((k) => curves[k][measure]);
  let selected = keys.length - 1;
  function draw() {
    const surface = paintSurface(id);
    if (!surface) return;
    const { ctx, w, h } = surface;
    const from = 39,
      to = w - 19,
      top = 17,
      bottom = h - 28;
    const X = (i) => from + ((to - from) * i) / (keys.length - 1),
      Y = (v) => bottom - ((bottom - top) * v) / 100;
    ctx.textAlign = 'right';
    ctx.font = '600 13px ' + numFont;
    ctx.fillStyle = '#bdccd3';
    for (let i = 0; i <= 100; i += 25) {
      ctx.fillText(i + '%', from - 7, Y(i) + 4);
      points(
        ctx,
        [
          [from, Y(i)],
          [to, Y(i)],
        ],
        '#becfe329'
      );
      ctx.fillStyle = '#bdccd3';
    }
    ctx.textAlign = 'center';
    keys.forEach((v, i) => ctx.fillText(String(v), X(i), h - 8));
    points(
      ctx,
      [
        [X(selected), top],
        [X(selected), bottom],
      ],
      '#cedfe84a'
    );
    values.forEach((items, j) => {
      const pts = items.map((v, i) => [X(i), Y(v)]);
      points(ctx, pts, colors[j], 2);
      pts.forEach(([x, y], i) => circle(ctx, x, y, i === selected ? 4.4 : 2.8, colors[j], 1, true));
    });
    tip.innerHTML =
      '<span>' +
      keys[selected] +
      unit +
      '</span>' +
      values
        .map((row, i) => '<b style="color:' + colors[i] + '">' + row[selected].toFixed(1) + '%</b>')
        .join('');
    el.setAttribute(
      'aria-label',
      keys[selected] + unit + '，' + series.map((k, i) => k + ' ' + values[i][selected] + '%').join('，')
    );
    el.onpointermove = (e) => {
      const n = clamp(Math.round(((e.offsetX - from) / (to - from)) * (keys.length - 1)), 0, keys.length - 1);
      if (n !== selected) {
        selected = n;
        draw();
      }
    };
    el.onpointerdown = el.onpointermove;
    el.tabIndex = 0;
    el.onkeydown = (e) => {
      if (['ArrowRight', 'ArrowLeft'].includes(e.key)) {
        e.preventDefault();
        selected = clamp(selected + (e.key === 'ArrowRight' ? 1 : -1), 0, keys.length - 1);
        draw();
      }
    };
  }
  draw();
  return draw;
}
