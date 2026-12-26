'use strict';

// Single state sampler for the main scene, split view, instruments and on-board feed.
const durationOf = (ep) => Math.round((ep.frames.length - 1) * (ep.dt || 0.05) * 1e6) / 1e6;
function sampleFlight(ep, time) {
  const frames = ep.frames,
    step = ep.dt || 0.05;
  const frame = time >= durationOf(ep) ? frames.length - 1 : clamp(time / step, 0, frames.length - 1);
  const idx = Math.floor(frame),
    next = Math.min(idx + 1, frames.length - 1);
  const f0 = frames[idx],
    f1 = frames[next],
    a = frame - idx;
  const pos = (key) => to3(f0[key]).lerp(to3(f1[key]), a);
  const num = (key) => lerp(f0[key], f1[key], a);
  const yaw = lerpAngle(f0.yaw, f1.yaw, a),
    pitch = num('pitch'),
    roll = num('roll');
  const own3 = pos('own'),
    tgt3 = pos('tgt');
  const velocity = f0.own_vel
    ? pos('own_vel')
    : to3(frames[next].own)
        .sub(to3(frames[Math.max(0, idx - 1)].own))
        .divideScalar(step * Math.max(1, next - Math.max(0, idx - 1)));
  const inFov = f0.in_fov;
  const belief = f0.belief.map((v, i) => lerp(v, f1.belief[i], a));
  const targetVelocity = pos('tgt_vel');
  const mountDeg =
    f0.cam_tilt !== undefined ? lerp(f0.cam_tilt, f1.cam_tilt ?? f0.cam_tilt, a) : (ep.cam_mount_up_deg ?? 15);
  const camMat = physBasisMatrix(yaw, pitch * RAD, roll * RAD, mountDeg * RAD);
  return {
    own3,
    tgt3,
    est3: pos('est'),
    pip3: pos('pip'),
    yaw,
    pitch,
    roll,
    velocity,
    targetVelocity,
    camMat,
    inFov,
    sep: num('sep'),
    sigma: num('sigma'),
    tEq: num('t_eq'),
    belief,
    det: f0.det || null,
    stereoValid: f0.det ? f0.det.stereo_valid !== false : true,
    bearingRay: f0.det ? f0.det.bearing_ray || null : null,
    immMode: f0.imm_mode || '',
    phase: f0.phase || '',
    threat: f0.threat || 0,
    idx,
    frame,
    progress: frame / Math.max(1, frames.length - 1),
    finished: time >= durationOf(ep),
  };
}
function lineBuffer(parent, hex, opacity, count, dashed = false) {
  const points = new Float32Array(count * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(points, 3).setUsage(THREE.DynamicDrawUsage));
  const params = { color: linear(hex), transparent: true, opacity, depthWrite: false, toneMapped: false };
  const material = dashed
    ? new THREE.LineDashedMaterial({ ...params, dashSize: 0.31, gapSize: 0.16 })
    : new THREE.LineBasicMaterial(params);
  const line = new THREE.Line(geo, material);
  line.frustumCulled = false;
  parent.add(line);
  function set(from, to) {
    from.toArray(points, 0);
    to.toArray(points, 3);
    geo.attributes.position.needsUpdate = true;
    if (dashed) line.computeLineDistances();
  }
  return { points, line, geo, set };
}

// Geometry for optional analytic overlays is kept separate from physical objects.
function createGuideLayer(parent) {
  const root = new THREE.Group();
  parent.add(root);
  const cyan = 0x6fece6,
    red = 0xff6047,
    amber = 0xffbf42;
  const cone = new THREE.Group();
  root.add(cone);
  const coneFill = unlit(cyan, {
    transparent: true,
    opacity: 0.065,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const coneEdges = new THREE.LineBasicMaterial({
    color: linear(cyan),
    transparent: true,
    opacity: 0.56,
    toneMapped: false,
  });
  const vertices = [],
    edges = [];
  const corners = [
    [-1, 1, -1],
    [1, 1, -1],
    [1, -1, -1],
    [-1, -1, -1],
  ];
  corners.forEach((point, i) => {
    const next = corners[(i + 1) % 4];
    vertices.push(0, 0, 0, ...point, ...next);
    edges.push(0, 0, 0, ...point, ...point, ...next);
  });
  const geo = (array) =>
    new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(array, 3));
  mesh(cone, geo(vertices), coneFill, 0, 0, 0, false);
  cone.add(new THREE.LineSegments(geo(edges), coneEdges));
  const sigma = mesh(
    root,
    new THREE.IcosahedronGeometry(1, 1),
    unlit(amber, { wireframe: true, transparent: true, opacity: 0.32 }),
    0,
    0,
    0,
    false
  );
  const pip = mesh(
    root,
    new THREE.OctahedronGeometry(0.27),
    unlit(0xb7f4ff, { wireframe: true }),
    0,
    0,
    0,
    false
  );
  const pipRing = mesh(root, new THREE.TorusGeometry(0.46, 0.026, 6, 36), unlit(cyan), 0, 0, 0, false);
  const lead = lineBuffer(root, 0x9bcddd, 0.72, 2, true);
  const bearingRay = lineBuffer(root, 0x52f7e2, 0.78, 2, false);
  const shadows = [cyan, red].map((hex) => {
    const drop = lineBuffer(root, hex, 0.46, 2, true);
    const ring = mesh(
      root,
      new THREE.RingGeometry(0.44, 0.54, 40),
      unlit(hex, { side: THREE.DoubleSide, transparent: true, opacity: 0.75 }),
      0,
      0,
      0,
      false
    );
    ring.rotation.x = -Math.PI / 2;
    return { drop, ring };
  });
  function apply(ep, st, t) {
    const reach = Math.min(17, Math.max(3, st.sep));
    cone.position.copy(st.own3);
    cone.quaternion.setFromRotationMatrix(st.camMat);
    cone.scale.set(
      Math.tan((ep.fov_h_deg || 40) * RAD) * reach,
      Math.tan((ep.fov_v_deg || 24) * RAD) * reach,
      reach
    );
    coneFill.color.copy(linear(st.inFov ? cyan : red));
    coneEdges.color.copy(coneFill.color);
    const has3d = st.stereoValid !== false;
    pip.visible = has3d;
    pipRing.visible = has3d;
    sigma.visible = has3d;
    lead.line.visible = has3d;
    if (has3d) {
      pip.position.copy(st.pip3);
      pip.rotation.y = t * 1.45;
      pipRing.position.copy(st.pip3);
      pipRing.rotation.x = Math.sin(t * 0.9) * 0.45;
      pipRing.rotation.y = t * 2;
      sigma.position.copy(st.est3);
      sigma.scale.setScalar(clamp(st.sigma, 0.25, 2.5));
      lead.set(st.own3, st.pip3);
      bearingRay.line.visible = false;
    } else if (st.bearingRay) {
      bearingRay.line.visible = true;
      const r3 = to3(st.bearingRay).normalize();
      bearingRay.set(st.own3, st.own3.clone().addScaledVector(r3, 135));
    } else {
      bearingRay.line.visible = false;
    }
    shadows.forEach(({ drop, ring }, i) => {
      const p = i ? st.tgt3 : st.own3;
      ring.position.set(p.x, 0.047, p.z);
      drop.set(p, ring.position);
    });
  }
  return { root, apply };
}
function createBurst(parent) {
  const n = 75,
    rng = randomStream(706),
    speeds = [],
    positions = new Float32Array(n * 3);
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  for (let i = 0; i < n; i++) {
    const a = rng() * TAU,
      y = rng() * 2 - 1,
      d = Math.sqrt(1 - y * y);
    speeds.push(V3(Math.sin(a) * d, y, Math.cos(a) * d).multiplyScalar(1.5 + rng() * 6.2));
  }
  const root = new THREE.Group();
  parent.add(root);
  const wave = mesh(
    root,
    new THREE.RingGeometry(0.96, 1, 64),
    unlit(0xffb847, {
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    }),
    0,
    0,
    0,
    false
  );
  const burst = new THREE.Points(
    geom,
    new THREE.PointsMaterial({
      map: glowMap,
      size: 0.39,
      color: linear(0xffbf5d),
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    })
  );
  burst.frustumCulled = false;
  root.add(burst);
  const flash = glow(root, 0, 0, 0, 0xffd3a0, 6, 0);
  function update(st, ep, age, cam) {
    const success = ep.outcome === 'captured';
    root.visible = age >= 0 && age < 0.86 && (success || ep.outcome === 'collided');
    if (!root.visible) return;
    root.position.copy(success ? st.tgt3 : st.own3);
    const k = age / 0.86;
    wave.material.color.copy(linear(success ? 0xffce63 : 0xff6940));
    wave.material.opacity = 0.79 * (1 - k) ** 2;
    wave.scale.setScalar(0.12 + 1.99 * (1 - (1 - k) ** 3));
    wave.quaternion.copy(cam.quaternion);
    flash.material.opacity = 0.89 * Math.max(0, 1 - k * 3);
    burst.material.opacity = 1 - k;
    for (let i = 0; i < n; i++) {
      const v = speeds[i];
      positions[i * 3] = v.x * age;
      positions[i * 3 + 1] = v.y * age - 4.9 * age * age;
      positions[i * 3 + 2] = v.z * age;
    }
    geom.attributes.position.needsUpdate = true;
  }
  return { root, update };
}
function createSimRig(scene) {
  const group = new THREE.Group(),
    own = createQuadrotor(true),
    target = createQuadrotor(false);
  group.add(own.root, target.root);
  scene.add(group);
  const overlays = new THREE.Group();
  group.add(overlays);
  const guides = createGuideLayer(overlays),
    burst = createBurst(overlays);
  const trails = new THREE.Group();
  overlays.add(trails);
  const tracks = [0x74eee3, 0xff684c].flatMap((hex) => [
    lineBuffer(trails, hex, 0.99, 512),
    lineBuffer(trails, hex, 0.28, 512),
  ]);
  let episode;
  function setEpisode(ep) {
    episode = ep;
    tracks.forEach(({ points }, i) => {
      const key = i < 2 ? 'own' : 'tgt';
      ep.frames.forEach((f, j) => {
        const [x, y, z] = f[key];
        points[3 * j] = x;
        points[3 * j + 1] = i % 2 ? 0.045 : z;
        points[3 * j + 2] = -y;
      });
    });
  }
  function update(st, t, flags) {
    own.root.position.copy(st.own3);
    own.root.quaternion.setFromRotationMatrix(physBasisMatrix(st.yaw, st.pitch * RAD, st.roll * RAD));
    target.root.position.copy(st.tgt3);
    const v = st.targetVelocity;
    target.root.quaternion.setFromRotationMatrix(
      physBasisMatrix(Math.atan2(-v.z, v.x), Math.min(0.32, Math.hypot(v.x, v.z) * 0.025), 0)
    );
    const parked = st.phase === 'SENTRY' || st.phase === 'ASSESSING';
    own.update(t, parked ? 0 : 1);
    target.update(t * 0.94, 1);
    guides.root.visible = flags.guides;
    if (flags.guides) guides.apply(episode, st, t);
    trails.visible = flags.trails;
    if (trails.visible)
      tracks.forEach(({ geo, points }, i) => {
        const j = st.idx + 1,
          key = i < 2 ? 'own' : 'tgt',
          p = st[key + '3'];
        // Restore the previously interpolated endpoint before a scrub or replay.
        const previous = geo.userData.end;
        if (previous !== undefined && previous < episode.frames.length) {
          const [x, y, z] = episode.frames[previous][key];
          points[3 * previous] = x;
          points[3 * previous + 1] = i % 2 ? 0.045 : z;
          points[3 * previous + 2] = -y;
        }
        if (j < episode.frames.length) {
          points[3 * j] = p.x;
          points[3 * j + 1] = i % 2 ? 0.045 : p.y;
          points[3 * j + 2] = p.z;
        }
        geo.userData.end = j;
        geo.setDrawRange(0, Math.min(episode.frames.length, j + 1));
        geo.attributes.position.needsUpdate = true;
      });
  }
  return { group, own, target, overlays, burst, setEpisode, update };
}

// Both split cameras follow the same shot list and the same playback clock.
function orbitController(canvas, onActivate) {
  const home = { theta: 0.64, phi: 1.08, radius: 132 };
  let { theta, phi, radius } = home;
  let targetTheta = theta,
    targetPhi = phi,
    targetRadius = radius;
  const center = V3(0, 13, -13),
    pointers = new Map();
  let offset = 0,
    manualFov = null;
  // Start a mouse/touch orbit from the current lens. A scroll should zoom into what
  // the user can already see, without jumping out to the wide survey shot.
  function enterOrbit(e) {
    const view = onActivate(e.clientX, e.clientY);
    if (!view) return;
    const cam = view.cam;
    const distance = clamp(cam.position.distanceTo(view.state.own3), 2, 163);
    center.copy(cam.position).addScaledVector(cam.getWorldDirection(V3()), distance);
    const polar = new THREE.Spherical().setFromVector3(cam.position.clone().sub(center));
    radius = targetRadius = polar.radius;
    theta = targetTheta = polar.theta;
    phi = targetPhi = clamp(polar.phi, 0.003, 1.79);
    manualFov = cam.fov;
  }
  const zoom = (scale) => {
    targetRadius = clamp(targetRadius * scale, 4, 380);
  };
  function reset() {
    manualFov = null;
    center.set(0, 13, -13);
    targetRadius = radius = home.radius;
    targetTheta = theta = home.theta;
    targetPhi = phi = home.phi;
  }
  function pan(dx, dy) {
    const sp = radius * 0.0013;
    center.addScaledVector(V3(Math.cos(theta), 0, -Math.sin(theta)), -sp * dx);
    center.addScaledVector(
      V3(-Math.sin(theta) * Math.cos(phi), Math.sin(phi), -Math.cos(theta) * Math.cos(phi)),
      sp * dy
    );
    center.clamp(V3(-160, 0, -160), V3(160, 90, 160));
  }
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey });
    offset = 0;
  });
  canvas.addEventListener('lostpointercapture', (e) => pointers.delete(e.pointerId));
  canvas.addEventListener('pointermove', (e) => {
    const p = pointers.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x,
      dy = e.clientY - p.y;
    offset += Math.abs(dx) + Math.abs(dy);
    if (offset > 3) {
      enterOrbit(e);
      if (pointers.size > 1) {
        const other = [...pointers.values()].find((pt) => pt !== p);
        const before = Math.hypot(p.x - other.x, p.y - other.y);
        const after = Math.hypot(e.clientX - other.x, e.clientY - other.y);
        if (before > 2 && after > 2) zoom(before / after);
        pan(dx * 0.5, dy * 0.5);
      } else if (p.pan) pan(dx, dy);
      else {
        targetTheta -= dx * 0.0063;
        targetPhi = clamp(targetPhi - dy * 0.0062, 0.02, 1.78);
      }
    }
    p.x = e.clientX;
    p.y = e.clientY;
  });
  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      enterOrbit(e);
      zoom(Math.exp(clamp(e.deltaY * (e.deltaMode ? 0.056 : 0.0014), -0.39, 0.39)));
    },
    { passive: false }
  );
  canvas.addEventListener('dblclick', (e) => {
    enterOrbit(e);
    reset();
  });
  return {
    reset,
    update(dt) {
      const f = 1 - Math.exp(-dt * 19);
      theta = lerp(theta, targetTheta, f);
      phi = lerp(phi, targetPhi, f);
      radius = lerp(radius, targetRadius, f);
    },
    pose(cam) {
      if (manualFov) cam.fov = manualFov;
      cam.position.setFromSphericalCoords(radius, phi, theta).add(center);
      cam.position.y = Math.max(0.32, cam.position.y);
      cam.lookAt(center);
    },
  };
}

function frameBounds(episodes) {
  const box = new THREE.Box3();
  for (const ep of episodes) {
    for (const f of ep.frames) box.expandByPoint(to3(f.own)).expandByPoint(to3(f.tgt));
    for (const pt of ep.goals) box.expandByPoint(to3(pt));
  }
  const size = box.getSize(V3());
  return { center: box.getCenter(V3()), w: size.x + 8, h: size.z + 8, top: box.max.y };
}
// Plan a dolly path once per replay. A sudden camera cut when a tower passes the
// line of sight can be disorienting. Search nearby camera angles across the whole
// shot, penalising both occlusion and changes of direction. This only moves the lens.
const shotCache = new WeakMap();
function planShot(ep, mode, aspect) {
  const last = ep.frames.length - 1,
    compact = clamp((1.43 - aspect) / 0.8),
    portrait = clamp((0.97 - aspect) / 0.43);
  const initial = ep.frames[0];
  const bearing = Math.atan2(initial.tgt[0] - initial.own[0], initial.tgt[1] - initial.own[1]);
  const chase = mode === 'chase';
  let previousAngle = bearing;
  const shots = ep.frames.map((f, i) => {
    const p = i / Math.max(last, 1),
      retreat = smooth(0.01, 0.64, p),
      end = smooth(0.71, 1, p);
    const dir = Math.atan2(f.tgt[0] - f.own[0], f.tgt[1] - f.own[1]);
    const turn = clamp(lerpAngle(bearing, dir, 1) - bearing, -1.2, 1.2) * smooth(0.23, 0.72, p);
    const arc = 0.47 - 0.21 * compact - 0.09 * portrait + (0.34 - 0.16 * compact) * retreat + 0.26 * end;
    const az = chase ? Math.PI / 2 - f.yaw : bearing + turn - arc;
    const dist = chase
      ? 4.1 + compact * 0.67
      : 2.77 + compact * 1.13 + portrait * 1.38 + retreat * 4.94 - end * 1.81;
    const high = chase ? 1.85 : 0.3 + compact * 0.28 + 3.41 * retreat - 0.41 * end;
    // Avoid whipping the camera round on the last samples of a close pass.
    const amount = chase ? 1 : 1 - smooth(0.73, 0.89, p);
    previousAngle = lerpAngle(previousAngle, az, amount);
    return { az: previousAngle, dist, high };
  });
  const paths = [];
  for (let i = 0; i <= last; i++) {
    const f = ep.frames[i],
      { dist, high, az } = shots[i],
      row = [];
    // Adjacent choices differ by 7 degrees. The natural view is always the preferred one.
    const span = ep.obstacles?.length ? 14 : 0;
    for (let j = -span; j <= span; j++) {
      const delta = j * 0.122,
        angle = az + delta;
      const dx = -Math.sin(angle) * dist,
        dz = Math.cos(angle) * dist;
      let cost = delta * delta * (chase ? 2.4 : 1.55);
      for (const [x, y, r, h] of ep.obstacles || []) {
        const ox = f.own[0] - x,
          oz = -f.own[1] + y;
        const k = clamp(-(ox * dx + oz * dz) / (dist * dist));
        if (f.own[2] + k * high >= h + 0.65) continue;
        const clearance = Math.hypot(ox + k * dx, oz + k * dz) - r;
        cost += Math.pow(Math.max(0, 0.85 - clearance), 2) * (k > 0.02 ? 14 : 2);
      }
      let prev = 0,
        best = Infinity;
      if (i > 0) {
        const lastRow = paths[i - 1];
        for (let n = 0; n < lastRow.length; n++) {
          const node = lastRow[n];
          const transition = node.cost + Math.pow(node.angle - angle, 2) * 22;
          if (transition < best) {
            best = transition;
            prev = n;
          }
        }
        cost += best;
      }
      row.push({ angle, cost, prev });
    }
    paths.push(row);
  }
  let selected = paths[last].reduce((best, v, i, row) => (v.cost < row[best].cost ? i : best), 0);
  for (let i = last; i >= 0; i--) {
    const node = paths[i][selected];
    shots[i].az = node.angle;
    selected = node.prev;
  }
  return shots.map((s, i) => {
    let az = 0,
      mass = 0;
    for (let j = -3; j <= 3; j++) {
      const w = Math.exp(-j * j * 0.28);
      az += w * shots[clamp(i + j, 0, last)].az;
      mass += w;
    }
    return { ...s, az: az / mass };
  });
}
function cameraTrack(ep, mode, aspect, st) {
  let cache = shotCache.get(ep);
  if (!cache) {
    cache = {};
    shotCache.set(ep, cache);
  }
  const key = mode + ':' + aspect.toFixed(3);
  if (cache.key !== key) {
    cache.shots = planShot(ep, mode, aspect);
    cache.key = key;
  }
  const a = cache.shots[st.idx],
    b = cache.shots[Math.min(st.idx + 1, cache.shots.length - 1)],
    k = st.frame - st.idx;
  return { az: lerp(a.az, b.az, k), dist: lerp(a.dist, b.dist, k), high: lerp(a.high, b.high, k) };
}
function poseCamera(cam, st, ep, mode, orbit, bounds, activeTime, idle, split) {
  const aspect = cam.aspect,
    compact = clamp((1.43 - aspect) / 0.8),
    portrait = clamp((0.97 - aspect) / 0.43);
  const p = st.progress;
  cam.up.set(0, 1, 0);
  let strength = 0;
  if (mode === 'field') {
    cam.fov = 53 + 11 * compact;
    cam.position.set(-12, 1.09, 19);
    cam.lookAt(-18, 4.85, -18);
    strength = 0.28;
  } else if (mode === 'top') {
    const dist = (0.5 * Math.max(bounds.w / (aspect * 0.83), bounds.h / 0.69)) / Math.tan(23 * RAD);
    cam.fov = 46;
    cam.up.set(0, 0, -1);
    cam.position.copy(bounds.center);
    cam.position.y = bounds.top + dist;
    if (!split && aspect < 0.94) cam.position.z += bounds.h * 0.1;
    cam.lookAt(V3(cam.position.x, 0, cam.position.z));
  } else if (mode === 'orbit') {
    cam.fov = 49 + compact * 8;
    orbit.pose(cam);
  } else {
    const chase = mode === 'chase';
    const shot = cameraTrack(ep, mode, aspect, st);
    const sway = chase ? 0 : idle * Math.sin(activeTime * 0.36) * 0.021;
    const az = shot.az + sway,
      dist = shot.dist;
    const high = shot.high + (chase ? 0 : idle * Math.sin(activeTime * 0.54) * 0.035);
    const onPad = !chase && ep.launch_pad && (st.phase === 'SENTRY' || st.phase === 'ASSESSING');
    const lift = onPad ? -0.055 : 0;
    cam.position.copy(st.own3).add(V3(-Math.sin(az) * dist, high + lift, Math.cos(az) * dist));
    const a = st.own3.clone().sub(cam.position).normalize();
    const b = st.tgt3.clone().sub(cam.position).normalize();
    const pull = smooth(0.01, 0.56, p);
    const bias = chase
      ? 0.19
      : lerp(0.26 - 0.17 * portrait, 0.34 + 0.062 * compact - 0.064 * portrait, smooth(0.06, 0.54, p));
    const dir = a.clone().lerp(b, bias).normalize();
    dir.y += chase ? 0.009 - portrait * 0.112 : lerp(-0.006, -0.038, pull) - 0.12 * portrait;
    if (onPad) dir.y += 0.056;
    cam.lookAt(cam.position.clone().add(dir));
    cam.rotateZ(chase ? -st.roll * RAD * 0.058 : -Math.sin(smooth(0.09, 0.84, p) * Math.PI) * 0.036);
    // Fit the two subjects, preserving a clear strip for the timeline on narrow screens.
    const inv = cam.quaternion.clone().invert();
    const own = a.applyQuaternion(inv),
      target = b.applyQuaternion(inv);
    const vfov = chase ? 53 + compact * 7 : 45 + 9 * compact + pull * 6 + (onPad ? 7 : 0);
    const fit = (v, margin) => Math.max(Math.abs(v.x) / aspect, Math.abs(v.y)) / Math.max(0.26, -v.z) / margin;
    const need = Math.max(fit(own, 0.57), fit(target, 0.84));
    cam.fov = clamp(Math.max(vfov, (Math.atan(need) * 2) / RAD), vfov, 76);
    strength = chase ? 0.39 : split ? 0.42 : lerp(0.61, 0.32, pull);
  }
  cam.updateProjectionMatrix();
  cam.updateMatrixWorld(true);
  return { focus: Math.max(0.5, cam.position.distanceTo(st.own3)), amount: strength };
}
