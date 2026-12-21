'use strict';

// Hard-surface fuselage sections run nose (-Z) to tail. Each ring has four chamfered corners.
function hull(sections) {
  const xyz = [],
    uvs = [],
    index = [];
  const rings = sections.map(([z, y, w, h, k = 0.25]) => [
    [w, y - h * (1 - k), z],
    [w, y + h * (1 - k), z],
    [w * (1 - k), y + h, z],
    [-w * (1 - k), y + h, z],
    [-w, y + h * (1 - k), z],
    [-w, y - h * (1 - k), z],
    [-w * (1 - k), y - h, z],
    [w * (1 - k), y - h, z],
  ]);
  for (let side = 0; side < 8; side++) {
    for (let j = 0; j < rings.length; j++) {
      const start = xyz.length / 3;
      xyz.push(...rings[j][side], ...rings[j][(side + 1) % 8]);
      uvs.push(0, j / (rings.length - 1), 1, j / (rings.length - 1));
      if (j) index.push(start - 2, start - 1, start, start - 1, start + 1, start);
    }
  }
  for (const [ring, dir] of [
    [rings[0], -1],
    [rings.at(-1), 1],
  ]) {
    const start = xyz.length / 3;
    for (const p of ring) {
      xyz.push(...p);
      uvs.push(0.5 + p[0], 0.5 + p[1]);
    }
    for (let j = 1; j < 7; j++) {
      if (dir > 0) index.push(start, start + j, start + j + 1);
      else index.push(start, start + j + 1, start + j);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(xyz, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(index);
  g.computeVertexNormals();
  return g;
}
function armShape(a, b, profile) {
  const start = V3(...a),
    end = V3(...b);
  const dir = end.clone().sub(start);
  const geometry = hull(profile.map(([t, y, w, h, k]) => [t * dir.length(), y, w, h, k]));
  geometry.applyMatrix4(
    new THREE.Matrix4().makeRotationFromQuaternion(
      new THREE.Quaternion().setFromUnitVectors(V3(0, 0, 1), dir.normalize())
    )
  );
  geometry.translate(...a);
  return geometry;
}
// Merge the fixed fairings by finish, preserving sharp crease lines and per-part UVs.
function mergeShells(parent, parts) {
  for (const [mat, geometries] of parts) {
    const position = [],
      normal = [],
      uv = [],
      index = [];
    for (const g of geometries) {
      const base = position.length / 3;
      for (const i of g.index.array) index.push(i + base);
      position.push(...g.attributes.position.array);
      normal.push(...g.attributes.normal.array);
      uv.push(...g.attributes.uv.array);
      g.dispose();
    }
    const combined = new THREE.BufferGeometry();
    combined.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
    combined.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
    combined.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    combined.setIndex(index);
    mesh(parent, combined, mat);
  }
}
function carbonWeave() {
  const tex = canvasMap(128, 128, (ctx) => {
    for (let y = 0; y < 16; y++)
      for (let x = 0; x < 16; x++) {
        const light = (x + y) % 4 < 2;
        ctx.fillStyle = light ? '#33383f' : '#21252b';
        ctx.fillRect(8 * x, 8 * y, 8, 8);
        ctx.fillStyle = 'rgba(123,137,145,.16)';
        for (let i = 0; i < 4; i++)
          ctx.fillRect(8 * x + (light ? i * 2 : 0), 8 * y + (light ? 0 : i * 2), light ? 1 : 8, light ? 8 : 1);
      }
  });
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 6);
  return tex;
}
const carbonFibre = coating(0xffffff, 0.46, 0.46, { map: carbonWeave() });
const midnight = weathered(coating(0x252e34, 0.32, 0.57), 2.6, 0.72);
const tungsten = weathered(coating(0x464d50, 0.39, 0.64), 2.6, 0.81);
const lens = coating(0x192c39, 0.094, 0.83);
const propPlane = new THREE.CircleGeometry(0.344, 64);
const rotorBearing = new THREE.CylinderGeometry(1, 1, 1, 28);
const socketHead = new THREE.CylinderGeometry(1, 1, 1, 6);
function bladeMap(warm) {
  return canvasMap(512, 512, (ctx) => {
    ctx.translate(256, 256);
    for (let j = 0; j < 3; j++) {
      ctx.rotate(TAU / 3);
      for (let k = 0; k < 28; k++) {
        ctx.save();
        ctx.rotate(-0.038 * k);
        ctx.fillStyle = 'rgba(8,16,21,' + (k === 0 ? 0.44 : 0.087 * (1 - k / 28)) + ')';
        ctx.beginPath();
        ctx.moveTo(18, -8);
        ctx.bezierCurveTo(106, -38, 140, -8, 246, 7);
        ctx.lineTo(251, 18);
        ctx.bezierCurveTo(197, 31, 97, 17, 18, 9);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(0, 0, 236, -0.045, 0.097);
        ctx.lineWidth = 9;
        ctx.strokeStyle = warm ? 'rgba(253,185,77,.104)' : 'rgba(238,96,77,.078)';
        ctx.stroke();
        ctx.restore();
      }
    }
    const grad = ctx.createRadialGradient(0, 0, 32, 0, 0, 252);
    grad.addColorStop(0, 'rgba(34,39,42,.04)');
    grad.addColorStop(0.55, 'rgba(16,24,29,.12)');
    grad.addColorStop(0.93, 'rgba(109,121,122,.11)');
    grad.addColorStop(1, 'rgba(166,184,193,.03)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(0, 0, 252, 0, TAU);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(0, 0, 249, 0, TAU);
    ctx.strokeStyle = 'rgba(208,220,230,.21)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });
}
const propFinishes = [false, true].map((on) =>
  unlit(0xffffff, { map: bladeMap(on), transparent: true, depthWrite: false, side: THREE.DoubleSide })
);
function createQuadrotor(friendly) {
  const root = new THREE.Group(),
    b = new Parts(root, true, rotorBearing),
    shells = new Map(),
    rotors = [],
    nav = [];
  const paint = friendly ? 0x9da7aa : 0x9e3424;
  const yellow = friendly ? 0xf59018 : 0xee4d32;
  const signature = friendly ? 0x7ef6ed : 0xff452a;
  const body = weathered(coating(paint, 0.34, 0.41), 2.3, 0.84),
    trim = weathered(coating(yellow, 0.34, 0.38), 3.1, 0.85);
  const black = 0x101619,
    gray = 0x363d41,
    steel = 0x899092,
    silver = 0xc5ced1;
  function shell(mat, geometry) {
    if (!shells.has(mat)) shells.set(mat, []);
    shells.get(mat).push(geometry);
  }
  function led(x, y, z, color, w, h, d, spread = 0.15) {
    b.box(x, y, z, w, h, d, color, null, lightCoat);
    nav.push(glow(root, x, y, z + Math.sign(z) * d * 0.5, color, spread, 0.55));
  }
  shell(
    midnight,
    hull([
      [-0.486, 0.025, 0.108, 0.036, 0.46],
      [-0.434, 0.022, 0.172, 0.075, 0.34],
      [-0.25, 0.015, 0.212, 0.116],
      [0.18, 0.002, 0.199, 0.114],
      [0.339, 0.019, 0.177, 0.094],
      [0.443, 0.041, 0.127, 0.054],
    ])
  );
  shell(
    carbonFibre,
    hull([
      [-0.387, -0.048, 0.127, 0.05],
      [-0.24, -0.073, 0.192, 0.064],
      [0.235, -0.064, 0.176, 0.06],
      [0.384, -0.026, 0.121, 0.038],
    ])
  );
  shell(
    body,
    hull([
      [-0.488, 0.072, 0.116, 0.022],
      [-0.436, 0.104, 0.157, 0.054, 0.34],
      [-0.265, 0.123, 0.198, 0.083, 0.39],
      [-0.125, 0.132, 0.193, 0.086, 0.34],
      [0.17, 0.131, 0.177, 0.069, 0.36],
      [0.244, 0.126, 0.167, 0.068, 0.41],
    ])
  );
  shell(
    trim,
    hull([
      [0.248, 0.124, 0.166, 0.066, 0.4],
      [0.304, 0.114, 0.154, 0.064, 0.4],
    ])
  );
  shell(
    body,
    hull([
      [0.308, 0.112, 0.153, 0.064, 0.4],
      [0.357, 0.107, 0.144, 0.058, 0.39],
      [0.43, 0.086, 0.124, 0.042, 0.3],
    ])
  );
  // Dorsal battery latch, rubber gasket, inset telemetry strip and machined rear grille.
  shell(
    tungsten,
    hull([
      [-0.259, 0.204, 0.084, 0.005],
      [-0.196, 0.214, 0.086, 0.009],
      [0.109, 0.204, 0.076, 0.009],
      [0.153, 0.199, 0.068, 0.004],
    ])
  );
  b.box(0, 0.217, 0.026, 0.086, 0.009, 0.042, black, [0.02, 0, 0]);
  for (let i = 0; i < 4; i++)
    b.box((i - 1.5) * 0.016, 0.222, 0.026, 0.01, 0.004, 0.018, signature, null, lightCoat);
  for (let j = -3; j <= 3; j++) b.box(0, 0.222, -0.127 + j * 0.017, 0.133, 0.005, 0.008, black, [0.035, 0, 0]);
  shell(
    midnight,
    hull([
      [0.427, 0.052, 0.123, 0.052],
      [0.451, 0.055, 0.114, 0.047],
    ])
  );
  b.box(0, 0.054, 0.452, 0.191, 0.071, 0.012, black);
  for (let i = -6; i <= 6; i++)
    b.box(i * 0.013, 0.055, 0.461, 0.005, 0.059, 0.013, gray, [0, 0.18, 0], metalCoat);
  led(0, 0.112, 0.447, signature, 0.137, 0.014, 0.011, 0.21);
  b.box(0, -0.077, 0.355, 0.126, 0.018, 0.066, black, [-0.56, 0, 0]);
  // Battery release, twin heatsink rails and countersunk fasteners.
  b.box(0, -0.022, 0.419, 0.157, 0.047, 0.026, gray, [0.34, 0, 0], metalCoat);
  b.box(0, -0.017, 0.437, 0.096, 0.017, 0.011, black, [0.34, 0, 0]);
  for (let j = -2; j <= 2; j++) b.box(0.014 * j, -0.017, 0.444, 0.006, 0.011, 0.003, steel, [0.34, 0, 0]);
  for (const s of [-1, 1]) {
    b.box(s * 0.126, 0.036, 0.399, 0.021, 0.069, 0.083, gray, [0.21, -s * 0.24, 0], metalCoat);
    b.box(s * 0.157, 0.013, 0.33, 0.029, 0.049, 0.071, yellow, [0, -s * 0.496, 0]);
    b.box(s * 0.122, -0.012, 0.367, 0.063, 0.049, 0.032, black, [0.42, -s * 0.41, 0]);
    b.box(s * 0.069, 0.116, 0.437, 0.021, 0.024, 0.024, gray, [0.265, 0, 0], metalCoat);
    b.pole(s * 0.105, 0.024, 0.455, 0.007, 0.009, steel, [Math.PI / 2, 0, 0]);
    b.shape(socketHead, metalCoat, black, s * 0.105, 0.024, 0.46, 0.004, 0.004, 0.004, [Math.PI / 2, 0, 0]);
    for (let i = 0; i < 3; i++)
      b.box(s * 0.058, -0.119, -0.031 + i * 0.068, 0.016, 0.016, 0.032, gray, null, metalCoat);
    b.beam([s * 0.089, -0.144, -0.22], [s * 0.085, -0.129, 0.246], 0.01, black);
    b.beam([s * 0.087, -0.138, 0.237], [s * 0.103, -0.08, 0.304], 0.012, gray);
    b.beam([s * 0.155, -0.083, 0.228], [s * 0.181, -0.146, 0.232], 0.006, yellow);
    b.beam([s * 0.181, -0.146, 0.232], [s * 0.202, -0.158, 0.197], 0.006, yellow);
    b.beam([s * 0.202, -0.158, 0.197], [s * 0.182, -0.076, 0.128], 0.006, black);
  }
  for (const s of [-1, 1]) {
    const x = s * 0.16;
    b.box(x, 0.002, -0.02, 0.103, 0.074, 0.368, gray, null, metalCoat);
    for (let i = 0; i < 8; i++)
      b.box(x + s * 0.056, 0.008, -0.173 + i * 0.026, 0.018, 0.058, 0.014, black, [-0.29, 0, 0]);
    b.box(x + s * 0.027, 0.094, -0.023, 0.019, 0.048, 0.224, yellow, [0, s * 0.048, 0]);
    for (const z of [-0.242, 0.226]) {
      b.pole(s * 0.119, 0.194, z, 0.012, 0.009, steel, null, metalCoat);
      b.pole(s * 0.119, 0.2, z, 0.005, 0.005, black);
      b.box(s * 0.179, -0.072, z, 0.056, 0.069, 0.099, gray, null, metalCoat);
    }
    // Twin swept antennae and optional stereo sensors on the tail.
    b.pole(s * 0.113, 0.152, 0.317, 0.019, 0.034, black);
    b.beam([s * 0.113, 0.152, 0.317], [s * 0.144, 0.319, 0.416], 0.009, black);
    b.beam([s * 0.133, 0.265, 0.384], [s * 0.149, 0.343, 0.43], 0.013, gray);
    b.beam([s * 0.136, 0.28, 0.391], [s * 0.138, 0.29, 0.398], 0.014, yellow);
    b.pole(s * 0.093, 0.059, 0.456, 0.024, 0.019, steel, [Math.PI / 2, 0, 0]);
    b.pole(s * 0.093, 0.059, 0.47, 0.019, 0.017, 0x0b1b20, [Math.PI / 2, 0, 0], metalCoat);
    b.ball(s * 0.093 + 0.005, 0.063, 0.479, 0.003, signature, lightCoat);
    // Carbon landing bows, with flexible feet.
    for (const z of [-0.2, 0.2]) {
      const end = [s * 0.246, -0.227, z * 1.14];
      b.beam([s * 0.148, -0.053, z], end, 0.018, black);
      b.beam([s * 0.217, -0.167, z * 1.09], end, 0.021, gray);
      b.beam([s * 0.161, -0.081, z], [s * 0.186, -0.122, z * 1.04], 0.024, paint);
      b.pole(end[0], -0.23, end[2], 0.025, 0.044, black);
    }
    b.beam([s * 0.246, -0.248, -0.246], [s * 0.246, -0.248, 0.25], 0.015, black);
    b.beam([s * 0.246, -0.248, -0.246], [s * 0.246, -0.231, -0.282], 0.015, gray);
    for (const z of [-0.218, 0.218])
      b.beam([s * 0.246, -0.248, z - 0.032], [s * 0.246, -0.248, z + 0.032], 0.018, gray);

    // Tapered motor arms terminate in an ESC shroud and stacked rotor bell.
    for (const front of [-1, 1]) {
      const x = s * (front > 0 ? 0.594 : 0.603),
        z = front * (front > 0 ? 0.394 : 0.418);
      const start = [s * 0.111, 0.019, front * 0.155],
        tip = [x, 0.086, z];
      shell(
        carbonFibre,
        armShape(start, tip, [
          [0, 0, 0.086, 0.066],
          [0.37, 0, 0.069, 0.051],
          [0.84, 0, 0.046, 0.039],
          [1, 0, 0.059, 0.054],
        ])
      );
      shell(
        body,
        armShape(start, tip, [
          [0.1, 0.022, 0.084, 0.052],
          [0.33, 0.031, 0.074, 0.045],
          [0.65, 0.029, 0.056, 0.029],
        ])
      );
      shell(
        trim,
        armShape(start, tip, [
          [0.657, 0.021, 0.055, 0.036],
          [0.721, 0.019, 0.052, 0.034],
        ])
      );
      shell(
        tungsten,
        armShape(start, tip, [
          [0.727, 0.007, 0.051, 0.045],
          [0.91, 0, 0.063, 0.052],
          [1.07, 0, 0.068, 0.052],
        ])
      );
      // Folding joint with a hinge pin, retaining collars and a protected wiring run.
      const join = (f, y = 0) => [lerp(start[0], x, f), lerp(start[1], tip[1], f) + y, lerp(start[2], z, f)];
      for (const [t, r, col] of [
        [0.235, 0.043, gray],
        [0.26, 0.042, black],
        [0.781, 0.027, black],
      ]) {
        const v = join(t, 0.035);
        b.pole(...v, r, 0.096, col, null, metalCoat);
        b.pole(v[0], v[1] + 0.053, v[2], r * 0.733, 0.009, steel, null, metalCoat);
        b.shape(socketHead, metalCoat, black, v[0], v[1] + 0.058, v[2], r * 0.37, 0.005, r * 0.37);
      }
      b.beam(join(0.27, -0.052), join(0.78, -0.04), 0.009, black);
      b.beam(join(0.775, -0.04), join(0.91, -0.008), 0.009, yellow);
      b.beam(join(0.3, -0.048), join(0.35, -0.047), 0.012, steel);
      for (const t of [0.448, 0.542]) {
        const stud = join(t, 0.022);
        b.pole(stud[0], stud[1], stud[2] + front * 0.059, 0.009, 0.018, gray, [Math.PI / 2, 0, 0]);
        b.pole(stud[0], stud[1], stud[2] + front * 0.069, 0.005, 0.005, steel, [Math.PI / 2, 0, 0]);
      }
      const motorY = 0.087;
      for (const [y, rad, h, color, coat] of [
        [-0.043, 0.076, 0.062, gray, metalCoat],
        [-0.076, 0.067, 0.015, black],
        [-0.088, 0.054, 0.015, paint],
        [0, 0.077, 0.035, black],
        [0.026, 0.08, 0.014, yellow],
        [0.044, 0.063, 0.02, 0xad6536, metalCoat],
        [0.069, 0.073, 0.038, gray, metalCoat],
        [0.088, 0.069, 0.006, silver, metalCoat],
        [0.098, 0.052, 0.014, black],
        [0.112, 0.035, 0.032, black],
        [0.131, 0.047, 0.012, gray, metalCoat],
        [0.144, 0.034, 0.016, steel, metalCoat],
        [0.157, 0.027, 0.012, black],
      ])
        b.pole(x, motorY + y, z, rad, h, color, null, coat || commonCoat);
      b.shape(socketHead, metalCoat, steel, x, motorY + 0.167, z, 0.018, 0.015, 0.018);
      b.shape(socketHead, metalCoat, black, x, motorY + 0.176, z, 0.008, 0.004, 0.008);
      for (let n = 0; n < 12; n++) {
        const angle = (TAU * n) / 12;
        b.box(
          x + Math.sin(angle) * 0.072,
          motorY + 0.069,
          z + Math.cos(angle) * 0.072,
          0.015,
          0.023,
          0.005,
          black,
          [0, angle, 0]
        );
        b.pole(
          x + 0.062 * Math.sin(angle),
          motorY + 0.041,
          z + 0.062 * Math.cos(angle),
          0.006,
          0.021,
          0xc56d37
        );
        if (n % 3 === 0)
          b.pole(
            x + 0.058 * Math.sin(angle),
            motorY + 0.093,
            z + 0.058 * Math.cos(angle),
            0.005,
            0.008,
            silver
          );
        if (n % 2 === 0)
          b.pole(x + 0.051 * Math.sin(angle), motorY - 0.088, z + 0.051 * Math.cos(angle), 0.004, 0.015, black);
      }
      const lampColor = friendly ? (front === 1 ? signature : s < 0 ? 0xff4933 : 0x64ffa3) : signature;
      b.pole(x, motorY - 0.053, z, 0.077, 0.014, lampColor, null, lightCoat);
      nav.push(glow(root, x, motorY - 0.042, z + front * 0.077, lampColor, 0.225, 0.71));
      const r = new THREE.Group();
      r.position.set(x, motorY + 0.13, z);
      root.add(r);
      const blades = mesh(r, propPlane, propFinishes[+friendly], 0, 0, 0, false);
      blades.rotation.x = -Math.PI / 2;
      rotors.push({ mesh: r, dir: s * front });
    }
  }
  // Underslung stabilised optics. Negative Z is the optical axis.
  b.box(0, -0.064, -0.327, 0.262, 0.08, 0.18, black);
  b.pole(0, -0.125, -0.347, 0.084, 0.07, gray);
  b.pole(0, -0.145, -0.347, 0.091, 0.019, yellow);
  b.box(0, -0.187, -0.362, 0.208, 0.111, 0.111, gray);
  b.ball(0, -0.196, -0.367, 0.1, black);
  for (const s of [-1, 1]) {
    b.pole(s * 0.111, -0.194, -0.36, 0.051, 0.034, steel, [0, 0, Math.PI / 2]);
    b.pole(s * 0.132, -0.194, -0.36, 0.038, 0.016, black, [0, 0, Math.PI / 2]);
    b.pole(s * 0.088, 0.038, -0.472, 0.043, 0.045, black, [Math.PI / 2, 0, 0]);
    b.pole(s * 0.088, 0.038, -0.499, 0.032, 0.022, 0x155372, [Math.PI / 2, 0, 0], metalCoat);
    led(s * 0.126, 0.088, -0.488, signature, 0.049, 0.012, 0.011);
  }
  for (const [z, r, h, col] of [
    [-0.448, 0.083, 0.043, gray],
    [-0.475, 0.078, 0.022, black],
    [-0.49, 0.068, 0.009, yellow],
    [-0.5, 0.061, 0.019, black],
  ])
    b.pole(0, -0.186, z, r, h, col, [Math.PI / 2, 0, 0]);
  b.shape(unitBall, lens, 0xffffff, 0, -0.186, -0.502, 0.052, 0.052, 0.018);
  b.ball(-0.023, -0.161, -0.519, 0.007, 0xabcde2, lightCoat);
  mergeShells(root, shells);
  b.flush();
  const seal = placard(root, friendly ? 'A-07' : 'R-02', 0, 0.161, 0.367, 0.138, 0.061, 0, '#252c30');
  seal.rotation.x = -Math.PI / 2 + 0.49;
  const model = friendly ? 1.02 : 0.82;
  root.scale.setScalar(model);
  return {
    root,
    rotors,
    update(t, spin = 1) {
      if (spin > 0.01) {
        for (const r of rotors) r.mesh.rotation.y = t * 41 * spin * r.dir;
      }
      const flicker = Math.pow(Math.max(0, Math.cos(t * 4.65)), 18);
      for (const s of nav) s.material.opacity = 0.42 + 0.47 * flicker;
    },
  };
}
