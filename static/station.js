'use strict';

const PORT = {
  ivory: 0xc0c6c2,
  steel: 0x74818a,
  iron: 0x46505a,
  shadow: 0x202933,
  zinc: 0x9eabb2,
  rubber: 0x131b22,
  orange: 0xd86730,
  yellow: 0xf1ac38,
  glass: 0x263d49,
  red: 0xff5736,
  warm: 0xffce7c,
  white: 0xe4f7ff,
};
function deckPrint() {
  return canvasMap(
    2048,
    2048,
    (ctx) => {
      const rng = randomStream(170);
      ctx.translate(1024, 1024);
      ctx.scale(32, 32);
      const white = '#d3d3c3',
        amber = '#f7a52d',
        ink = '#172129';
      function line(x, z, a, b, w = 0.08, col = white, dash = []) {
        ctx.beginPath();
        ctx.moveTo(x, z);
        ctx.lineTo(a, b);
        ctx.setLineDash(dash);
        ctx.strokeStyle = col;
        ctx.lineWidth = w;
        ctx.stroke();
        ctx.setLineDash([]);
      }
      function box(x, z, w, d, color = white) {
        ctx.fillStyle = color;
        ctx.fillRect(x, z, w, d);
      }
      function letter(txt, x, z, h, color = white) {
        ctx.fillStyle = color;
        ctx.font = '900 ' + h * 30 + 'px Arial';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.save();
        ctx.translate(x, z);
        ctx.scale(1 / 30, 1 / 30);
        ctx.fillText(txt, 0, 0);
        ctx.restore();
      }
      for (let i = -32; i < 32; i += 4) {
        for (let k = -32; k < 32; k += 4) {
          box(i, k, 4, 4, rng() < 0.45 ? 'rgba(142,172,177,.075)' : 'rgba(2,10,18,.14)');
          if (rng() < 0.21) box(i + 0.05, k + 0.05, 3.9, 3.9, 'rgba(0,10,19,.09)');
        }
        for (let axis = 0; axis < 2; axis++) {
          line(i, -32, i, 32, 0.033, 'rgba(14,17,19,.9)');
          line(i - 0.052, -32, i - 0.052, 32, 0.03, 'rgba(155,166,168,.39)');
          for (let j = -31.8; j < 32; j += 2) box(i + 0.13, j, 0.075, 0.075, ink);
          ctx.rotate(Math.PI / 2);
        }
        ctx.rotate(Math.PI);
      }
      // Recessed service tracks along both landing lanes.
      for (const side of [-1, 1]) {
        const q = side * 15;
        box(q - 1.6, -32, 3.2, 64, 'rgba(0,12,18,.48)');
        for (let i = 0; i < 2; i++) {
          for (const offset of [-0.54, -0.41, 0.41, 0.54])
            line(q + i * side * 5.2 + offset, -32, q + i * side * 5.2 + offset, 32, 0.06, ink);
        }
        for (const offset of [-1.6, 1.6]) line(q + offset, -32, q + offset, 32, 0.09, white);
        line(q, -32, q, 32, 0.05, amber, [0.52, 0.35]);
        for (let i = -32; i < 32; i += 0.26) line(q - 0.39, i, q + 0.39, i, 0.05, 'rgba(0,8,14,.53)');
        for (let z = -26; z < 30; z += 8) {
          letter('T' + String((z + 34) / 8).padStart(2, '0'), q + 2.3 * side, z, 0.71, amber);
          for (let i = 0; i < 4; i++) box(q + 2.1 * side - 0.08, z + 0.6 + i * 0.15, 0.18, 0.07);
        }
        line(side * 8, -31, side * 8, 31, 0.09, amber);
        line(side * 7.75, -31, side * 7.75, 31, 0.06, amber);
        line(side * 22, -31, side * 22, 31, 0.12, white, [1, 0.5]);
      }
      for (let s = 0; s < 4; s++) {
        box(-32, -31.6, 64, 0.76, ink);
        for (let i = -32; i < 32; i += 0.9) line(i, -31.54, i + 0.51, -30.9, 0.23, amber);
        line(-30, -30.58, 30, -30.58, 0.12, white);
        ctx.rotate(Math.PI / 2);
      }
      function helipad(x, z, id) {
        ctx.save();
        ctx.translate(x, z);
        ctx.beginPath();
        ctx.arc(0, 0, 5.48, 0, TAU);
        ctx.fillStyle = 'rgba(4,16,21,.58)';
        ctx.fill();
        for (const [r, w, c] of [
          [5.45, 0.14, white],
          [4.85, 0.055, white],
          [3.19, 0.27, amber],
        ]) {
          ctx.beginPath();
          ctx.arc(0, 0, r, 0, TAU);
          ctx.strokeStyle = c;
          ctx.lineWidth = w;
          ctx.stroke();
        }
        for (let i = 0; i < 32; i++) {
          box(-0.055, 4.96, 0.11, 0.35, i % 4 ? white : amber);
          ctx.rotate(TAU / 32);
        }
        letter('H', 0, 0.28, 4.8);
        letter(id, 0, 4.05, 1.05);
        letter('AERO', 0, -4, 0.64, amber);
        for (const x of [-5.27, 5.27])
          for (const z of [-5.27, 5.27]) {
            line(x, z, x, z * 0.68, 0.17);
            line(x, z, x * 0.68, z, 0.17);
          }
        ctx.restore();
      }
      helipad(0, 14, '07');
      helipad(0, -16, '08');
      for (let i = -30; i < 31; i += 1.35)
        if (Math.abs(i - 14) > 6 && Math.abs(i + 16) > 6) box(-0.075, i, 0.15, 0.78, white);
      for (const z of [-26, 24]) {
        for (let i = -6; i <= 6; i++) box(i - 0.23, z, 0.46, 2.8);
        letter(z < 0 ? 'N' : 'S', 0, z - 1.85, 1.36);
      }
      for (let i = 0; i < 4700; i++) {
        const x = rng() * 64 - 32,
          z = rng() * 64 - 32;
        line(x, z, x + 0.04 * rng(), z + 0.08 + rng() ** 6 * 1.4, 0.016 + rng() * 0.04, 'rgba(11,22,28,.34)');
      }
      // Bevel shadows and tyre scuffs stay put across lighting changes.
      for (let i = 0; i < 44; i++) {
        const x = (i % 2 ? -1 : 1) * (13 + rng() * 6),
          z = rng() * 55 - 27;
        for (let j = 0; j < 12; j++)
          line(
            x + j * 0.013,
            z + rng() * 0.6,
            x + j * 0.013 + 0.04,
            z + 3 + rng() * 2,
            0.012,
            'rgba(8,12,18,.35)'
          );
      }
    },
    false
  );
}
const lightPoles = [
  [-18, 23],
  [19, 16],
  [-19, -16],
  [18, -25],
  [-27, 5],
  [27, -5],
];
// Prebaked pools from the floodlights give the dark apron depth without a separate point light per fixture.
function apronLights() {
  return canvasMap(
    1024,
    1024,
    (ctx) => {
      ctx.translate(512, 512);
      ctx.scale(16, 16);
      ctx.fillStyle = '#000';
      ctx.fillRect(-32, -32, 64, 64);
      ctx.globalCompositeOperation = 'lighter';
      function light(x, z, width, depth, color, level) {
        ctx.save();
        ctx.translate(x, z);
        ctx.scale(width, depth);
        const g = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
        for (const [at, v] of [
          [0, 1],
          [0.23, 0.69],
          [0.58, 0.168],
          [1, 0],
        ])
          g.addColorStop(at, 'rgba(' + color + ',' + level * v + ')');
        ctx.fillStyle = g;
        ctx.fillRect(-1, -1, 2, 2);
        ctx.restore();
      }
      for (const [x, z] of lightPoles) light(x * 0.81, z * 0.92, 8.5, 10, '153,199,253', 0.76);
      for (const s of [-1, 1]) {
        for (let i = 0; i < 6; i++) light(s * 7.88, -18 + i * 7, 1.27, 1.27, '255,151,56', 0.91);
        for (let i = 0; i < 8; i++) {
          light(-31 + i * 8, s * 30.3, 1.36, 1.37, '255,158,47', 0.71);
          light(s * 22, -31 + i * 8, 1.24, 1.18, '77,193,255', 0.85);
        }
      }
      for (const z of [14, -16]) {
        for (let i = 0; i < 8; i++)
          light(
            Math.cos((i * TAU) / 8) * 5.47,
            z + Math.sin((i * TAU) / 8) * 5.47,
            1.1,
            1.1,
            '90,250,221',
            0.58
          );
      }
      for (const [x, z] of [
        [-25, 6],
        [-25, 20],
        [26, -5],
        [26, -19],
        [-25, -18],
        [25, 18],
      ]) {
        light(x, z, 6.2, 4.7, '255,132,38', 0.8);
      }
    },
    false
  );
}
async function buildDeck(scene, sky) {
  const [map, normal, rough] = await Promise.all(
    ['diff', 'nor_gl', 'rough'].map((name) => readTexture('concrete-' + name + '.webp', name === 'diff'))
  );
  map.repeat.set(9, 9);
  map.anisotropy = 8;
  wearTexture.value = rough;
  const coat = coating(0xc3d3de, 0.72, 0.19, {
    map,
    normalMap: normal,
    normalScale: new THREE.Vector2(0.68, 0.68),
    roughnessMap: rough,
  });
  const paint = deckPrint(),
    pools = apronLights();
  coat.onBeforeCompile = (shader) => {
    shader.uniforms.deck = { value: paint };
    shader.uniforms.apronMap = { value: pools };
    shader.uniforms.atNight = sky.uNight;
    shader.uniforms.atDusk = sky.uDusk;
    shader.fragmentShader =
      'uniform sampler2D deck,apronMap; uniform float atNight,atDusk;\n' +
      shader.fragmentShader
        .replace(
          '#include <map_fragment>',
          `
        #include <map_fragment>
        vec4 markings=texture2D(deck,vUv/9.);
        float wear=texture2D(roughnessMap,vUv*1.23).g;
        float wet=smoothstep(.44,.68,texture2D(roughnessMap,vUv*.29).r+.16*(wear-.5));
        diffuseColor.rgb*=.79+.39*wet;
        vec3 dye=pow(markings.rgb,vec3(2.2));
        diffuseColor.rgb=mix(diffuseColor.rgb,dye,markings.a*clamp(.62+.36*wear,.54,.94));
      `
        )
        .replace(
          '#include <emissivemap_fragment>',
          `
        #include <emissivemap_fragment>
        vec3 lightMask=texture2D(apronMap,vUv/9.).rgb;
        totalEmissiveRadiance+=lightMask*(.076+diffuseColor.rgb*.56)*(.93*atNight+.21*atDusk)*(.95+wear*.11);
      `
        )
        .replace(
          '#include <roughnessmap_fragment>',
          `
        #include <roughnessmap_fragment>
        roughnessFactor=.245+.28*wet+.46*roughnessFactor+.09*markings.a;
      `
        );
  };
  const deck = mesh(scene, new THREE.PlaneGeometry(64, 64), coat, 0, 0, 0, false);
  deck.rotation.x = -Math.PI / 2;
  deck.receiveShadow = true;
}
function buildHarbor(scene, lights, rotating) {
  const b = new Parts(scene),
    far = new Parts(scene, false),
    c = PORT,
    rng = randomStream(344);
  const lamp = (x, y, z, col = 0xffc979, sz = 0.58) => {
    b.box(x, y, z, 0.14, 0.085, 0.14, col, null, lightCoat);
    lights.push(glow(scene, x, y + 0.07, z, col, sz, 0.66));
  };
  function warehouse(x, z, w, h, d, index) {
    b.shade(x, z, w * 2.1, d * 2.3);
    b.box(x, h * 0.5, z, w, h, d, c.steel);
    b.box(x, h, z, w + 0.26, 0.2, d + 0.3, c.shadow);
    b.box(x, h - 0.3, z, w + 0.3, 0.17, d + 0.28, c.ivory);
    for (let i = -w / 2 + 0.1; i < w / 2; i += 0.52) b.box(x + i, h * 0.52, z, 0.082, h, 0.12 + d, c.iron);
    for (const side of [-1, 1]) {
      const face = z + (d / 2 + 0.17) * side;
      b.box(x, h * 0.38, face, w * 0.65, h * 0.76, 0.24, c.shadow);
      for (let i = 0.1; i < h * 0.74; i += 0.25)
        b.box(x, i, face + 0.135 * side, w * 0.64, 0.214, 0.04, c.iron);
      b.box(x, h * 0.82, face, w * 0.8, 0.27, 0.19, c.glass);
      for (const s of [-1, 1]) {
        b.box(x + s * w * 0.342, h * 0.4, face, 0.16, h * 0.8, 0.34, c.orange);
        b.box(x + s * w * 0.33, h * 0.76, face + side * 0.28, 0.34, 0.062, 0.26, c.warm, null, lightCoat);
      }
      if (side === 1)
        placard(scene, '0' + index, x - w * 0.411, h * 0.62, face + 0.025, w * 0.155, h * 0.26, 0);
    }
    for (const side of [-1, 1]) {
      const face = x + (w / 2 + 0.1) * side;
      for (let k = -d * 0.45; k < d * 0.45; k += 0.75)
        b.box(face, h * 0.63, z + k, 0.12, h * 0.72, 0.08, c.zinc);
      for (let k = -d * 0.38; k < d * 0.4; k += 1.5)
        b.box(
          face + side * 0.09,
          h * 0.71,
          z + k,
          0.15,
          0.48,
          1.33,
          rng() > 0.61 ? c.warm : c.glass,
          null,
          rng() > 0.7 ? lightCoat : commonCoat
        );
      b.box(face, h - 0.6, z, 0.55, 0.16, d + 0.16, c.iron);
      b.box(x + w * 0.33 * side, h + 0.32, z, 1.7, 0.56, 2.06, c.iron);
      b.pole(x + w * 0.33 * side, h + 0.62, z, 0.62, 0.09, c.rubber);
      for (let i = -3; i <= 3; i++)
        b.box(x + w * 0.33 * side + 0.13 * i, h + 0.67, z, 0.04, 0.04, 0.89, c.steel);
    }
    for (let dz = -d * 0.43; dz <= d * 0.43; dz += 0.96)
      b.box(x, h + 0.16, z + dz, w + 0.05, 0.08, 0.095, c.steel);
  }
  function container(x, y, z, tint) {
    if (!y) b.shade(x, z, 5, 11);
    const h = 2.26,
      d = 5.74;
    b.box(x, y + h * 0.5, z, 2.28, h, d, tint);
    for (const s of [-1, 1]) {
      for (let i = 0; i < 16; i++) b.box(x + s * 1.154, y + 1.14, z - 2.68 + i * 0.356, 0.065, 2, 0.13, tint);
      for (const dir of [-1, 1]) {
        b.box(x + dir * 1.13, y + 1.13, z + s * 2.85, 0.105, 2.28, 0.101, c.iron);
        b.pole(x + dir * 0.64, y + 1.13, z + s * 2.92, 0.026, 2.07, c.zinc);
        b.box(x + dir * 0.64, y + 1.05, z + s * 2.94, 0.23, 0.05, 0.07, c.zinc);
      }
      b.box(x - 0.48, y + 1.64, z + s * 2.89, 0.46, 0.23, 0.02, c.ivory);
      b.box(x + 1.13 * s, y + 2.19, z, 0.11, 0.14, d, c.shadow);
    }
    for (let j = 0; j < 7; j++) b.box(x - 0.87 + j * 0.29, y + 2.26, z, 0.14, 0.03, 5.36, tint);
  }
  // Steel caisson and bolted waterline bumpers.
  b.box(0, -1.66, 0, 63.9, 3.2, 63.9, c.iron);
  b.box(0, -0.24, 0, 64, 0.456, 64, c.steel);
  for (const side of [-1, 1]) {
    for (let i = -31; i <= 31; i += 2) {
      for (const [x, z] of [
        [i, 31.88 * side],
        [31.88 * side, i],
      ]) {
        b.pole(x, -1, z, 0.23, 1.97, c.rubber);
        if (i % 4 === -1 || i % 4 === 3) b.pole(x, 0.18, z, 0.085, 0.44, c.yellow);
      }
      if ((i + 31) % 8 === 0) {
        lamp(i, 0.082, side * 30.3, 0xfbb758, 0.62);
        lamp(side * 22, 0.082, i, 0x9ae6ff, 0.55);
      }
    }
    for (const z of [-24, 24]) {
      b.box(side * 30.7, 0.47, z, 0.12, 0.08, 12, c.steel);
      b.box(side * 30.7, 0.93, z, 0.105, 0.07, 12, c.yellow);
      for (let k = -6; k <= 6; k += 2) b.pole(side * 30.7, 0.51, z + k, 0.038, 1, c.zinc);
    }
    for (let k = 0; k < 6; k++) lamp(side * 7.88, 0.08, -18 + k * 7, 0xffdd95, 0.53);
  }
  warehouse(-25.2, 13, 10, 5.7, 12, 1);
  warehouse(26.3, -12, 9, 4.1, 12, 2);
  warehouse(-25, -24, 10.6, 4.3, 10, 3);
  warehouse(25, 24, 10, 6, 11, 4);
  const colors = [0x923e25, 0x9c5b32, 0x385569, 0x645e4d, 0x384349, 0xa14826, 0xb2af9d];
  for (const [x, z] of [
    [-24, -9],
    [24, 4],
    [22, -24],
    [-25, 24],
    [-27, 0],
  ]) {
    for (let i = 0; i < 3; i++) {
      const xx = x + (i - 1) * 2.51;
      container(xx, 0, z, colors[Math.floor(rng() * 7)]);
      if (rng() < 0.43) container(xx, 2.28, z, colors[Math.floor(rng() * 7)]);
    }
  }
  for (const z of [14, -16])
    for (let i = 0; i < 8; i++) {
      const x = Math.cos((i * TAU) / 8) * 5.47,
        q = z + Math.sin((i * TAU) / 8) * 5.47;
      b.pole(x, 0.026, q, 0.113, 0.049, c.shadow);
      b.pole(x, 0.058, q, 0.062, 0.021, 0x9cfff0, null, lightCoat);
    }
  for (const [x, z] of lightPoles) {
    const h = 6 + rng() * 3;
    b.pole(x, h * 0.5, z, 0.082, h, c.iron);
    b.pole(x, 0.46, z, 0.2, 0.91, c.steel);
    b.box(x, h, z, 1.61, 0.18, 0.18, c.shadow);
    for (const s of [-1, 1]) {
      b.box(x + s * 0.48, h + 0.2, z, 0.65, 0.39, 0.2, c.iron);
      b.box(x + s * 0.48, h + 0.16, z, 0.58, 0.155, 0.242, c.white, null, lightCoat);
    }
    lights.push(glow(scene, x, h + 0.17, z + 0.14, c.white, 2, 0.34));
  }
  // A service viaduct, with actual expansion joints, piers, crash barriers and streetlights.
  for (let i = 0; i < 12; i++) {
    const x = -39 - i * 14,
      z = -3.6;
    far.box(x, -0.42, z, 14, 0.78, 6.4, c.iron);
    far.box(x, -0.9, z, 1.15, 2.6, 5.77, c.steel);
    for (const s of [-1, 1]) {
      far.box(x, 0.28, z + 3.1 * s, 14, 0.65, 0.17, c.zinc);
      far.box(x, 0.02, z + 2.65 * s, 14, 0.04, 0.09, c.ivory);
    }
    for (let k = -6; k <= 5; k += 3) far.box(x + k, 0.015, z, 1.68, 0.055, 0.116, c.ivory);
    far.pole(x, 2.74, z - 3, 0.046, 5.8, c.steel);
    far.box(x, 5.6, z - 2.53, 0.12, 0.11, 1.23, c.warm, null, lightCoat);
  }
  buildOffshore(far, scene, rotating, rng);
  b.flush();
  far.flush();
}

function buildOffshore(b, scene, rotating, rng) {
  const c = PORT;
  // Working port out beyond the flight volume.
  function crane(x, z, h, side) {
    const color = 0xb45c38;
    b.box(x, h * 0.81, z, 4.1, 3.6, 4.6, c.iron);
    b.box(x, h * 0.92, z, 3.4, 1.9, 3.5, c.ivory);
    b.box(x, h * 0.94, z, 3.55, 0.78, 3.65, c.glass);
    for (const s of [-1, 1]) {
      for (const k of [-1, 1]) {
        b.beam(
          [x + s * 4.3, 0, z + 3.8 * k],
          [x + s * 1.4, h * 0.81, z + 1.4 * k],
          0.66,
          color,
          commonCoat,
          true
        );
        b.beam([x - s * 4, 0.8, z + 3.8 * k], [x + s * 1.4, h * 0.75, z + 1.53 * k], 0.21, c.iron);
      }
      b.beam([x - 3 * side, h, z + s * 1.14], [x - side * 1.8, h * 1.36, z + s * 0.55], 0.26, color);
      b.beam([x + 2 * side, h, z + s * 1.14], [x - side * 1.8, h * 1.36, z + s * 0.55], 0.26, color);
      b.beam([x - side * 1.8, h * 1.36, z + s * 0.55], [x + side * 18, h + 0.7, z + s * 0.87], 0.06, c.iron);
      b.beam([x - side * 1.8, h * 1.36, z + s * 0.55], [x - side * 7, h + 0.7, z + s * 0.87], 0.07, c.iron);
      b.beam([x + 11 * side, h, z + s * 0.79], [x + 11 * side, h * 0.54, z + s * 0.79], 0.046, c.rubber);
    }
    b.box(x + 11 * side, h * 0.54, z, 2, 0.46, 3.7, c.yellow);
    b.box(x - 6 * side, h - 1, z, 4.6, 2.9, 3.1, color);
    for (const y of [h, h + 1.26]) b.box(x + 6 * side, y, z, 28, 0.26, 2.5, color);
    for (let n = 0; n < 19; n++) {
      const sx = x + side * (n * 1.45 - 7.8);
      for (const k of [-1, 1])
        b.beam(
          [sx, h + (n % 2) * 1.26, z + k * 1.12],
          [sx + side * 1.45, h + ((n + 1) % 2) * 1.26, z + k * 1.12],
          0.104,
          color
        );
    }
    b.ball(x - 1.8 * side, h * 1.36, z, 0.16, c.red, lightCoat);
  }
  for (const [x, z, s] of cargoSites) {
    b.box(x, -1, z, 58, 3.25, 32, c.iron);
    for (let n = 0; n < 18; n++) b.pole(x - 27 + n * 3.2, -1, z + 16, 0.35, 3.4, c.shadow);
    for (let i = 0; i < 60; i++) {
      const px = x + Math.floor(i / 6) * 4.4 - 22,
        pz = z + (i % 6) * 4.32 - 10;
      const height = 1.7 + 3.4 * rng();
      b.box(px, 0.62 + height * 0.5, pz, 4.18, height, 3.8, [0x616868, 0x9a6c55, 0x394d5c, 0x788384][i % 4]);
    }
    crane(x + s * 16, z + 8, 18.4, s);
    crane(x - s * 7, z - 9, 24.6, s);
  }
  for (const [x, z] of townSites) {
    b.box(x, -0.78, z, 73, 3, 43, c.iron);
    for (const side of [-1, 1]) {
      b.box(x, 0.7, z + side * 21.35, 73, 0.56, 0.54, c.zinc);
      b.box(x + side * 36.36, 0.7, z, 0.54, 0.56, 43, c.zinc);
      for (let i = -6; i <= 6; i++) {
        b.pole(x + i * 5.5, -0.56, z + side * 21.42, 0.39, 2.97, c.shadow);
        b.box(x + i * 5.5, 1.16, z + side * 21.42, 0.73, 0.29, 0.29, c.warm, null, lightCoat);
      }
      for (let i = -3; i <= 3; i++) b.pole(x + side * 36.43, -0.61, z + i * 5.8, 0.38, 3.06, c.shadow);
    }
    for (let i = 0; i < 31; i++) {
      const px = x + (rng() - 0.5) * 68,
        pz = z + (rng() - 0.5) * 36;
      const h = 2 + Math.pow(rng(), 2) * 16;
      const w = 4 + rng() * 5,
        d = 4 + rng() * 5;
      b.box(px, h * 0.5, pz, w, h, d, rng() > 0.5 ? c.zinc : c.steel);
      b.box(px, h, pz, w + 0.24, 0.33, d + 0.22, c.iron);
      b.box(px + 0.41, h + 0.44, pz - 0.18, w * 0.59, 0.68, d * 0.63, c.steel);
      if (rng() > 0.68) b.pole(px, h * 0.6, pz, 0.49, h * 1.54, c.ivory);
      for (let j = 2; j < h; j += 2) {
        const lit = rng() > 0.79;
        b.box(px, j, pz, w + 0.12, 0.61, d + 0.127, lit ? c.warm : c.glass, null, lit ? lightCoat : commonCoat);
        for (const s of [-1, 1]) {
          b.box(px + w * 0.33 * s, j, pz, 0.27, 1, d + 0.19, c.zinc);
          b.box(px, j, pz + d * 0.27 * s, w + 0.22, 1, 0.19, c.steel);
        }
      }
    }
  }
  for (const [x, z, h] of turbineSites) {
    const radius = h * 0.37;
    b.pole(x, h * 0.5 - 1, z, 0.434, h + 2, c.ivory);
    b.pole(x, 0.15, z, 0.84, 4.42, c.yellow);
    b.pole(x, -1.72, z, 0.86, 0.62, c.rubber);
    b.pole(x, 2.26, z, 1.37, 0.23, c.iron);
    b.pole(x, 2.47, z, 0.55, 0.31, c.ivory);
    for (let i = 0; i < 8; i++) {
      const a = (TAU * i) / 8;
      const pt = (t) => [x + Math.cos(t) * 1.23, 3.01, z + Math.sin(t) * 1.23];
      b.beam(pt(a), pt(a + TAU / 8), 0.042, c.yellow);
      b.pole(pt(a)[0], 2.61, pt(a)[2], 0.049, 0.83, c.yellow);
    }
    b.box(x, h, z, 0.95, 0.94, 2.7, c.ivory);
    b.ball(x, h + 0.54, z, 0.125, c.red, lightCoat);
    const rotor = new THREE.Group();
    scene.add(rotor);
    rotor.position.set(x, h, z + 1.58);
    const blade = new THREE.Shape();
    blade.moveTo(-0.13, 0);
    blade.lineTo(-0.31, 1.6);
    blade.lineTo(-0.1, radius * 0.8);
    blade.lineTo(0.05, radius);
    blade.lineTo(0.2, radius * 0.86);
    blade.lineTo(0.42, 1.44);
    blade.lineTo(0.17, 0);
    blade.closePath();
    const geo = new THREE.ShapeGeometry(blade);
    const coat = coating(c.ivory, 0.71, 0.14, { side: THREE.DoubleSide });
    for (let n = 0; n < 3; n++) mesh(rotor, geo, coat, 0, 0, 0, false).rotation.z = (n * TAU) / 3;
    b.ball(x, h, z + 1.64, 0.56, c.ivory);
    rotating.push({ object: rotor, axis: 'z', rate: 0.42 + rng() * 0.53, phase: rng() * TAU });
  }
}

function towerPaint() {
  const tex = canvasMap(512, 1024, (ctx, w, h) => {
    const rng = randomStream(32);
    ctx.fillStyle = '#687885';
    ctx.fillRect(0, 0, w, h);
    for (let row = 0; row < 4; row++)
      for (let j = 0; j < 4; j++) {
        const x = j * 128,
          y = row * 256;
        ctx.fillStyle = ['#b9c2c4', '#dee0d9', '#d0d6d6', '#aebdc3'][Math.floor(rng() * 4)];
        ctx.fillRect(x + 2, y + 2, 124, 252);
        ctx.fillStyle = '#515b65';
        for (const xx of [x + 6, x + 121]) for (const yy of [y + 6, y + 249]) ctx.fillRect(xx, yy, 3, 3);
        for (let i = 0; i < 210; i++) {
          ctx.fillStyle = 'rgba(18,28,39,' + rng() * 0.055 + ')';
          ctx.fillRect(x + 3 + rng() * 121, y + 2, rng() * 4, 253 * rng());
        }
      }
  });
  return weathered(coating(0x818b8c, 0.44, 0.42, { map: tex }), 0.23, 1.21);
}
function unitMark(index, accent) {
  const map = canvasMap(512, 512, (ctx, w, h) => {
    ctx.fillStyle = accent;
    ctx.fillRect(37, 70, 103, 12);
    ctx.fillRect(37, 424, 438, 7);
    ctx.fillStyle = '#e3e4db';
    ctx.fillRect(159, 70, 316, 2);
    ctx.font = '900 314px "Arial Narrow", Arial, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(String(index + 1).padStart(2, '0'), 254, 339, 407);
    ctx.font = '700 34px Arial';
    ctx.fillText(['COMMS', 'POWER', 'CONTROL'][index % 3], 254, 393);
    const rng = randomStream(34 + index);
    ctx.globalCompositeOperation = 'destination-out';
    for (let i = 0; i < 3500; i++) ctx.fillRect(512 * rng(), 512 * rng(), 1.6 * rng(), rng() * 4);
  });
  return coating(0xffffff, 0.56, 0.15, { map, transparent: true, depthWrite: false });
}
function buildObstacles(group, obstacles, lights) {
  const c = PORT,
    b = new Parts(group);
  const panel = towerPaint();
  const glazing = coating(0x294252, 0.19, 0.75);
  obstacles.forEach(([x, y, r, h], index) => {
    const z = -y,
      w = r * 1.46,
      n = w / 2;
    const accent = [0xdd7233, 0xf3b13b, 0x7fadb8][index % 3];
    const decal = unitMark(index, '#' + accent.toString(16));
    b.shade(x, z, w * 3.7, w * 3.7);
    b.box(x, h * 0.5, z, w, h, w, c.iron);
    b.box(x, 0.36, z, w + 0.25, 0.72, w + 0.25, c.shadow);
    b.box(
      x,
      h * 0.57,
      z,
      w + 0.025,
      h * 0.84,
      w + 0.025,
      [0xffffff, 0xe5edf7, 0xb8c6d1][index % 3],
      null,
      panel
    );
    for (const s of [-1, 1]) {
      for (const dir of [-1, 1]) {
        const xx = x + n * s,
          zz = z + n * dir;
        b.box(xx, h * 0.5, zz, 0.17, h + 0.07, 0.17, c.iron);
        b.box(xx, h * 0.52, zz, 0.19, h * 0.6, 0.19, c.steel);
        b.pole(xx, h * 0.86, zz, 0.103, 0.52, c.yellow);
        for (const yy of [0.63, 2.29, h - 1.62, h - 0.31]) b.box(xx, yy, zz, 0.24, 0.16, 0.24, c.shadow);
      }
      for (const [a, d] of [
        [s, 0],
        [0, s],
      ]) {
        const front = (offset, Y, deep, width, height, depth, color, mat = commonCoat) => {
          b.box(
            x + a * (n + deep) + d * offset,
            Y,
            z + d * (n + deep) - a * offset,
            a ? depth : width,
            height,
            a ? width : depth,
            color,
            null,
            mat
          );
        };
        front(0, 1.61, 0.046, w - 0.29, 1.7, 0.14, c.shadow);
        for (let j = 0; j < 14; j++)
          front(0, 0.82 + j * 0.097, 0.124, w - 0.47, 0.045, 0.074, c.iron, metalCoat);
        front(-n * 0.7, h * 0.47, 0.09, 0.36, h * 0.58, 0.14, c.iron);
        front(-n * 0.7, h * 0.54, 0.18, 0.117, h * 0.33, 0.04, accent);
        front(-n * 0.7, h * 0.341, 0.18, 0.117, 0.21, 0.04, accent);
        front(-n * 0.7, h * 0.31, 0.18, 0.117, 0.29, 0.04, accent);
        // Cable conduits and stand-offs down one side of each service bay.
        for (const t of [0.63, 0.738]) {
          front(n * t, h * 0.442, 0.099, 0.066, h * 0.447, 0.09, t > 0.7 ? c.steel : c.shadow, metalCoat);
        }
        for (let j = 0; j < 6; j++) front(n * 0.68, h * 0.24 + j * 1.06, 0.153, 0.247, 0.06, 0.064, c.zinc);
        const variant = (index + (a ? 1 : 0) + (a + d < 0 ? 1 : 0)) % 3;
        if (variant === 0) {
          front(0, h * 0.415, 0.055, w * 0.447, 2.93, 0.128, c.shadow);
          for (let j = 0; j < 15; j++)
            front(0, h * 0.415 - 1.25 + j * 0.177, 0.157, w * 0.396, 0.085, 0.081, c.steel, metalCoat);
          for (const t of [-1, 1]) front(w * 0.215 * t, h * 0.415, 0.154, 0.064, 2.91, 0.162, c.iron);
          front(0, h * 0.415 + 1.489, 0.129, w * 0.49, 0.07, 0.284, c.zinc);
        } else if (variant === 1) {
          // External hydraulic pipes in three saddles.
          front(0, h * 0.377, 0.056, w * 0.46, h * 0.284, 0.126, c.shadow);
          for (let j = -1; j < 2; j++) {
            b.pole(
              x + a * (n + 0.17) + d * j * 0.349,
              h * 0.379,
              z + d * (n + 0.17) - a * j * 0.349,
              j === 0 ? 0.129 : 0.098,
              h * 0.276,
              j === 0 ? c.steel : c.iron
            );
            for (const y0 of [0.264, 0.291, 0.429, 0.491]) {
              b.pole(
                x + a * (n + 0.17) + d * j * 0.349,
                h * y0,
                z + d * (n + 0.17) - a * j * 0.349,
                j === 0 ? 0.144 : 0.117,
                0.108,
                y0 === 0.291 || y0 === 0.491 ? accent : c.zinc
              );
            }
          }
          for (const yy of [0.247, 0.387, 0.513]) front(0, h * yy, 0.236, w * 0.475, 0.16, 0.15, c.iron);
        } else {
          // Access panel, recessed hinges and a run of ladder rungs.
          front(0, h * 0.399, 0.059, w * 0.47, 3.42, 0.127, c.shadow);
          front(-0.23, h * 0.399, 0.158, w * 0.226, 3.14, 0.095, c.steel, metalCoat);
          front(-0.23, h * 0.449, 0.219, 0.4, 0.182, 0.032, accent);
          for (let j = 0; j < 7; j++) front(-0.23, h * 0.313 + j * 0.085, 0.218, 0.43, 0.044, 0.04, c.shadow);
          for (const t of [0.16, 0.548]) front(t, h * 0.386, 0.202, 0.051, 4.05, 0.057, c.zinc);
          for (let j = 0; j < 13; j++)
            front(0.35, h * 0.248 + j * 0.31, 0.226, 0.436, 0.041, 0.061, c.steel, metalCoat);
        }
        front(0, h * 0.694, 0.093, w * 0.39, 0.06, 0.18, c.shadow);
        front(0, h * 0.69, 0.149, w * 0.297, 0.039, 0.086, c.warm, lightCoat);
        front(0.012, 2.508, 0.137, w - 0.237, 0.13, 0.171, c.iron);
        for (const t of [-1, 1]) front(t * w * 0.38, 2.495, 0.235, 0.247, 0.068, 0.038, c.warm, lightCoat);
        front(0, h * 0.77, 0.052, w - 0.16, 1.47, 0.145, 0xffffff, glazing);
        for (let j = -2; j <= 2; j++) front(j * w * 0.177, h * 0.77, 0.16, 0.052, 1.48, 0.07, c.iron);
        front(0.23, h * 0.727, 0.158, w * 0.51, 0.049, 0.065, c.warm, lightCoat);
        front(0, h - 1.15, 0.069, w - 0.18, 1.31, 0.16, c.shadow);
        for (let j = -4; j <= 4; j++) front(j * w * 0.1, h - 1.15, 0.18, 0.14, 1.22, 0.11, c.steel);
        const id = mesh(group, quad, decal, x + a * (n + 0.048), h * 0.608, z + d * (n + 0.048), false);
        id.rotation.y = Math.atan2(a, d);
        id.scale.set(w * 0.52, 1.83, 1);
        for (const yy of [h + 0.38, h + 0.62])
          front(0, yy, 0.003, w - 0.12, 0.036, 0.04, yy > h + 0.46 ? accent : c.steel);
        for (const t of [-0.45, 0, 0.45]) front(w * t, h + 0.315, 0.003, 0.038, 0.632, 0.042, c.iron);
        front(0, h * 0.834, 0.148, w - 0.21, 0.105, 0.23, accent);
      }
    }
    for (const yy of [2.65, h * 0.71, h * 0.83, h - 0.33, h - 0.02]) {
      b.box(x, yy, z, w + 0.34, 0.136, w + 0.34, c.iron);
      b.box(x, yy + 0.09, z, w + 0.27, 0.054, w + 0.27, yy === h * 0.83 ? accent : c.zinc);
    }
    b.box(x, h + 0.33, z, w * 0.58, 0.6, w * 0.67, c.iron);
    b.box(x, h + 0.64, z, w * 0.64, 0.095, w * 0.74, c.zinc);
    for (let j = -3; j <= 3; j++) b.box(x + j * 0.154, h + 0.69, z, 0.07, 0.06, 1.2, c.shadow);
    if (index === 0) {
      // Relay aerials.
      b.pole(x + 0.38, h + 1.89, z - 0.27, 0.062, 2.58, c.zinc);
      for (const s of [-1, 1]) {
        b.box(x + 0.38 + s * 0.248, h + 2.22, z - 0.27, 0.127, 1.2, 0.178, c.ivory);
        b.box(x + 0.38, h + 2.15 + s * 0.36, z - 0.27, 0.578, 0.056, 0.065, c.iron);
      }
      b.pole(x + 0.38, h + 3.15, z - 0.27, 0.114, 0.164, c.red, null, lightCoat);
    } else if (index === 1) {
      for (const s of [-1, 1]) {
        b.pole(x + s * 0.51, h + 0.85, z + 0.28, 0.19, 0.35, c.iron);
        b.pole(x + s * 0.51, h + 1.04, z + 0.28, 0.23, 0.058, c.zinc);
        b.pole(x + s * 0.51, h + 1.1, z + 0.28, 0.17, 0.067, c.shadow);
      }
    } else {
      b.ball(x + 0.18, h + 0.91, z - 0.09, 0.467, c.ivory);
      b.pole(x + 0.18, h + 0.663, z - 0.09, 0.506, 0.132, c.iron);
    }
    b.pole(x - 0.42, h + 1.28, z, 0.052, 1.31, c.steel);
    b.pole(x - 0.42, h + 1.86, z, 0.026, 0.92, c.iron);
    b.pole(x - 0.42, h + 2.34, z, 0.075, 0.117, c.red, null, lightCoat);
    lights.push(glow(group, x - 0.42, h + 2.4, z, c.red, 1.28));
    // Low painted safety perimeter is concentric with the real obstacle.
    const rim = mesh(
      group,
      new THREE.RingGeometry(r + 0.14, r + 0.216, 64),
      unlit(0xf2a94b, { side: THREE.DoubleSide, transparent: true, opacity: 0.68 }),
      x,
      0.019,
      z,
      false
    );
    rim.rotation.x = -Math.PI / 2;
  });
  b.flush();
}
function buildGoals(group, goals, lights, rotating) {
  const b = new Parts(group),
    c = PORT;
  const cover = new THREE.IcosahedronGeometry(0.76, 2);
  const ceramic = coating(0xe4eceb, 0.53, 0.17, { flatShading: true });
  const wire = unlit(0x76838a, { wireframe: true, transparent: true, opacity: 0.17 });
  for (const [idx, coords] of goals.entries()) {
    const { x, y, z } = to3(coords);
    const deck = y - 1.06;
    b.shade(x, z, 7, 7);
    b.pole(x, 0.18, z, 1.41, 0.36, c.iron);
    b.pole(x, deck * 0.51, z, 0.27, deck, c.shadow);
    for (const s of [-1, 1])
      for (const d of [-1, 1]) {
        const pos = (t) => [x + s * (0.88 - t * 0.061), t, z + d * (0.88 - t * 0.061)];
        b.beam(pos(0.12), pos(deck), 0.075, c.ivory);
        b.pole(x + s * 0.86, 0.27, z + d * 0.86, 0.147, 0.53, c.orange);
        for (let j = 0; j < 4; j++) {
          const lo = 0.35 + (j * (deck - 0.35)) / 4,
            hi = 0.35 + ((j + 1) * (deck - 0.35)) / 4;
          const a = pos(lo),
            e = pos(hi);
          b.beam(a, [2 * x - e[0], hi, e[2]], 0.038, c.steel);
          b.beam(a, [a[0], lo, 2 * z - a[2]], 0.047, c.zinc);
          b.beam(a, [e[0], hi, 2 * z - e[2]], 0.032, c.steel);
        }
      }
    b.pole(x, deck - 0.12, z, 1.28, 0.21, c.iron);
    b.pole(x, deck, z, 1.32, 0.11, c.orange);
    b.pole(x, deck + 0.09, z, 1.26, 0.11, c.shadow);
    b.pole(x, deck + 0.256, z, 0.72, 0.26, c.ivory);
    for (let i = 0; i < 12; i++) {
      const a = (i * TAU) / 12,
        pt = (v) => [x + Math.cos(v) * 1.19, deck + 0.58, z + Math.sin(v) * 1.19];
      b.beam(pt(a), pt(a + TAU / 12), 0.022, c.zinc);
      b.pole(pt(a)[0], deck + 0.322, pt(a)[2], 0.022, 0.54, c.zinc);
    }
    mesh(group, cover, ceramic, x, y - 0.04, z);
    mesh(group, cover, wire, x, y - 0.04, z, false).scale.setScalar(1.003);
    const radar = new THREE.Group();
    radar.position.set(x, y + 0.94, z);
    group.add(radar);
    const part = new Parts(radar);
    part.pole(0, -0.14, 0, 0.065, 0.36, c.iron);
    part.box(0, 0.08, 0, 1.33, 0.18, 0.16, c.zinc);
    part.box(0, 0.08, 0, 1.38, 0.068, 0.183, c.white, null, lightCoat);
    part.flush();
    rotating.push({ object: radar, axis: 'y', rate: 1.4, phase: idx * 1.9 });
    for (const s of [-1, 1]) lights.push(glow(group, x + s * 1.23, deck + 0.04, z, c.warm, 0.78, 0.51));
  }
  b.flush();
}

function buildLaunchPad(group, pad, lights, rotating, padYaw) {
  if (!pad) return;
  const b = new Parts(group),
    c = PORT;
  const drone3 = to3(pad);
  // Shift the launch deck 1.55m BEHIND the drone so the drone sits right at the FRONT EDGE
  // of the elevated platform, giving the downward-tilted FPV camera a 100% unobstructed view!
  const yaw = typeof padYaw === 'number' ? padYaw : Math.PI / 2;
  const fwdX = Math.cos(yaw),
    fwdZ = -Math.sin(yaw);
  const x = drone3.x - fwdX * 1.55,
    y = drone3.y,
    z = drone3.z - fwdZ * 1.55;
  const deckY = Math.max(0.4, y - 0.24);
  // Concrete foundation + central equipment shaft + 4 steel truss legs
  b.shade(x, z, 9, 9);
  b.pole(x, 0.25, z, 2.8, 0.5, c.iron);
  b.pole(x, deckY * 0.5, z, 0.65, deckY, c.shadow);
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const lx = x + sx * 1.75,
        lz = z + sz * 1.75;
      b.beam([x + sx * 2.25, 0.3, z + sz * 2.25], [lx, deckY - 0.15, lz], 0.13, c.steel);
      b.pole(lx, deckY - 0.04, lz, 0.08, 0.16, c.zinc);
      lights.push(glow(group, lx, deckY + 0.08, lz, 0x4ef6e8, 0.75, 0.68));
    }
  }
  // Elevated launch deck
  b.pole(x, deckY - 0.14, z, 2.55, 0.28, c.iron);
  b.pole(x, deckY, z, 2.35, 0.08, c.steel);
  // Place 4.0m Wide-Baseline Passive Stereo Camera Pods on BOTH sides of the elevated sentry tower!
  const rightX = -fwdZ,
    rightZ = fwdX;
  for (const side of [-1, 1]) {
    const bx = x + rightX * side * 2.0 - fwdX * 0.4,
      bz = z + rightZ * side * 2.0 - fwdZ * 0.4;
    // Outrigger carbon/steel stereo crossbar arm
    b.beam([x - fwdX * 0.4, deckY - 0.05, z - fwdZ * 0.4], [bx, deckY + 0.55, bz], 0.075, c.steel);
    b.pole(bx, deckY + 0.72, bz, 0.06, 0.36, c.zinc);
    // Stereo optical camera housing + telephoto lens facing forward
    b.box(bx, deckY + 0.96, bz, 0.28, 0.22, 0.34, c.iron);
    b.pole(bx + fwdX * 0.22, deckY + 0.96, bz + fwdZ * 0.22, 0.095, 0.16, 0x155372, [Math.PI / 2, 0, -yaw + Math.PI / 2], metalCoat);
    lights.push(glow(group, bx, deckY + 1.15, bz, 0x52f7e2, 0.55, 0.75));
  }
  // Rear-mounted 360-deg sentry mast (behind the drone -> never enters FPV!)
  const mx = x - fwdX * 2.05,
    mz = z - fwdZ * 2.05;
  b.pole(mx, deckY + 0.85, mz, 0.09, 1.7, c.zinc);
  b.ball(mx, deckY + 1.82, mz, 0.24, c.ivory);
  const scanner = new THREE.Group();
  scanner.position.set(mx, deckY + 2.12, mz);
  group.add(scanner);
  const sp = new Parts(scanner);
  sp.box(0, 0, 0, 0.68, 0.11, 0.12, c.zinc);
  sp.box(0, 0, 0, 0.72, 0.04, 0.14, c.white, null, lightCoat);
  sp.flush();
  if (rotating) rotating.push({ object: scanner, axis: 'y', rate: 2.2, phase: 0.7 });
  lights.push(glow(group, mx, deckY + 2.28, mz, 0x52f7e2, 0.65, 0.75));
  // Glowing cyan/amber launch markings centered on deck
  const ring = mesh(
    group,
    new THREE.RingGeometry(1.75, 1.98, 48),
    unlit(0x52f7e2, { side: THREE.DoubleSide, transparent: true, opacity: 0.85 }),
    x,
    deckY + 0.055,
    z,
    false
  );
  ring.rotation.x = -Math.PI / 2;
  const inner = mesh(
    group,
    new THREE.RingGeometry(0.45, 0.58, 32),
    unlit(0xffbe42, { side: THREE.DoubleSide, transparent: true, opacity: 0.8 }),
    drone3.x,
    deckY + 0.058,
    drone3.z,
    false
  );
  inner.rotation.x = -Math.PI / 2;
  b.flush();
}

// Reuse the two layouts on scenario changes. Only wind, time of day and the rigs vary per episode.
async function createStation(scene, sky) {
  const steady = [],
    beacons = [],
    moving = [],
    layouts = new Map();
  let current = null;
  const bayRoot = new THREE.Group();
  bayRoot.scale.set(3.2, 2.0, 3.2);
  scene.add(bayRoot);
  buildHarbor(bayRoot, steady, moving);
  await buildDeck(bayRoot, sky);
  function layout(data) {
    const key = JSON.stringify([data.obstacles, data.goals, data.launch_pad || null]);
    if (current) current.visible = false;
    if (!layouts.has(key)) {
      const group = new THREE.Group();
      scene.add(group);
      layouts.set(key, group);
      buildGoals(group, data.goals, steady, moving);
      if (data.obstacles?.length) buildObstacles(group, data.obstacles, beacons);
      if (data.launch_pad) buildLaunchPad(group, data.launch_pad, steady, moving, data.frames?.[0]?.yaw);
    }
    current = layouts.get(key);
    current.visible = true;
  }
  function update(t, theme) {
    const k = TIMES[theme].lamps;
    for (const a of moving) a.object.rotation[a.axis] = a.phase + t * a.rate;
    for (const s of steady) s.material.opacity = k * 0.72;
    for (const [i, s] of beacons.entries())
      s.material.opacity = 0.11 + 0.87 * smooth(0.65, 0.96, Math.sin(t * 5 + i * 0.41));
  }
  return { layout, update, bayRoot };
}
