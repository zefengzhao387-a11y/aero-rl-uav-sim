'use strict';
// Both the Python and packed episodes use the same right-handed Z-up coordinates.
function to3(p) {
  return new THREE.Vector3(p[0], p[2], -p[1]);
}
function lerp(a, b, t) {
  return a + (b - a) * t;
}
function lerpAngle(a, b, t) {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return a + d * t;
}

function physBasisMatrix(yaw, pitchRad, rollRad, camMountUpRad = 0) {
  const cy = Math.cos(yaw),
    sy = Math.sin(yaw);
  const cp = Math.cos(pitchRad),
    sp = Math.sin(pitchRad);
  const cr = Math.cos(rollRad),
    sr = Math.sin(rollRad);

  const fh = [cy, sy, 0],
    rh = [sy, -cy, 0],
    uz = [0, 0, 1];
  const fwdB = [cp * fh[0] - sp * uz[0], cp * fh[1] - sp * uz[1], cp * fh[2] - sp * uz[2]];
  const upP = [sp * fh[0] + cp * uz[0], sp * fh[1] + cp * uz[1], sp * fh[2] + cp * uz[2]];
  const rightB = [cr * rh[0] - sr * upP[0], cr * rh[1] - sr * upP[1], cr * rh[2] - sr * upP[2]];
  const upB = [sr * rh[0] + cr * upP[0], sr * rh[1] + cr * upP[1], sr * rh[2] + cr * upP[2]];

  let fwd = fwdB,
    up = upB,
    right = rightB;
  if (camMountUpRad !== 0) {
    const cm = Math.cos(camMountUpRad),
      sm = Math.sin(camMountUpRad);
    fwd = [cm * fwdB[0] + sm * upB[0], cm * fwdB[1] + sm * upB[1], cm * fwdB[2] + sm * upB[2]];
    up = [-sm * fwdB[0] + cm * upB[0], -sm * fwdB[1] + cm * upB[1], -sm * fwdB[2] + cm * upB[2]];
  }
  return new THREE.Matrix4().makeBasis(
    to3(right).normalize(),
    to3(up).normalize(),
    to3(fwd).normalize().negate()
  );
}

const TAU = Math.PI * 2;
const RAD = Math.PI / 180;
const V3 = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const linear = (hex) => new THREE.Color(hex).convertSRGBToLinear();
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
function smooth(a, b, x) {
  const t = clamp((x - a) / (b - a));
  return t * t * (3 - 2 * t);
}
function randomStream(seed) {
  return () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}
function canvasMap(w, h, draw, srgb = true) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.encoding = THREE.sRGBEncoding;
  t.anisotropy = 4;
  return t;
}
const glowMap = canvasMap(128, 128, (ctx) => {
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  for (const [s, a] of [
    [0, 1],
    [0.09, 0.74],
    [0.25, 0.34],
    [0.5, 0.1],
    [1, 0],
  ])
    g.addColorStop(s, 'rgba(255,255,255,' + a + ')');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
});
function glow(parent, x, y, z, col, size, opacity = 0.7) {
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: glowMap,
      color: linear(col),
      transparent: true,
      opacity,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    })
  );
  sprite.position.set(x, y, z);
  sprite.scale.setScalar(size);
  parent.add(sprite);
  return sprite;
}
function mesh(parent, geometry, material, x = 0, y = 0, z = 0, shadows = true) {
  const obj = new THREE.Mesh(geometry, material);
  obj.position.set(x, y, z);
  obj.castShadow = obj.receiveShadow = shadows;
  parent.add(obj);
  return obj;
}
const coating = (color, roughness = 0.66, metalness = 0.14, opts = {}) =>
  new THREE.MeshStandardMaterial({
    color: linear(color),
    roughness,
    metalness,
    ...opts,
  });
const unlit = (color, opts = {}) =>
  new THREE.MeshBasicMaterial({ color: linear(color), toneMapped: false, ...opts });
const unitBox = new THREE.BoxGeometry(1, 1, 1);
const unitPole = new THREE.CylinderGeometry(1, 1, 1, 10);
const unitBall = new THREE.SphereGeometry(1, 16, 10);
const upAxis = V3(0, 1, 0);
const commonCoat = coating(0xffffff);
const metalCoat = coating(0xffffff, 0.37, 0.58);
const lightCoat = unlit(0xffffff);
const ghostShade = unlit(0xffffff, { map: glowMap, transparent: true, opacity: 0.93, depthWrite: false });
const quad = new THREE.PlaneGeometry(1, 1);

// Keep the thousands of fixed details on the deck and the aircraft in a small set of draw calls.
class Parts {
  constructor(parent, shadows = true, cylinder = unitPole) {
    this.parent = parent;
    this.shadows = shadows;
    this.batches = new Map();
    this.cylinder = cylinder;
  }
  shape(geom, mat, col, x, y, z, w, h, d, rotation) {
    const key = geom.id + '_' + mat.id;
    if (!this.batches.has(key)) this.batches.set(key, { geom, mat, items: [] });
    const q = new THREE.Quaternion();
    if (rotation?.isQuaternion) q.copy(rotation);
    else if (rotation) q.setFromEuler(new THREE.Euler(...rotation));
    const transform = new THREE.Matrix4().compose(V3(x, y, z), q, V3(w, h, d));
    this.batches.get(key).items.push([transform, linear(col)]);
  }
  box(x, y, z, w, h, d, col, rotation, mat = commonCoat) {
    this.shape(unitBox, mat, col, x, y, z, w, h, d, rotation);
  }
  pole(x, y, z, r, h, col, rotation, mat = metalCoat) {
    this.shape(this.cylinder, mat, col, x, y, z, r, h, r, rotation);
  }
  beam(start, end, r, col, mat = metalCoat, square = false) {
    const a = V3(...start),
      b = V3(...end),
      c = a.clone().lerp(b, 0.5);
    const rot = new THREE.Quaternion().setFromUnitVectors(upAxis, b.clone().sub(a).normalize());
    this.shape(square ? unitBox : unitPole, mat, col, c.x, c.y, c.z, r, b.distanceTo(a), r, rot);
  }
  ball(x, y, z, r, col, mat = commonCoat) {
    this.shape(unitBall, mat, col, x, y, z, r, r, r);
  }
  shade(x, z, w, d, y = 0.011) {
    this.shape(quad, ghostShade, 0x02060b, x, y, z, w, d, 1, [-Math.PI / 2, 0, 0]);
  }
  flush() {
    for (const { geom, mat, items } of this.batches.values()) {
      const batch = new THREE.InstancedMesh(geom, mat, items.length);
      items.forEach(([matrix, color], i) => {
        batch.setMatrixAt(i, matrix);
        batch.setColorAt(i, color);
      });
      batch.castShadow = batch.receiveShadow = this.shadows && !mat.isMeshBasicMaterial;
      this.parent.add(batch);
    }
    this.batches.clear();
  }
}

const assetPath = (file) =>
  window.AERO_ASSETS?.[file] || new URL('./static/art/' + file, document.baseURI).href;
function readTexture(file, srgb = true) {
  return new Promise((resolve, reject) => {
    const url = assetPath(file);
    new THREE.TextureLoader().load(
      url,
      (t) => {
        if (srgb) t.encoding = THREE.sRGBEncoding;
        t.wrapS = t.wrapT = THREE.RepeatWrapping;
        t.anisotropy = 4;
        resolve(t);
      },
      undefined,
      () => reject(new Error('未能加载材质 ' + file))
    );
  });
}
function placard(parent, content, x, y, z, w, h, angle = 0, fg = '#f0e9d8', bg = 'transparent') {
  const map = canvasMap(512, 256, (ctx, sw, sh) => {
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, sw, sh);
    ctx.fillStyle = fg;
    ctx.font = '900 195px "Arial Narrow",Arial,sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(content, 256, 144, 478);
  });
  const board = mesh(
    parent,
    quad,
    coating(0xffffff, 0.56, 0.08, { map, transparent: true, depthWrite: false }),
    x,
    y,
    z,
    false
  );
  board.rotation.y = angle;
  board.scale.set(w, h, 1);
  return board;
}

/**
 * Sample in assembly coordinates instead of world space so the surface detail
 * travels with the fuselage. All instances share a single source texture.
 */
const wearTexture = { value: null };
function weathered(material, scale = 0.18, wear = 1) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.wearTexture = wearTexture;
    shader.uniforms.surfaceScale = { value: scale };
    shader.uniforms.wearAmount = { value: wear };
    shader.vertexShader =
      'varying vec3 partPosition;\n' +
      shader.vertexShader.replace(
        '#include <begin_vertex>',
        `
      #include <begin_vertex>
      #ifdef USE_INSTANCING
        partPosition=(instanceMatrix*vec4(transformed,1.)).xyz;
      #else
        partPosition=transformed;
      #endif
    `
      );
    shader.fragmentShader =
      `
      varying vec3 partPosition;
      uniform sampler2D wearTexture;
      uniform float surfaceScale, wearAmount;
    ` +
      shader.fragmentShader
        .replace(
          '#include <map_fragment>',
          `
      #include <map_fragment>
      vec2 surfaceUv=vec2(partPosition.x+.884*partPosition.z,
                         partPosition.y+partPosition.z*.36-partPosition.x*.3);
      float abrasion=texture2D(wearTexture, surfaceUv*surfaceScale).g-.51;
      vec2 streakUv=vec2(surfaceUv.x, partPosition.y*.21);
      float patina=texture2D(wearTexture,streakUv*surfaceScale*1.37).r-.51;
      float chip=smoothstep(.043,.187,abrasion)*wearAmount;
      float stain=clamp(1.+wearAmount*(1.53*patina-.87*abrasion),.62,1.17);
      diffuseColor.rgb=mix(diffuseColor.rgb*stain,vec3(.18,.167,.15),.38*chip);
      #ifdef USE_INSTANCING
        float baseShadow=1.-smoothstep(.07,1.88,partPosition.y+patina*3.);
        diffuseColor.rgb*=1.-baseShadow*.32*smoothstep(2.5,8.,length(partPosition.xz));
      #endif
    `
        )
        .replace(
          '#include <roughnessmap_fragment>',
          `
      #include <roughnessmap_fragment>
      roughnessFactor=clamp(roughnessFactor+wearAmount*(patina*.8+abrasion*1.1)-.11*chip,.16,.94);
    `
        );
  };
  return material;
}
weathered(commonCoat);
weathered(metalCoat, 0.36, 0.8);
