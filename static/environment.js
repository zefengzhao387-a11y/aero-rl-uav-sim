'use strict';

// Angles are relative to north. The coastal skyline stays fixed when the camera pans.
const TIMES = {
  sunset: {
    az: 0.311,
    el: 0.143,
    sourceEl: 0.012,
    sun: 0xffd59f,
    intensity: 3.4,
    sky: 0xcde1ff,
    floor: 0x978982,
    hemi: 0.94,
    fill: 0xc9deeb,
    fillPower: 0.43,
    fog: 0xb1b1ad,
    density: 0.0037,
    sea: 0x224655,
    rock: 0x263848,
    ridge: 0x394853,
    rim: 0x977961,
    lamps: 0.65,
    skyGain: [1.045, 0.924, 0.86],
    env: 1.04,
  },
  day: {
    az: -0.79,
    el: 0.8,
    sourceEl: 0.8,
    sun: 0xfff7e2,
    intensity: 3.05,
    sky: 0xdaedff,
    floor: 0x9fa7aa,
    hemi: 1.46,
    fill: 0xd1e8ff,
    fillPower: 0.44,
    fog: 0xadc6d5,
    density: 0.0031,
    sea: 0x145467,
    rock: 0x263d41,
    ridge: 0x34525b,
    rim: 0x879487,
    lamps: 0.27,
    skyGain: [1.02, 1.12, 1.16],
    env: 1.08,
  },
  night: {
    az: 0.338,
    el: 0.197,
    sourceEl: 0.246,
    sun: 0xb0d4ff,
    intensity: 1.1,
    sky: 0xabbfe7,
    floor: 0x748193,
    hemi: 0.86,
    fill: 0x8fb9ff,
    fillPower: 0.6,
    fog: 0x254565,
    density: 0.0055,
    sea: 0x0a192c,
    rock: 0x070e19,
    ridge: 0x111f33,
    rim: 0x314864,
    lamps: 1,
    skyGain: [0.36, 0.48, 0.6],
    env: 0.35,
  },
};
const surfaceVertex = `
varying vec3 vWorld;
void main(){
  vec4 p = modelMatrix * vec4(position,1.);
  vWorld = p.xyz;
  gl_Position = projectionMatrix * viewMatrix * p;
}`;
const skyCode = `
uniform sampler2D uSky;
uniform vec3 uSun, uGain, uFog;
uniform float uAz,uOffset,uDusk,uNight;
vec3 skyColor(vec3 dir) {
  float h=asin(clamp(dir.y,-1.,1.));
  vec2 coord=vec2(.600+(atan(dir.x,-dir.z)-uAz)*.159155,
                  .5 + max(.002,h-uOffset*(1.-smoothstep(.14,1.5,h))*.56)*.31831);
  vec3 col=texture2D(uSky,coord).rgb*uGain;
  float dp=max(dot(dir,uSun),0.);
  float glow=pow(dp,13.);
  float halo=pow(dp,170.);
  float beam=pow(dp,1150.);
  float disc=smoothstep(.999924,.999969,dp);
  float l=dot(col, vec3(.25,.64,.11));
  col=mix(vec3(l),col,1.12);
  col=mix(col*vec3(.86,.94,1.),col+vec3(.106,.048,.005)*glow,
          clamp(.5+glow,0.,1.));
  col = mix(col,uFog,.77*(1.-smoothstep(-.04,.115,h)));
  col+=uDusk*(vec3(.14,.055,.016)*glow+vec3(.23,.13,.055)*halo+vec3(.52,.39,.21)*beam);
  col+=uNight*vec3(.1,.15,.22)*halo+vec3(.94,.93,.83)*disc;
  return col;
}`;
function buildSky(scene, uniforms) {
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms,
    vertexShader: `
      varying vec3 vDir;
      void main(){
        vDir=position;
        vec4 p=projectionMatrix*vec4(mat3(viewMatrix)*position,1.);
        gl_Position=p.xyww;
      }`,
    fragmentShader:
      skyCode +
      `
      varying vec3 vDir;
      void main(){gl_FragColor=vec4(skyColor(normalize(vDir)),1.);}`,
  });
  const sky = mesh(scene, new THREE.BoxGeometry(2, 2, 2), mat, 0, 0, 0, false);
  sky.frustumCulled = false;
  sky.renderOrder = 10;
}
function waveNoise() {
  const rng = randomStream(23),
    res = 256;
  const map = canvasMap(
    res,
    res,
    (ctx, w, h) => {
      const buffer = ctx.createImageData(w, h);
      for (let i = 0; i < w * h; i++) {
        const j = i * 4;
        buffer.data[j] = rng() * 255;
        buffer.data[j + 1] = rng() * 255;
        buffer.data[j + 2] = rng() * 255;
        buffer.data[j + 3] = 255;
      }
      ctx.putImageData(buffer, 0, 0);
    },
    false
  );
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  return map;
}
// World-space footprints are shared with the port meshes. Red stores coastline proximity,
// green marks the lights on the banks, and blue shades water next to the quay.
const turbineSites = [
  [-47, -105, 24],
  [-66, -126, 30],
  [-93, -147, 29],
  [51, -101, 23],
  [75, -115, 28],
  [116, -105, 32],
  [114, 90, 32],
  [78, 97, 25],
  [-133, 28, 22],
  [31, 113, 31],
];
const cargoSites = [
  [-82, -67, 1],
  [84, 56, -1],
  [-62, 93, 1],
];
const townSites = [
  [144, -27],
  [-161, 43],
  [16, 144],
];
function shorelineMask() {
  return canvasMap(
    1024,
    1024,
    (ctx) => {
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, 1024, 1024);
      ctx.translate(512, 512);
      ctx.scale(2.4, 2.4);
      function foundation(x, z, w, h) {
        for (let i = 12; i >= 0; i--) {
          const gap = (i / 12) ** 2 * 8;
          ctx.fillStyle =
            'rgb(' +
            Math.round(255 * Math.exp(-gap * 0.889)) +
            ',0,' +
            Math.round(255 * Math.exp(-gap * 0.27)) +
            ')';
          ctx.fillRect(x - w * 0.5 - gap, z - h * 0.5 - gap, w + gap * 2, h + gap * 2);
        }
      }
      foundation(0, 0, 64, 64);
      for (const [x, z] of townSites) foundation(x, z, 73, 43);
      for (const [x, z] of cargoSites) foundation(x, z, 58, 32);
      for (let i = 0; i < 12; i++) foundation(-39 - i * 14, -3.6, 1.15, 5.77);
      for (const [x, z] of turbineSites) foundation(x, z, 1.4, 1.4);
      ctx.globalCompositeOperation = 'lighter';
      for (const [x, z] of [...townSites, ...cargoSites]) {
        for (let i = -2; i <= 2; i++)
          for (const k of [-1, 1]) {
            const xx = x + 11 * i,
              zz = z + k * 19;
            const g = ctx.createRadialGradient(xx, zz, 0, xx, zz, 14);
            g.addColorStop(0, '#00e000');
            g.addColorStop(0.48, '#004f00');
            g.addColorStop(1, '#000000');
            ctx.fillStyle = g;
            ctx.fillRect(xx - 14, zz - 14, 28, 28);
          }
      }
    },
    false
  );
}
function buildSea(scene, uniforms) {
  uniforms.uHarbor = { value: shorelineMask() };
  const water = new THREE.ShaderMaterial({
    uniforms,
    vertexShader: surfaceVertex,
    fragmentShader:
      skyCode +
      `
    uniform sampler2D uNoise;
    uniform float uTime;
    uniform sampler2D uHarbor;
    uniform vec3 uSea;
    varying vec3 vWorld;
    void main() {
      vec3 dir=normalize(vWorld-cameraPosition);
      float dist=distance(vWorld,cameraPosition);
      vec2 wind=vec2(.036,-.017)*uTime;
      vec2 uv=vWorld.xz*vec2(.51,1.42);
      vec2 a=texture2D(uNoise,(uv*1.35-wind*4.)/256.).rg;
      vec2 b=texture2D(uNoise,(uv*4.12+wind*11.)/256.).gb;
      vec2 c=texture2D(uNoise,(uv*11.57-wind*28.)/256.).br;
      vec2 waves=(a-.5)*.155+(b-.5)*.106+(c-.5)*.07;
      vec3 normal=normalize(vec3(waves.x,1.,waves.y));
      vec3 refl=reflect(dir,normal);
      refl.y=abs(refl.y);
      float glint=pow(max(0.,dot(refl,uSun)),360.);
      vec3 ambient=skyColor(refl);
      float fr=.08+.63*pow(clamp(1.+dot(dir,normal),0.,1.),4.);
      vec3 col=mix(uSea*(.94+.24*a.y),ambient,fr);
      col+=glint*vec3(1.,.84,.64)*(.7+uDusk*.42-uNight*.29);
      vec2 harborUV=.5+(vWorld.xz+waves*1.9)*vec2(2.4,-2.4)/1024.;
      vec3 shore=texture2D(uHarbor,harborUV).rgb;
      float crest=b.r*.58+c.g*.42;
      float foam=smoothstep(.46,.98,shore.r*(.29+crest)+.11*c.r);
      col*=1.-.54*shore.b;
      col+=foam*vec3(.56,.67,.68)*(1.-.67*uNight);
      col+=shore.g*vec3(1.,.61,.26)*(.41*uNight+.087*uDusk)*smoothstep(.36,.79,crest);
      col+=.03*vec3(.6,.79,1.)*smoothstep(.61,.88,a.x*.56+b.x*.44);
      float mist=1.-exp(-.0033*max(0.,dist-67.));
      gl_FragColor=vec4(mix(col,uFog,mist),1.);
    }`,
  });
  const sea = mesh(scene, new THREE.PlaneGeometry(4100, 4100), water, 0, -2, 0, false);
  sea.rotation.x = -Math.PI / 2;
}

// A pair of continuous ridges. Coarse relief, gullies and slope shading use the same seed in every replay.
function islandRelief() {
  const rng = randomStream(1994);
  const noise = new Float32Array(256 * 256);
  for (let i = 0; i < noise.length; i++) noise[i] = rng();
  function n(x, y) {
    const i = Math.floor(x),
      j = Math.floor(y);
    const get = (a, b) => noise[((i + a) & 255) + (((j + b) & 255) << 8)];
    const u = smooth(0, 1, x - i),
      v = smooth(0, 1, y - j);
    return lerp(lerp(get(0, 0), get(1, 0), u), lerp(get(0, 1), get(1, 1), u), v);
  }
  return (x, z, layer) => {
    const scale = layer ? 2.6 : 1;
    const a = x / scale + layer * 135,
      b = z / scale + layer * 76;
    const hill = n(a * 0.013, b * 0.013) * 0.84 + n(a * 0.025, b * 0.025) * 0.35;
    const detail = 1 - Math.abs(2 * n(a * 0.047, b * 0.047) - 1);
    const t = n(a * 0.108, b * 0.108) * 0.08 + n(a * 0.27, b * 0.27) * 0.047 + n(a * 0.6, b * 0.6) * 0.02;
    const bay = Math.atan2(x, -z);
    const gap =
      1 - 0.72 * Math.exp(-Math.pow((bay - 0.34) * 3.3, 2)) - 0.37 * Math.exp(-Math.pow((bay + 0.43) * 3, 2));
    return (hill * 0.77 + detail * 0.18 + t) * gap;
  };
}
function buildIslands(scene, uniforms) {
  const relief = islandRelief();
  const mat = new THREE.ShaderMaterial({
    uniforms,
    side: THREE.DoubleSide,
    vertexShader: `
    varying vec3 vNormal,vWorld;
    void main(){ vNormal=-normal; vWorld=position; gl_Position=projectionMatrix*viewMatrix*vec4(position,1.); }`,
    fragmentShader: `
    varying vec3 vNormal,vWorld;
    uniform vec3 uSun,uRock,uRidge,uRim,uFog;
    uniform sampler2D uNoise;
    uniform float uNight,uDusk;
    void main() {
      vec3 n=normalize(vNormal);
      vec3 ray=vWorld-cameraPosition;
      vec3 p=vWorld*.012;
      vec3 grit=texture2D(uNoise,p.xy+p.zy*vec2(.77,.35)).rgb*.5+texture2D(uNoise,p.zx*.58+p.yy*.11).rgb*.5;
      float rocky=1.-smoothstep(.44,.84,n.y+grit.r*.19);
      float l=max(0.,dot(n,uSun)+grit.g*.13-.10);
      float fracture=texture2D(uNoise,vec2(vWorld.x-vWorld.z*.4,vWorld.y*.41)*.0007).g;
      float valley=texture2D(uNoise,vec2(vWorld.z+vWorld.x*.46,vWorld.y*.38)*.00016).g;
      vec3 tint=mix(uRock,uRidge,rocky)*(.76+valley*.35+fracture*.18);
      vec3 col=mix(tint,uRim,clamp(l*(.65+.39*rocky),0.,1.));
      col*=(.78+.39*grit.b);
      col+=vec3(.065,.061,.052)*(1.-uNight)*smoothstep(.54,.88,grit.r)*rocky;
      float surf=1.-smoothstep(-1.9,-1.45,vWorld.y);
      col+=surf*vec3(.22,.26,.29)*(.5+grit.b)*(1.-uNight*.84);
      float dist=length(ray);
      float haze=clamp((dist-105.)*.00112,.0,.69);
      haze+=.29*exp(-max(0.,vWorld.y)*.053);
      float light=pow(max(0.,dot(normalize(ray),uSun)),10.);
      vec3 fog=mix(uFog*vec3(.68,.78,.92),uFog,light);
      col=mix(col,fog,clamp(haze,.06,.87)) + light*vec3(.18,.1,.035)*uDusk;
      gl_FragColor=vec4(col,1.);
    }`,
  });
  for (let layer = 0; layer < 2; layer++) {
    const slices = layer ? 520 : 632,
      steps = layer ? 42 : 54;
    const geom = new THREE.PlaneGeometry(1, 1, slices, steps);
    const pos = geom.attributes.position;
    for (let j = 0; j <= steps; j++)
      for (let i = 0; i <= slices; i++) {
        const angle = ((i % slices) / slices) * TAU,
          v = j / steps;
        const r =
          (layer ? 354 : 182) +
          (layer ? 424 : 177) * v +
          Math.sin(angle * 6 + 1) * 13 +
          Math.cos(angle * 11 + v) * 9;
        const x = Math.sin(angle) * r,
          z = -Math.cos(angle) * r;
        const envelope = smooth(0, 0.4, v) * (1 - smooth(0.57, 1, v));
        const h = (relief(x, z, layer) * envelope - (layer ? 0.04 : 0.115)) * (layer ? 213 : 66) - 3;
        pos.setXYZ(i + j * (slices + 1), x, h, z);
      }
    geom.computeVertexNormals();
    if (!layer) buildCoast(scene, uniforms, geom, slices, steps);
    mesh(scene, geom, mat, 0, 0, 0, false);
  }
}

// Sample the near island mesh for vegetation and the small settlements along its shore.
// Everything here is static. One draw is enough for the ridgeline and another for the lights.
function buildCoast(scene, uniforms, land, slices, steps) {
  const rng = randomStream(8842),
    treePoints = [],
    tones = [],
    windows = [];
  const position = land.attributes.position;
  const landPoint = (i, j) => V3().fromBufferAttribute(position, i + j * (slices + 1));
  for (let i = 0; i < slices; i++) {
    const a = (TAU * i) / slices;
    const village = Math.sin(a * 16 + 0.18) + 0.64 * Math.cos(a * 23) > 0.52;
    let beach = -1;
    for (let j = 1; j < steps * 0.57; j++) {
      const node = landPoint(i, j);
      if (node.y < -0.9) continue;
      if (beach < 0) beach = j;
      if (village && j < beach + 3 && node.y < 9.5) {
        const k = 2 + Math.floor(3 * rng());
        for (let n = 0; n < k; n++) {
          const base = node.clone().lerp(landPoint(i + 1, j), rng());
          windows.push(base.x, base.y + 0.48 + rng() * 2.2, base.z);
        }
      } else if (node.y > 0.8 && node.y < 39 && rng() > 0.39 + 0.15 * Math.sin(a * 24 + j * 0.35)) {
        const base = node.lerp(landPoint(i + 1, j), rng());
        const h = 1.3 + rng() ** 1.38 * 2.19,
          r = h * (0.27 + 0.13 * rng());
        const color = 0.84 + rng() * 0.36;
        for (let tier = 0; tier < 2; tier++) {
          const radius = r * (1 - 0.39 * tier),
            bottom = base.y + h * (tier * 0.358) - 0.32;
          for (let k = 0; k < 3; k++) {
            const dir = (k * TAU) / 3 + a + tier * 0.9;
            treePoints.push(
              base.x + Math.cos(dir) * radius,
              bottom,
              base.z + Math.sin(dir) * radius,
              base.x + 0.12,
              base.y + h * (0.74 + 0.26 * tier),
              base.z,
              base.x + Math.cos(dir + TAU / 3) * radius,
              bottom,
              base.z + Math.sin(dir + TAU / 3) * radius
            );
            tones.push(color * 0.84, color * 1.25, color * 0.73);
          }
        }
      }
    }
  }
  const canopy = new THREE.BufferGeometry();
  canopy.setAttribute('position', new THREE.Float32BufferAttribute(treePoints, 3));
  canopy.setAttribute('tone', new THREE.Float32BufferAttribute(tones, 1));
  const foliage = new THREE.ShaderMaterial({
    uniforms,
    side: THREE.DoubleSide,
    vertexShader: `
      attribute float tone;
      varying vec3 shade;
      uniform vec3 uSun,uRock,uFog;
      uniform float uDusk;
      void main(){
        vec3 ray=position-cameraPosition;
        float light=pow(max(dot(normalize(ray),uSun),0.),10.);
        float haze=clamp((length(ray)-94.)*.00119+.29*exp(-max(0.,position.y)*.053),.09,.81);
        vec3 hazeColor=mix(uFog*vec3(.68,.78,.92),uFog,light);
        shade=mix(uRock*vec3(.68,.83,.73)*tone,hazeColor,haze)+uDusk*light*vec3(.18,.1,.035);
        gl_Position=projectionMatrix*viewMatrix*vec4(position,1.);
      }`,
    fragmentShader: 'varying vec3 shade; void main(){gl_FragColor=vec4(shade,1.);}',
  });
  mesh(scene, canopy, foliage, 0, 0, 0, false);
  const points = new THREE.BufferGeometry();
  points.setAttribute('position', new THREE.Float32BufferAttribute(windows, 3));
  uniforms.uLightScale = { value: 1 };
  const lampMaterial = new THREE.ShaderMaterial({
    uniforms,
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
    vertexShader: `
      varying float intensity;
      uniform float uNight,uDusk,uLightScale;
      void main(){
        vec4 p=viewMatrix*vec4(position,1.);
        float m=fract(sin(dot(position.xz,vec2(27.31,47.11)))*2143.33);
        gl_PointSize=clamp(uLightScale*(310.+m*470.)/max(4.,-p.z),1.,7.);
        intensity=(uNight*.8+uDusk*.27)*(.19+.81*m);
        gl_Position=projectionMatrix*p;
      }`,
    fragmentShader: `
      varying float intensity;
      void main(){
        vec2 d=gl_PointCoord-.5;
        gl_FragColor=vec4(1.,.68,.37,intensity*exp(-19.*dot(d,d)));
      }`,
  });
  const lights = new THREE.Points(points, lampMaterial),
    viewport = new THREE.Vector4();
  lights.onBeforeRender = (renderer) => {
    uniforms.uLightScale.value = renderer.getCurrentViewport(viewport).w / 864;
  };
  scene.add(lights);
}

function buildWeather(renderer, scene, quality) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const sun = new THREE.DirectionalLight(0xffffff, 1);
  const hemi = new THREE.HemisphereLight(0xffffff, 0xffffff, 1);
  const fill = new THREE.DirectionalLight(0xffffff, 1);
  const skyMaps = new Map();
  const rawColor = (hex) => new THREE.Color(hex);
  const u = {
    uSky: { value: null },
    uNoise: { value: waveNoise() },
    uSun: { value: V3() },
    uTime: { value: 0 },
    uFog: { value: rawColor(0) },
    uSea: { value: rawColor(0) },
    uRock: { value: rawColor(0) },
    uRidge: { value: rawColor(0) },
    uRim: { value: rawColor(0) },
    uGain: { value: V3() },
    uDusk: { value: 1 },
    uNight: { value: 0 },
    uAz: { value: 0 },
    uOffset: { value: 0 },
  };
  scene.fog = new THREE.FogExp2(0xb8cfdd, 0.006);
  buildSky(scene, u);
  const coast = new THREE.Group();
  scene.add(coast);
  buildSea(coast, u);
  buildIslands(coast, u);
  scene.add(sun, sun.target, fill, hemi);
  sun.castShadow = true;
  sun.target.position.set(0, 4, 0);
  const size = quality === 'low' ? 1024 : 2048;
  sun.shadow.mapSize.set(size, size);
  Object.assign(sun.shadow.camera, { near: 12, far: 460, left: -145, right: 145, top: 135, bottom: -135 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.bias = -0.00014;
  sun.shadow.normalBias = 0.022;
  fill.position.set(-32, 27, 50);
  let active = '',
    requestId = 0,
    envTarget;
  async function set(name) {
    if (!TIMES[name]) return false;
    const id = ++requestId;
    if (active === name) return true;
    const t = TIMES[name];
    if (!skyMaps.has(name)) skyMaps.set(name, readTexture(name + '.webp', false));
    const sky = await skyMaps.get(name).catch((e) => {
      skyMaps.delete(name);
      throw e;
    });
    if (requestId !== id) return false;
    u.uSky.value = sky;
    u.uGain.value.fromArray(t.skyGain);
    u.uSun.value.set(Math.sin(t.az), Math.tan(t.el), -Math.cos(t.az)).normalize();
    u.uNight.value = +(name === 'night');
    u.uDusk.value = +(name === 'sunset');
    u.uAz.value = t.az;
    u.uOffset.value = t.el - t.sourceEl;
    for (const k of ['Fog', 'Sea', 'Rock', 'Ridge', 'Rim']) u['u' + k].value.setHex(t[k.toLowerCase()]);
    scene.fog.color.setHex(t.fog);
    scene.fog.density = t.density * 0.35;
    hemi.color.copy(linear(t.sky));
    hemi.groundColor.copy(linear(t.floor));
    hemi.intensity = t.hemi;
    sun.color.copy(linear(t.sun));
    sun.intensity = t.intensity;
    sun.position.copy(u.uSun.value).multiplyScalar(220);
    sun.position.y += 4;
    fill.color.copy(linear(t.fill));
    fill.intensity = t.fillPower;
    const env = canvasMap(1024, 512, (ctx, w, h) => {
      const shift = 0.35 - t.az / TAU;
      ctx.fillStyle = '#101722';
      ctx.fillRect(0, 0, w, h);
      ctx.globalAlpha = Math.min(1, t.env);
      ctx.drawImage(sky.image, -shift * w, 0, w, h);
      ctx.drawImage(sky.image, (1 - shift) * w, 0, w, h);
      const g = ctx.createLinearGradient(0, 250, 0, h);
      g.addColorStop(0, 'rgba(32,34,38,0)');
      g.addColorStop(0.22, 'rgba(34,40,46,.69)');
      g.addColorStop(1, '#131c25');
      ctx.globalAlpha = 1;
      ctx.fillStyle = g;
      ctx.fillRect(0, 250, w, h - 250);
    });
    env.mapping = THREE.EquirectangularReflectionMapping;
    if (envTarget) envTarget.dispose();
    envTarget = pmrem.fromEquirectangular(env);
    scene.environment = envTarget.texture;
    env.dispose();
    active = name;
    return true;
  }
  return {
    set,
    coast,
    uniforms: u,
    get theme() {
      return active;
    },
    update(t, meadow) {
      u.uTime.value = t;
      const t0 = TIMES[active];
      u.uGain.value.fromArray(t0.skyGain);
      if (meadow && active === 'day') {
        u.uGain.value.set(1.12, 1.2, 1.32);
        u.uFog.value.setRGB(0.72, 0.84, 0.94);
        scene.fog.density = 0.0028;
      } else {
        u.uFog.value.setHex(t0.fog);
        scene.fog.density = t0.density * 0.35;
      }
    },
  };
}
