'use strict';

// The central clearing shares the flight coordinates with the harbor. Relief rises
// outside the clearing, where the distant tree line and mountains frame the valley.
function meadowRelief() {
  const rng = randomStream(1124);
  const grid = Float32Array.from({ length: 256 * 256 }, rng);
  function noise(x, z) {
    const i = Math.floor(x),
      j = Math.floor(z);
    const at = (a, b) => grid[((i + a) & 255) + ((j + b) & 255) * 256];
    const u = smooth(0, 1, x - i),
      v = smooth(0, 1, z - j);
    return lerp(lerp(at(0, 0), at(1, 0), u), lerp(at(0, 1), at(1, 1), u), v);
  }
  const stream = (z) => -56 + Math.sin(z * 0.036 + 0.9) * 13 + Math.sin(z * 0.019) * 9;
  const river = (x, z) => Math.abs(x - stream(z)) - 3.8 - 1.6 * noise(x * 0.065, z * 0.052);
  function height(x, z) {
    const r = Math.hypot(x, z + 22);
    const slope = Math.hypot(x * 1.26, (z + 20) * 0.79);
    const n = noise(x * 0.026, z * 0.026);
    const wave = (n - 0.5) * 2.1 + (noise(x * 0.083, z * 0.09) - 0.5) * 0.74;
    const bank = river(x, z);
    const floor = -1.2 + smooth(-0.8, 3.1, bank) * (1.2 + wave * (0.4 + 0.6 * smooth(20, 58, r)));
    const side = smooth(75, 178, slope) * (2.4 + 9 * noise(x * 0.022, z * 0.021));
    const crest = smooth(131, 265, slope) * (8 + 32 * noise(x * 0.009, z * 0.011));
    const ridges = smooth(230, 440, r) * (26 + noise(x * 0.004, z * 0.005) * 98);
    const peak = 49 * Math.exp(-((x + 171) ** 2 + (z + 352) ** 2) / 6400);
    const crags = 1 - Math.abs(2 * noise(x * 0.016, z * 0.016) - 1);
    const detail = noise(x * 0.047, z * 0.047) * 0.048 + noise(x * 0.125, z * 0.125) * 0.024;
    const pass = 1 - 0.68 * Math.exp(-((x + 48) ** 2) / 6200);
    const mountains =
      (crest + ridges + peak) * (0.62 + crags * 0.23 + noise(x * 0.008, z * 0.009) * 0.33 + detail) * pass;
    return (
      floor +
      (side + mountains * lerp(0.65, 1, smooth(3, 85, bank))) *
        smooth(42, 80, r) *
        lerp(smooth(2, 18, bank), 1, smooth(100, 188, r))
    );
  }
  return { height, noise, river, stream };
}

function grassSurface() {
  const rng = randomStream(641);
  const tex = canvasMap(1024, 1024, (ctx, w, h) => {
    ctx.fillStyle = '#678440';
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 62000; i++) {
      const x = rng() * w,
        z = rng() * h;
      const light = 22 + rng() * 32,
        hue = 70 + rng() * 38;
      ctx.fillStyle = 'hsl(' + hue + ' 45% ' + light + '%)';
      const len = 3 + rng() * 12,
        dx = (rng() - 0.5) * 7;
      ctx.beginPath();
      ctx.moveTo(x, z);
      ctx.lineTo(x + 1.3, z);
      ctx.lineTo(x + dx, z - len);
      ctx.fill();
    }
  });
  tex.wrapT = tex.wrapS = THREE.RepeatWrapping;
  return tex;
}

function grassland(parent, env, land, maps) {
  const { height, river, noise } = land;
  const geometry = new THREE.PlaneGeometry(1, 1, 384, 384);
  const pos = geometry.attributes.position;
  const attrs = [];
  // Dense foreground grid transitions smoothly into the distant ridges.
  const coord = (i) => i * 0.65 + Math.sign(i) * Math.pow(Math.max(0, Math.abs(i) - 117), 1.67) * 0.56;
  for (let j = 0; j <= 384; j++)
    for (let i = 0; i <= 384; i++) {
      const x = coord(i - 192),
        z = coord(j - 192) - 18,
        y = height(x, z);
      pos.setXYZ(j * 385 + i, x, y, z);
      attrs.push(river(x, z), noise(x * 0.075, z * 0.061), noise(x * 0.018, z * 0.019));
    }
  geometry.setAttribute('land', new THREE.Float32BufferAttribute(attrs, 3));
  geometry.computeVertexNormals();
  const mat = coating(0xffffff, 0.94, 0, { map: maps.grass });
  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, env, {
      shadeMap: { value: maps.shade },
      earth: { value: maps.earth },
      rock: { value: maps.rock },
      rockNormal: { value: maps.normal },
    });
    shader.vertexShader =
      'attribute vec3 land; varying vec3 vLand,vPoint,vSlope;\n' +
      shader.vertexShader.replace(
        '#include <begin_vertex>',
        `
      #include <begin_vertex>
      vPoint=position; vSlope=normal; vLand=land;`
      );
    shader.fragmentShader =
      `
      varying vec3 vLand,vPoint,vSlope;
      uniform sampler2D earth,rock,rockNormal,uNoise,shadeMap;
      uniform vec3 uSun,uFog;
      uniform float uNight,uDusk,uTime,uWindStrength;
      uniform vec2 uWind;
    ` +
      shader.fragmentShader
        .replace(
          '#include <map_fragment>',
          `
      vec3 p=vPoint, N=normalize(vSlope);
      float dist=distance(cameraPosition,p);
      vec3 grass=pow(texture2D(map,p.xz*.16).rgb,vec3(2.2));
      vec3 dirt=pow(texture2D(earth,p.xz*.108).rgb,vec3(2.2));
      vec3 w=pow(abs(N),vec3(4.)); w/=max(.001,w.x+w.y+w.z);
      vec3 stone=texture2D(rock,p.yz*.083).rgb*w.x + texture2D(rock,p.xz*.083).rgb*w.y
                 +texture2D(rock,p.xy*.083).rgb*w.z;
      stone=pow(stone,vec3(2.2));
      vec3 wrinkle=texture2D(rockNormal,(p.xz+p.y*.44)*.079).rgb-.5;
      float rough=texture2D(uNoise,p.xz*.0024).r;
      float biome=texture2D(uNoise,p.xz*.00084).g;
      float turf=clamp(vLand.y*.41+vLand.z*.24+.35*biome,0.,1.);
      float forest=smoothstep(61.,120.,length(p.xz+vec2(0.,20.)))*smoothstep(.14,.44,turf);
      float path=abs(p.x+8.+sin(p.z*.095)*6.+sin(p.z*.037)*11.);
      float bare=(1.-smoothstep(.7,1.62,path+rough*.86))*(1.-smoothstep(55.,145.,length(p.xz)));
      float banks=(1.-smoothstep(.05,2.7,vLand.x+rough*.75))*(1.-smoothstep(145.,190.,length(p.xz)));
      float cliff=smoothstep(.074,.45,1.-N.y+(rough-.5)*.25+max(0.,p.y-38.)*.005);
      float snow=smoothstep(97.,147.,p.y+rough*16.+N.y*8.);
      float shadow=texture2D(uNoise,p.xz*.000145+vec2(.0009,.00045)*uTime).r;
      float grain=texture2D(uNoise,p.xz*.012).g;
      float wind=sin(dot(p.xz,uWind)*1.19+sin(p.z*.37-p.x*.29)*.94-uTime*(.7+uWindStrength));
      float breeze=smoothstep(.4,1.,wind)*smoothstep(.41,.66,rough)*uWindStrength;
      float sprig=texture2D(uNoise,p.xz*.037).r;
      float flow=sin(p.x*.141+sin(p.z*.148)*2.7+p.z*.28);
      vec3 tint=mix(vec3(.44,.65,.28),vec3(1.15,1.04,.34),smoothstep(.28,.88,turf));
      vec3 ground=grass*tint*(.69+.56*rough);
      ground*=.68+.51*grain+.16*flow+.18*breeze;
      float brush=texture2D(uNoise,p.xz*.001).r;
      ground*=.86+.25*brush;
      float sunlit=texture2D(uNoise,p.xz*.00047+vec2(.15,.48)).r;
      ground*=.57+.67*smoothstep(.12,.65,sunlit);
      ground=mix(ground,vec3(.16,.24,.028),smoothstep(.53,.83,biome)*.46);
      ground+=vec3(.04,.046,.009)*smoothstep(.65,.86,sprig);
      ground=mix(ground,vec3(.027,.083,.052)*(.52+rough*.96),forest*.87);
      ground=mix(ground,dirt*1.13,max(banks,bare*(1.-forest)));
      ground=mix(ground,stone*vec3(.61,.71,.86)*(.57+rough*.76),cliff);
      ground=mix(ground,vec3(.82,.89,.93),snow*(.53+.47*N.y));
      ground*=.38+.56*smoothstep(.22,.72,shadow);
      vec2 treeUV=.5+vec2(p.x,-p.z)/512.;
      ground*=texture2D(shadeMap,treeUV).r;
      diffuseColor.rgb=ground;
    `
        )
        .replace(
          '#include <normal_fragment_maps>',
          `
      #include <normal_fragment_maps>
      normal=normalize(normal+mat3(viewMatrix)*vec3(wrinkle.x,0.,wrinkle.y)*(.09+.46*cliff));
    `
        )
        .replace(
          '#include <fog_fragment>',
          `
      float fog=1.-exp(-dist*(.00138+.0014*uNight));
      float layer=exp(-abs(p.y-17.)*.066)*smoothstep(82.,215.,dist);
      fog+=layer*.21*(.52+.48*shadow);
      fog+=.09*exp(-max(0.,p.y)*.044)*smoothstep(55.,180.,dist);
      vec3 air=mix(vec3(.45,.66,.84),vec3(.85,.66,.58),uDusk);
      air=mix(air,vec3(.11,.19,.29),uNight);
      gl_FragColor.rgb=mix(gl_FragColor.rgb,air,clamp(fog,0.,.91));
    `
        );
  };
  const field = mesh(parent, geometry, mat, 0, 0, 0, false);
  field.receiveShadow = true;
}

function creek(parent, env, land) {
  const mat = new THREE.ShaderMaterial({
    uniforms: env,
    vertexShader: surfaceVertex,
    fragmentShader:
      skyCode +
      `
    uniform sampler2D uNoise;
    uniform float uTime;
    varying vec3 vWorld;
    void main(){
      vec2 p=vWorld.xz;
      vec2 wave=texture2D(uNoise,p*.024+vec2(.007,.004)*uTime).rg;
      vec2 ripples=texture2D(uNoise,p*.074-vec2(.018,.002)*uTime).rg;
      vec3 dir=normalize(vWorld-cameraPosition);
      vec2 delta=(wave-.5)*.072+(ripples-.5)*.046;
      vec3 refl=reflect(dir,normalize(vec3(delta.x,1.,delta.y)));
      vec3 col=mix(vec3(.035,.34,.26),skyColor(refl),.34+.45*pow(1.+dir.y,3.));
      float ed=abs(p.x+56.-sin(p.y*.036+.9)*13.-sin(p.y*.019)*9.);
      col+=vec3(.35,.47,.48)*smoothstep(3.3,5.4,ed)*smoothstep(.22,.72,wave.x);
      col+=pow(max(dot(refl,uSun),0.),250.)*vec3(1.,.9,.74);
      col*=1.-.71*uNight;
      gl_FragColor=vec4(col,1.);
    }`,
  });
  const geo = new THREE.PlaneGeometry(1, 1, 1, 550),
    p = geo.attributes.position;
  for (let i = 0; i <= 550; i++) {
    const z = i - 315,
      x = land.stream(z);
    p.setXYZ(i * 2, x - 9, -0.49, z);
    p.setXYZ(i * 2 + 1, x + 9, -0.49, z);
  }
  mesh(parent, geo, mat, 0, 0, 0, false);
}

// A blade has a fixed root and a flexible tip. A traveling gust moves neighboring
// blades together. The wind direction is shared with the flight instruments.
function bladeField(parent, env, land, quality) {
  const rng = randomStream(724),
    roots = [],
    params = [];
  const { height, river, noise } = land;
  const count = quality === 'low' ? 36000 : quality === 'medium' ? 125000 : 235000;
  for (let i = 0; i < count; i++) {
    const spot = i < count * 0.68;
    const x = spot ? (rng() - 0.5) * 38 - 6 : (rng() - 0.5) * 144;
    const z = spot ? 24 - rng() * 39 : 55 - rng() * 150;
    const path = Math.abs(x + 8 + Math.sin(z * 0.095) * 6 + Math.sin(z * 0.037) * 11);
    if (path < 1.45 || river(x, z) < 0.67) continue;
    const density = noise(x * 0.14, z * 0.135) * 0.6 + noise(x * 0.55, z * 0.53) * 0.4;
    const h = 0.12 + 0.69 * density ** 1.56;
    const y = height(x, z) - 0.035;
    for (let k = 0; k < 3; k++) {
      const a = TAU * rng(),
        d = 0.1 * rng();
      roots.push(x + d * Math.sin(a), y, z + d * Math.cos(a));
      params.push(h * (0.64 + 0.64 * rng()), a, 0.014 + 0.021 * rng(), 0.21 + 0.7 * density + 0.24 * rng());
    }
  }
  const geo = new THREE.InstancedBufferGeometry();
  geo.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(
      [-1, 0, 0, 1, 0, 0, -0.88, 0.44, 0, 0.88, 0.44, 0, -0.51, 0.8, 0, 0.51, 0.8, 0, 0, 1, 0],
      3
    )
  );
  geo.setIndex([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6]);
  geo.setAttribute('root', new THREE.InstancedBufferAttribute(new Float32Array(roots), 3));
  geo.setAttribute('blade', new THREE.InstancedBufferAttribute(new Float32Array(params), 4));
  geo.instanceCount = roots.length / 3;
  const mat = new THREE.ShaderMaterial({
    uniforms: env,
    side: THREE.DoubleSide,
    vertexShader: `
     attribute vec3 root;
     attribute vec4 blade;
     uniform float uTime,uNight,uDusk,uWindStrength;
     uniform vec2 uWind;
     uniform vec3 uSun;
     varying vec3 vTint;
     void main(){
       float dist=distance(cameraPosition,root);
       float fade=1.-smoothstep(13.,38.,dist);
       float f=position.y;
       vec2 dir=vec2(cos(blade.y),sin(blade.y));
       float wave=dot(root.xz,uWind)-uTime*(1.1+uWindStrength);
       float breeze=sin(wave*1.18+sin(root.z*.71))*.27+sin(wave*.57)*.36+sin(wave*2.83+blade.y)*.1;
       float lean=.27+.35*blade.w+.05*sin(blade.y*13.);
       vec2 bend=dir*lean+uWind*(.13+.41*breeze)*uWindStrength;
       vec2 width=vec2(-dir.y,dir.x)*blade.z*position.x;
       vec2 off=width+blade.x*bend*f*f;
       vec3 point=root+vec3(off.x,blade.x*f*(1.-.35*length(bend)*f)*fade,off.y);
       gl_Position=projectionMatrix*viewMatrix*vec4(point,1.);
       vec3 base=mix(vec3(.057,.15,.039),vec3(.14,.23,.051),blade.w);
       vec3 tip=mix(vec3(.32,.63,.17),vec3(.74,.83,.36),blade.w);
       float sunlight=dot(dir,uSun.xz);
       float shine=pow(max(0.,dot(normalize(cameraPosition-root),uSun)),4.);
       vTint=mix(base,tip,pow(f,1.5))*(.86+.13*sunlight+.21*breeze);
       vTint+=vec3(.31,.22,.08)*shine*f;
       vTint=mix(vTint,vTint*vec3(1.15,.89,.78),uDusk);
       vTint=mix(vTint,vTint*vec3(.37,.56,.88),uNight);
     }`,
    fragmentShader: `
     varying vec3 vTint;
     void main(){gl_FragColor=vec4(vTint,1.);}`,
  });
  const blades = mesh(parent, geo, mat, 0, 0, 0, false);
  blades.frustumCulled = false;
  return blades;
}

function wildflowers(parent, env, land) {
  const rng = randomStream(241);
  const flower = new THREE.Group();
  parent.add(flower);
  const buds = new Parts(flower, false);
  // Individual petals and faces for the close camera, clustered by local moisture.
  const petal = new THREE.SphereGeometry(1, 6, 4);
  const white = unlit(0xffffff);
  for (let i = 0; i < 360; i++) {
    const x = -22 + rng() * 36,
      z = 28 - rng() * 37;
    if (land.river(x, z) < 2 || land.noise(x * 0.29, z * 0.22) < 0.35) continue;
    const tint = [0xd5a4ff, 0xffbf3a, 0xfffae2, 0xfffbee, 0xf8d369][i % 5];
    const count = 2 + Math.floor(rng() * 5);
    for (let k = 0; k < count; k++) {
      const px = x + (rng() - 0.5) * 1.73,
        pz = z + (rng() - 0.5) * 1.65;
      const y = land.height(px, pz),
        height = 0.37 + rng() * 0.4;
      const radius = 0.029 + rng() * 0.023;
      buds.beam([px, y, pz], [px, y + height, pz], 0.009, 0x699439, lightCoat);
      buds.shape(petal, white, 0xf9b52b, px, y + height + 0.009, pz, radius * 0.56, 0.022, radius * 0.56);
      for (let n = 0; n < 6; n++) {
        const angle = (n * TAU) / 6;
        buds.shape(
          petal,
          white,
          tint,
          px + Math.sin(angle) * radius,
          y + height,
          pz + Math.cos(angle) * radius,
          radius * 0.39,
          0.016,
          radius * 0.69,
          [0, angle, 0]
        );
      }
    }
  }
  buds.flush();
  for (const batch of flower.children) {
    const mat = batch.material.clone();
    batch.material = mat;
    mat.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, env);
      shader.vertexShader =
        'uniform float uTime,uWindStrength; uniform vec2 uWind;\n' +
        shader.vertexShader.replace(
          '#include <project_vertex>',
          `
        #include <project_vertex>
        vec3 p=(instanceMatrix*vec4(position,1.)).xyz;
        float gust=sin(dot(p.xz,uWind)*.85-uTime*1.6);
        mvPosition.xyz+=mat3(viewMatrix)*vec3(uWind.x,0.,uWind.y)*max(0.,p.y+.18)*gust*.074*uWindStrength;
        gl_Position=projectionMatrix*mvPosition;`
        );
      shader.fragmentShader =
        'uniform float uNight;\n' +
        shader.fragmentShader.replace(
          '#include <encodings_fragment>',
          `
        #include <encodings_fragment>
        gl_FragColor.rgb*=mix(vec3(1.),vec3(.42,.53,.7),uNight);`
        );
    };
  }
  return flower;
}

// Paint a small atlas of irregular boughs at startup. Crossed crowns keep the
// outer needles visible at a distance and the top layers close the aerial view.
function pineAtlas() {
  const rng = randomStream(132);
  return canvasMap(512, 768, (ctx, w, h) => {
    ctx.translate(w / 2, 0);
    const bark = ctx.createLinearGradient(-12, 0, 12, 0);
    bark.addColorStop(0, '#554637');
    bark.addColorStop(0.6, '#8b704d');
    bark.addColorStop(1, '#332820');
    ctx.fillStyle = bark;
    ctx.fillRect(-7, 92, 14, 676);
    for (let k = 0; k < 45; k++) {
      const v = 1 - k / 45,
        y = 80 + v * 527,
        len = (32 + 220 * Math.pow(v, 0.86)) * (0.59 + 0.4 * rng());
      const tone = 21 + 13 * rng();
      for (const s of [-1, 1]) {
        const l = len * (0.78 + rng() * 0.24),
          dy = l * (0.12 + rng() * 0.26);
        ctx.save();
        ctx.translate(0, y + rng() * 18);
        ctx.scale(s, 1);
        const levels = 23 + Math.floor(22 * rng());
        for (let n = 0; n < levels; n++) {
          const x = (l * n) / levels,
            yy = (dy * x) / l - 20 * Math.sin((x / l) * 3.2);
          const f = (0.5 + rng() * 0.75) * (1 - (x / l) * 0.37),
            shade = tone * (0.7 + 0.6 * rng());
          for (let j = 0; j < 7; j++) {
            const radius = f * (14 + rng() * 36);
            const ang = -1.65 + 3.32 * rng();
            ctx.fillStyle = 'hsl(' + (93 + rng() * 27) + ' 34% ' + (shade + (j % 3) * 3) + '%)';
            ctx.beginPath();
            ctx.moveTo(x - 6, yy - 6);
            ctx.lineTo(x + 4, yy + 10);
            ctx.lineTo(x + radius * Math.cos(ang), yy + radius * Math.sin(ang));
            ctx.fill();
          }
        }
        ctx.restore();
      }
    }
    ctx.fillStyle = '#325a3c';
    ctx.beginPath();
    ctx.moveTo(-15, 159);
    ctx.lineTo(3, 0);
    ctx.lineTo(14, 174);
    ctx.fill();
  });
}

function mountainPines(parent, env, land) {
  const rng = randomStream(7214);
  const foliage = coating(0xffffff, 0.96, 0, { map: pineAtlas(), alphaTest: 0.33, side: THREE.DoubleSide });
  foliage.map.anisotropy = 2;
  foliage.onBeforeCompile = (shader) => {
    shader.uniforms.uNight = env.uNight;
    shader.uniforms.uDusk = env.uDusk;
    shader.fragmentShader =
      'uniform float uNight,uDusk;\n' +
      shader.fragmentShader.replace(
        '#include <fog_fragment>',
        `
      float d=length(vViewPosition);
      vec3 air=mix(vec3(.44,.68,.77),vec3(.76,.65,.56),uDusk);
      air=mix(air,vec3(.09,.17,.31),uNight);
      float haze=1.-exp(-d*.0017);
      gl_FragColor.rgb=mix(gl_FragColor.rgb,air,haze);
    `
      );
  };
  const needles = new THREE.PlaneGeometry(1, 1);
  const grove = new Parts(parent, false);
  const shadeMap = canvasMap(
    1024,
    1024,
    (ctx) => {
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, 1024, 1024);
      ctx.translate(512, 512);
      ctx.scale(2, 2);
      const hue = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
      hue.addColorStop(0, '#151515b0');
      hue.addColorStop(0.6, '#17171782');
      hue.addColorStop(1, '#25252500');
      ctx.fillStyle = hue;
      for (let i = 0; i < 10500; i++) {
        const x = (rng() - 0.5) * 466,
          z = (rng() - 0.5) * 454 - 20;
        const d = Math.hypot(x, z + 21);
        if (d < 77 || land.river(x, z) < 2) continue;
        const y = land.height(x, z);
        if (y > 72 || y < -0.9) continue;
        const mass = land.noise(x * 0.032, z * 0.024);
        if (mass < 0.26 || rng() < 0.19 * mass || (d < 150 && Math.abs(x) < 51)) continue;
        const h = (5 + 10 * rng() ** 1.55) * (1 - 0.41 * smooth(43, 72, y));
        const r = h * (0.43 + 0.18 * rng());
        const col = [0x7fab82, 0xc5d79a, 0x879ea4, 0x8db795, 0xe3da94][Math.floor(rng() * 5)];
        const rot = rng() * TAU;
        const close = d < 146;
        for (let j = 0; j < (close ? 3 : 2); j++) {
          grove.shape(needles, foliage, col, x, y + h * 0.485, z, r, h * 1.015, 1, [
            0,
            rot + (j * Math.PI) / (close ? 3 : 2),
            0.045 * (rng() - 0.5),
          ]);
        }
        if (close) {
          // A single angled crown covers the tree from above without flat horizontal edges.
          grove.shape(needles, foliage, col, x, y + h * 0.53, z, r * 0.86, r * 0.81, 1, [-1.15, 0, rot]);
        }
        ctx.save();
        ctx.translate(x, z);
        ctx.scale(r * 0.93, r * 0.85);
        ctx.fillRect(-1, -1, 2, 2);
        ctx.restore();
      }
    },
    false
  );
  grove.flush();
  return shadeMap;
}
function meadowStones(parent, land, maps) {
  const rng = randomStream(7722),
    b = new Parts(parent);
  const geo = new THREE.DodecahedronGeometry(1, 1);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const v = V3().fromBufferAttribute(pos, i);
    const s = 0.94 + 0.19 * Math.sin(v.x * 13 + v.z * 3) * Math.cos(v.y * 7 + v.z * 12);
    v.multiplyScalar(s);
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  geo.computeVertexNormals();
  const coat = coating(0xc4c6bd, 0.89, 0, { map: maps.rock, normalMap: maps.normal });
  for (let i = 0; i < 300; i++) {
    const z = 60 - rng() * 183,
      x = i % 2 ? land.stream(z) + 5.2 + rng() * 5 : (rng() - 0.5) * 169;
    const size = 0.2 + rng() ** 3 * 1.8;
    if ((Math.abs(x) < 22 && Math.abs(z) < 29) || land.river(x, z) < -0.32) continue;
    b.shape(geo, coat, 0xffffff, x, land.height(x, z) - 0.15, z, size * 1.27, size * 0.81, size, [
      0.17,
      rng() * TAU,
      0.13,
    ]);
  }
  b.flush();
}

// A few broadleaf trees frame the clearing. Each bough carries a cluster of leaves.
// The branch tips and their leaves use the same wind field as the nearby grass.
function birchGrove(parent, env, land) {
  const rng = randomStream(852);
  const tree = new THREE.Group();
  parent.add(tree);
  const wood = new Parts(tree),
    leaves = new Parts(tree, false);
  const leaf = new THREE.BufferGeometry();
  leaf.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(
      [0, 0, 0, -0.33, 0.06, 0.32, 0.33, 0.04, 0.32, -0.31, 0.06, 0.67, 0.31, 0.06, 0.67, 0, 0.16, 1],
      3
    )
  );
  leaf.setIndex([0, 1, 2, 1, 3, 2, 3, 4, 2, 3, 5, 4]);
  leaf.computeVertexNormals();
  const mat = coating(0xffffff, 0.95, 0, { side: THREE.DoubleSide });
  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, env);
    shader.vertexShader =
      'uniform float uTime,uWindStrength; uniform vec2 uWind;\n' +
      shader.vertexShader.replace(
        '#include <project_vertex>',
        `
      #include <project_vertex>
      vec3 p=(instanceMatrix*vec4(position,1.)).xyz;
      float wave=sin(dot(p.xz,uWind)*1.25-uTime*1.98)+.48*sin(p.z*2.1+p.y*1.5-uTime*2.7);
      vec2 wind=uWind*wave*uWindStrength*(.032+.052*position.z);
      mvPosition.xyz+=mat3(viewMatrix)*vec3(wind.x,.021*wave,wind.y);
      gl_Position=projectionMatrix*mvPosition;`
      );
    shader.fragmentShader =
      'uniform float uNight,uDusk;\n' +
      shader.fragmentShader.replace(
        '#include <tonemapping_fragment>',
        `
      gl_FragColor.rgb+=diffuseColor.rgb*(.38+.19*uDusk-.33*uNight);
      #include <tonemapping_fragment>`
      );
  };
  const bark = coating(0xffffff, 0.93, 0);
  function branch(a, b, diameter, tint) {
    wood.beam(a.toArray(), b.toArray(), diameter, tint, bark);
  }
  for (const [x, z, h] of [
    [-20, 10, 6.2],
    [-24, 5, 5.8],
    [-29, -2, 7.1],
    [-31, -8, 4.2],
    [19, -23, 6.3],
    [28, -32, 6.8],
    [-38, -40, 7.4],
    [37, -61, 7.5],
    [-31, -77, 7.4],
    [53, -53, 8.4],
  ]) {
    const y = land.height(x, z),
      root = V3(x, y - 0.12, z);
    const top = root.clone().add(V3(0.5, h * 0.89, 0.47));
    branch(root, top, h * 0.021, 0xaba795);
    for (let j = 0; j < 13; j++) {
      const a = j * 2.4 + rng() * 0.51;
      const u = 0.32 + (0.58 * j) / 13;
      const p = root.clone().lerp(top, u);
      const length = (1.3 + rng()) * (0.25 + 1.24 * (1 - u)) * h * 0.29;
      const q = p.clone().add(V3(Math.cos(a) * length, h * (0.12 + 0.11 * rng()), Math.sin(a) * length));
      branch(p, q, h * 0.009 * (1 - u * 0.7), 0x655032);
      for (let k = 0; k < 7; k++) {
        const angle = a + k * 0.86;
        const r = q.clone().lerp(p, rng() * 0.54);
        const end = r.clone().add(V3(Math.sin(angle) * 0.83, 0.23 + rng() * 0.74, Math.cos(angle) * 0.83));
        branch(r, end, 0.017, 0x53412b);
        for (let i = 0; i < 31; i++) {
          const angle = i * 2.4 + rng() * 0.61;
          const v = end.clone().lerp(r, rng() * 0.88);
          v.x += (rng() - 0.5) * 0.61;
          v.y += (rng() - 0.5) * 0.52;
          v.z += (rng() - 0.5) * 0.61;
          const l = 0.17 + rng() * 0.19;
          const color = [0x89b946, 0x739d35, 0xa0b742, 0x4c843e, 0xaccb56, 0x80a547][Math.floor(rng() * 6)];
          leaves.shape(leaf, mat, color, v.x, v.y, v.z, l, l, l, [rng() * 0.8 - 0.5, angle, rng() * 0.81]);
        }
      }
    }
    wood.shade(x, z, 6, 6, Math.max(0.012, y + 0.012));
  }
  wood.flush();
  leaves.flush();
  return tree;
}

function floatingSeeds(parent, env) {
  const random = randomStream(316);
  const geo = new THREE.BufferGeometry();
  const seeds = [];
  for (let i = 0; i < 580; i++) seeds.push(random() * 62 - 36, random() * 7, random() * 48 - 24);
  geo.setAttribute('position', new THREE.Float32BufferAttribute(seeds, 3));
  const mat = new THREE.ShaderMaterial({
    uniforms: env,
    transparent: true,
    depthWrite: false,
    vertexShader: `
      uniform vec2 uWind;
      uniform float uTime,uWindStrength;
      varying float opacity;
      void main(){
        vec3 p=position;
        float phase=position.x*1.34+position.z;
        p.xz=mod(p.xz+uWind*(.31+uWindStrength)*uTime+vec2(37.,24.),vec2(62.,48.))-vec2(37.,24.);
        p.y+=.61*sin(.96*uTime+phase)+.24*cos(1.34*uTime+position.z);
        vec4 v=viewMatrix*vec4(p,1.);
        gl_Position=projectionMatrix*v;
        gl_PointSize=clamp(35./max(.1,-v.z),1.,6.);
        opacity=(.35+.3*sin(phase+uTime*1.45))*(1.-smoothstep(7.,31.,-v.z));
      }`,
    fragmentShader: `
      varying float opacity;
      uniform float uNight;
      void main(){
        vec2 p=gl_PointCoord-.5;
        gl_FragColor=vec4(1.,.946,.71,opacity*(1.-.71*uNight)*exp(-12.*dot(p,p)));
      }`,
  });
  const cloud = new THREE.Points(geo, mat);
  parent.add(cloud);
  return cloud;
}

async function createMeadow(parent, env, quality) {
  const [earth, rock, normal] = await Promise.all([
    readTexture('earth.webp'),
    readTexture('rock.webp'),
    readTexture('rock-normal.webp', false),
  ]);
  const maps = { earth, rock, normal, grass: grassSurface() };
  const land = meadowRelief();
  env.uWind = { value: new THREE.Vector2(1, 0) };
  env.uWindStrength = { value: 1 };
  maps.shade = mountainPines(parent, env, land);
  grassland(parent, env, land, maps);
  creek(parent, env, land);
  meadowStones(parent, land, maps);
  const blades = bladeField(parent, env, land, quality);
  const fullCount = blades.geometry.instanceCount;
  const flowers = wildflowers(parent, env, land);
  const seeds = floatingSeeds(parent, env);
  birchGrove(parent, env, land);
  return {
    update(episode, cam, level) {
      const wind = episode.wind_vec;
      const speed = Math.hypot(wind[0], wind[1]);
      if (speed > 0.001) env.uWind.value.set(wind[0] / speed, -wind[1] / speed);
      env.uWindStrength.value = 0.19 + speed * 0.31;
      blades.visible = cam.position.y < 29;
      const density = level === 'low' ? 0.17 : level === 'medium' ? 0.56 : 1;
      blades.geometry.instanceCount = Math.floor(fullCount * density);
      flowers.visible = cam.position.y < 28 && level !== 'low';
      seeds.visible = cam.position.y < 13 && level !== 'low';
    },
  };
}
