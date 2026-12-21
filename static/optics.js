'use strict';

// A single renderer owns the depth buffer, reflection map and all camera views.
// All post passes read the display-referred output from Three r128.
function createOptics(renderer, scene, weather, quality) {
  const full = new THREE.Scene(),
    ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
  full.add(screen);
  screen.frustumCulled = false;
  const vs = `varying vec2 texCoord;
    void main(){texCoord=uv;gl_Position=vec4(position.xy,0.,1.);}`;
  const pass = (fragmentShader, uniforms) =>
    new THREE.ShaderMaterial({
      uniforms,
      vertexShader: vs,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
      fragmentShader: 'varying vec2 texCoord;\n' + fragmentShader,
    });
  const msaa = renderer.capabilities.isWebGL2 && quality === 'high';
  const target = msaa ? new THREE.WebGLMultisampleRenderTarget(8, 8) : new THREE.WebGLRenderTarget(8, 8);
  if (msaa) target.samples = 4;
  target.texture.encoding = THREE.sRGBEncoding;
  target.depthTexture = new THREE.DepthTexture(8, 8, THREE.UnsignedIntType);
  const glowA = new THREE.WebGLRenderTarget(8, 8, { depthBuffer: false });
  const glowB = new THREE.WebGLRenderTarget(8, 8, { depthBuffer: false });
  const reduce = pass(
    `
    uniform sampler2D image;
    uniform vec2 pixel;
    vec3 light(vec2 uv) {
      vec3 c=texture2D(image,uv).rgb;
      return c*smoothstep(.66,1.,dot(c,vec3(.31,.54,.15)));
    }
    void main(){
      gl_FragColor=vec4(.25*(light(texCoord+pixel)+light(texCoord-pixel)
        +light(texCoord+pixel*vec2(1.,-1.))+light(texCoord-pixel*vec2(1.,-1.))),1.);
    }`,
    { image: { value: target.texture }, pixel: { value: new THREE.Vector2() } }
  );
  const gaussian = pass(
    `
    uniform sampler2D image;
    uniform vec2 stepUV;
    void main(){
      vec3 c=texture2D(image,texCoord).rgb*.227027;
      c+=(texture2D(image,texCoord+stepUV*1.3846).rgb+texture2D(image,texCoord-stepUV*1.3846).rgb)*.316216;
      c+=(texture2D(image,texCoord+stepUV*3.2307).rgb+texture2D(image,texCoord-stepUV*3.2307).rgb)*.07027;
      gl_FragColor=vec4(c,1.);
    }`,
    { image: { value: null }, stepUV: { value: new THREE.Vector2() } }
  );
  const u = {
    image: { value: target.texture },
    bloom: { value: glowA.texture },
    depths: { value: target.depthTexture },
    pixel: { value: new THREE.Vector2() },
    sunPos: { value: new THREE.Vector2() },
    sunVisibility: { value: 0 },
    focus: { value: 0 },
    nearPlane: { value: 0 },
    farPlane: { value: 0 },
    strength: { value: 1 },
    night: weather.uniforms.uNight,
    dusk: weather.uniforms.uDusk,
  };
  const finish = pass(
    `
    uniform sampler2D image, bloom, depths;
    uniform vec2 pixel,sunPos;
    uniform float nearPlane,farPlane,focus,strength,dusk,night,sunVisibility;
    float depth(vec2 uv) {
      float z=texture2D(depths,uv).r;
      return nearPlane/(1.-z*(1.-nearPlane/farPlane));
    }
    float hash(vec2 p) {
      return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));
    }
    // Ignore discontinuities beyond contact distance so a horizon or silhouette can't darken the sky.
    float cavity(vec2 delta,float z) {
      float a=(z-depth(texCoord+delta))/z;
      float b=(z-depth(texCoord-delta))/z;
      float curvature=clamp((a+b)*26.,0.,1.);
      return curvature*(1.-smoothstep(.019,.089,max(abs(a),abs(b))));
    }
    void main() {
      float z=depth(texCoord);
      vec2 uv=texCoord;
      vec2 centered=uv-.5;
      float aspect=pixel.y/pixel.x;
      float noise=hash(gl_FragCoord.xy);
      
      vec2 d=pixel*clamp(.007/pixel.y,3.,14.)*mix(.57,1.26,noise);
      float ao=0.;
      if(z<100.) {
        ao=cavity(vec2(d.x,0.),z)+cavity(vec2(0.,d.y),z)+cavity(d*.71,z)+cavity(d*vec2(.71,-.71),z);
        ao+=.65*(cavity(vec2(d.x*2.6,d.y),z)+cavity(vec2(-d.x,d.y*2.6),z));
      }
      vec3 c=texture2D(image,uv).rgb;
      float blur=strength*smoothstep(.28,.92,abs(1.-focus/z))*min(.00255/pixel.y,4.5);
      if(blur>.55){
        vec3 sampleSum=c;
        float count=1.;
        vec2 off=vec2(1.,0.);
        for(int i=0;i<12;i++){
          off=mat2(-.7374,.6755,-.6755,-.7374)*off;
          vec2 pt=uv+off*pixel*blur*sqrt((float(i)+.5)/12.);
          float f=smoothstep(.02,.48,abs(1.-focus/depth(pt)));
          vec3 sampleC=texture2D(image,pt).rgb;
          float w=f*(1.+1.8*smoothstep(.81,1.,sampleC.r));
          sampleSum+=sampleC*w;count+=w;
        }
        c=sampleSum/count;
      }
      c*=1.-min(.44,ao*.099);
      vec3 halo=texture2D(bloom,uv).rgb;
      c+=halo*(.116+.23*night);
      // Optical scattering is gated by the visible solar disc, including building occlusion.
      vec2 a=(uv-sunPos)*vec2(aspect,1.);
      if(sunVisibility>.0){
        float visible=smoothstep(400.,1600.,depth(sunPos));
        visible+=smoothstep(400.,1600.,depth(sunPos+vec2(.006,0.)));
        visible+=smoothstep(400.,1600.,depth(sunPos-vec2(.006,0.)));
        float energy=sunVisibility*(visible/3.);
        float scatter=exp(-length(a)*3.3)*.163+exp(-length(a)*7.)*.128;
        float streak=exp(-abs(a.y)*330.)*exp(-abs(a.x)*4.)*.071;
        vec2 ghost=(centered+(sunPos-.5)*.76)*vec2(aspect,1.);
        float flare=.043*(1.-smoothstep(.039,.063,length(ghost)));
        c+=(scatter+streak)*energy*vec3(1.,.72,.46)+flare*energy*vec3(.38,.92,1.);
      }
      float luma=dot(c,vec3(.244,.66,.096));
      c=mix(vec3(luma),c,.915-.085*night);
      c+=(c-.47)*(.116-.09*night);
      c+=vec3(.028,.048,.061)*(1.-smoothstep(.06,.52,luma));
      c+=dusk*vec3(.036,.004,-.033)*smoothstep(.32,.83,luma);
      c*=vec3(.988,.984,.982);
      c-=.085*max(c-.81,0.);
      c=clamp(c,0.,1.);
      float edge=dot(centered,centered);
      c*=1.-.56*smoothstep(.06,.59,edge);
      c+=(noise-.5)*.021;
      gl_FragColor=vec4(c,1.);
    }`,
    u
  );
  function blit(material, dest) {
    screen.material = material;
    renderer.setRenderTarget(dest);
    renderer.render(full, ortho);
  }
  function render(cam, x, y, w, h, focus, amount) {
    const ratio = renderer.getPixelRatio();
    const W = Math.floor(w * ratio),
      H = Math.floor(h * ratio);
    if (!W || !H) return;
    if (quality === 'low') {
      renderer.setScissorTest(true);
      renderer.setViewport(x, y, w, h);
      renderer.setScissor(x, y, w, h);
      renderer.render(scene, cam);
      renderer.setScissorTest(false);
      return;
    }
    target.setSize(W, H);
    const bw = Math.ceil(W / 4),
      bh = Math.ceil(H / 4);
    glowA.setSize(bw, bh);
    glowB.setSize(bw, bh);
    renderer.setRenderTarget(target);
    renderer.render(scene, cam);
    reduce.uniforms.pixel.value.set(1 / W, 1 / H);
    blit(reduce, glowA);
    for (const step of [1, 2.66]) {
      gaussian.uniforms.stepUV.value.set(step / bw, 0);
      gaussian.uniforms.image.value = glowA.texture;
      blit(gaussian, glowB);
      gaussian.uniforms.stepUV.value.set(0, step / bh);
      gaussian.uniforms.image.value = glowB.texture;
      blit(gaussian, glowA);
    }
    u.pixel.value.set(1 / W, 1 / H);
    u.nearPlane.value = cam.near;
    u.farPlane.value = cam.far;
    u.focus.value = focus;
    u.strength.value = amount;
    const sun = weather.uniforms.uSun.value.clone().multiplyScalar(1000).add(cam.position).project(cam);
    u.sunPos.value.set(0.5 + sun.x * 0.5, 0.5 + sun.y * 0.5);
    u.sunVisibility.value =
      sun.z > 1 ? 0 : (1 - smooth(0.88, 1, Math.max(Math.abs(sun.x), Math.abs(sun.y)))) * (1 - u.night.value);
    renderer.setViewport(x, y, w, h);
    renderer.setScissor(x, y, w, h);
    renderer.setScissorTest(true);
    blit(finish, null);
    renderer.setScissorTest(false);
  }
  return {
    render,
    dispose() {
      [target, glowA, glowB, reduce, gaussian, finish, screen.geometry].forEach((obj) => obj.dispose());
    },
  };
}
