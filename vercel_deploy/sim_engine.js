// Pure-JS Real-Time 6-DOF UAV Interception Physics + Bayesian Intent + CBF + 56KB INT8 Residual RL Engine
// Runs our real trained PyTorch MLP actors (22->96->96->3 & 30->96->96->3) directly in the browser (<0.08ms/step)!

const GOALS_MGO = [[-11.0, 2.0, 6.0], [0.0, 7.5, 6.0], [11.0, 2.0, 6.0]];
const OBS_MGO = [[-5.5, -4.5, 1.9, 13.5], [5.5, -4.5, 1.9, 13.5], [0.0, 0.5, 1.7, 13.0]];

const ROBUSTNESS_DATA = {
  n_episodes_per_point: 128,
  winds: [0.0, 1.5, 3.0, 4.5, 6.0],
  noises: [0.5, 1.0, 1.5, 2.0, 2.5],
  wind_curves: {
    ResidualRL: { cap: [99.2, 98.4, 95.3, 96.1, 96.9], fov: [89.0, 88.5, 88.8, 88.5, 88.8] },
    PIP:        { cap: [49.2, 46.9, 54.7, 55.5, 53.1], fov: [20.3, 18.9, 20.8, 22.3, 21.6] },
    APN:        { cap: [37.5, 37.5, 32.8, 37.5, 36.7], fov: [21.7, 21.5, 19.2, 20.6, 20.4] }
  },
  noise_curves: {
    ResidualRL: { cap: [94.5, 98.4, 96.9, 99.2, 99.2], fov: [87.6, 88.9, 90.8, 92.1, 93.9] },
    PIP:        { cap: [49.2, 52.3, 54.7, 58.6, 52.3], fov: [21.4, 21.7, 22.6, 22.4, 19.7] },
    APN:        { cap: [37.5, 34.4, 40.6, 48.4, 35.9], fov: [21.6, 19.9, 20.7, 23.4, 21.1] }
  }
};

// Seeded deterministic PRNG (Mulberry32 + Box-Muller Gaussian)
function makeRng(seed) {
  let a = (seed * 2654435761) >>> 0;
  function rand() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  function uniform(lo, hi) { return lo + rand() * (hi - lo); }
  function randint(lo, hi) { return lo + Math.floor(rand() * (hi - lo)); }
  function randn() {
    const u1 = Math.max(1e-7, rand()), u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
  return { rand, uniform, randint, randn };
}

// Decode INT8 quantized MLP weights from base64 once and run blazing-fast Float32 forward pass
let _decodedNets = null;
function decodeWeights(rawJson) {
  const nets = {};
  for (const key of ['gen', 'mgo']) {
    nets[key] = rawJson[key].map(L => {
      const bin = atob(L.w);
      const outD = L.s[0], inD = L.s[1];
      const w = new Float32Array(outD * inD);
      for (let i = 0; i < w.length; i++) {
        let v = bin.charCodeAt(i);
        if (v > 127) v -= 256;
        w[i] = v * L.ws;
      }
      return { outD, inD, w, b: Float32Array.from(L.b) };
    });
  }
  return nets;
}

function mlpForward(net, obs) {
  let x = obs;
  for (let li = 0; li < net.length; li++) {
    const { outD, inD, w, b } = net[li];
    const y = new Float32Array(outD);
    for (let o = 0; o < outD; o++) {
      let s = b[o], base = o * inD;
      for (let i = 0; i < inD; i++) s += w[base + i] * x[i];
      y[o] = li < 2 ? Math.tanh(s) : s;
    }
    x = y;
  }
  return x;
}

const vAdd = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const vSub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const vMul = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
const vNorm = a => Math.hypot(a[0], a[1], a[2]);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
function toLocal(v, yaw) { const c = Math.cos(yaw), s = Math.sin(yaw); return [v[0]*s - v[1]*c, v[0]*c + v[1]*s, v[2]]; }
function fromLocal(v, yaw) { const c = Math.cos(yaw), s = Math.sin(yaw); return [v[0]*s + v[1]*c, -v[0]*c + v[1]*s, v[2]]; }

function computePip(pTgt, vTgt, pOwn, goal, vmax, nPts = 29) {
  const distG = vNorm(vSub(goal, pTgt));
  const spd = clamp(vNorm(vTgt), 2.5, 11.5);
  const turnLen = Math.min(0.36 * distG, 1.35 * spd);
  const c1 = vAdd(pTgt, vMul(vTgt, turnLen / spd));
  const c2 = vAdd(goal, vMul(vSub(pTgt, goal), 0.25));
  const pts = [], tTgt = [0];
  let arc = 0;
  for (let i = 0; i < nPts; i++) {
    const u = i / (nPts - 1), r = 1 - u;
    const p = [0, 1, 2].map(k => r*r*r*pTgt[k] + 3*r*r*u*c1[k] + 3*r*u*u*c2[k] + u*u*u*goal[k]);
    pts.push(p);
    if (i > 0) { arc += vNorm(vSub(p, pts[i-1])); tTgt.push(arc / spd); }
  }
  const tArr = tTgt[nPts - 1];
  let bestK = 0, bestSlack = -1e9, chosenK = -1;
  for (let i = 0; i < nPts - 1; i++) {
    const slack = tTgt[i] - vNorm(vSub(pts[i], pOwn)) / vmax;
    if (slack > bestSlack) { bestSlack = slack; bestK = i; }
    if (chosenK < 0 && slack >= 0) chosenK = i;
  }
  const k = chosenK >= 0 ? chosenK : bestK;
  const pStar = pts[k], tStar = tTgt[k];
  const toS = vSub(pStar, pOwn), dn = vNorm(toS) + 1e-8;
  return { pip: pStar, tEq: tStar, tArr, baseVel: vMul(toS, vmax / dn) };
}

function cbfFilter(vCmd, ownPos) {
  let vx = vCmd[0], vy = vCmd[1], vz = vCmd[2];
  for (const [ox, oy, rad, hObs] of OBS_MGO) {
    if (ownPos[2] >= hObs + 0.6) continue;
    const dx = ownPos[0] - ox, dy = ownPos[1] - oy, dxy = Math.hypot(dx, dy) + 1e-6;
    const clr = dxy - (rad + 0.65);
    if (clr >= 2.4) continue;
    const nx = dx / dxy, ny = dy / dxy;
    const vRad = vx * nx + vy * ny;
    const minVR = -1.6 * Math.max(0, clr) + 2.2 * Math.max(0, -clr + 0.35);
    const push = Math.max(0, minVR - vRad);
    const tx = -ny, ty = nx;
    const tSign = (vx * tx + vy * ty + 1e-4) >= 0 ? 1 : -1;
    vx += push * nx + 0.55 * push * tSign * tx;
    vy += push * ny + 0.55 * push * tSign * ty;
  }
  return [vx, vy, vz];
}

function nearestObsInfo(pos) {
  let minC = 1e9, bestV = [0, 0, 0];
  for (const [ox, oy, rad, ho] of OBS_MGO) {
    const dx = ox - pos[0], dy = oy - pos[1], dxy = Math.hypot(dx, dy) + 1e-6;
    let clr = dxy - rad;
    if (pos[2] > ho + 0.8) clr += 12.0;
    if (clr < minC) { minC = clr; bestV = [dx, dy, ho - pos[2]]; }
  }
  return { vec: bestV, clr: minC };
}

async function runBrowserSim({ scenario, method, wind, noise, seed }) {
  if (!_decodedNets) {
    const r = await fetch('./weights_int8.json');
    _decodedNets = decodeWeights(await r.json());
  }
  const t0Perf = performance.now();
  const rng = makeRng(seed);
  const DT = 0.05, MAX_STEPS = 160, G = 9.81, R_CAP = 1.35, R_GOAL = 2.0;
  const STEREO_FB = 640 * 0.22, DISP_STD = 0.65, ANG_STD = 0.0035;
  const YAW_MAX = 165 * Math.PI / 180, FOV_H = 40 * Math.PI / 180, TAU_ATT = 0.11;
  const isMgo = (scenario === 'multi_goal_obs');

  let vMax = isMgo ? rng.uniform(14.0, 16.0) : 14.5;
  let aMax = isMgo ? rng.uniform(15.5, 19.5) : 16.5;
  let tauV = isMgo ? rng.uniform(0.26, 0.48) : 0.38;
  const camMountUp = (isMgo ? 16 : (scenario === 'high_to_low' ? 14 : 15)) * Math.PI / 180;
  const fovV = (isMgo ? 24 : (scenario === 'high_to_low' ? 24 : 23)) * Math.PI / 180;
  const wAng = (seed * (isMgo ? 1.17 : 0.93)) % (2 * Math.PI);
  const windVec = [wind * Math.cos(wAng), wind * Math.sin(wAng), 0.0];

  let ownPos, tgtPos, tgtSpd, goals, trueIdx = 0, decoyIdx = 0, switchStep = 999;
  let weaveAmp = 0, weaveFreq = 1.5, weavePhase = 0, turnBias = 0;

  if (isMgo) {
    goals = GOALS_MGO;
    ownPos = [rng.uniform(-3, 3), rng.uniform(-15.5, -12.5), rng.uniform(3.2, 7.5)];
    tgtPos = [rng.uniform(-10, 10), rng.uniform(19.5, 24.5), rng.uniform(7.5, 10.5)];
    tgtSpd = rng.uniform(6.5, 8.0);
    trueIdx = rng.randint(0, 3);
    decoyIdx = (trueIdx + rng.randint(1, 3)) % 3;
    switchStep = rng.randint(18, 36);
  } else {
    goals = [[0, 0, 6]];
    const bh = rng.uniform(-Math.PI, Math.PI), or = rng.uniform(13, 17);
    const tAz = rng.uniform(-0.75, 0.75), tr = rng.uniform(17.5, 23);
    ownPos = [-or * Math.cos(bh), -or * Math.sin(bh), scenario === 'low_to_high' ? rng.uniform(2.5, 4.5) : rng.uniform(10.5, 13.5)];
    tgtPos = [tr * Math.cos(bh + tAz), tr * Math.sin(bh + tAz), scenario === 'low_to_high' ? rng.uniform(8.5, 11.5) : rng.uniform(5.0, 7.5)];
    tgtSpd = rng.uniform(6.4, 8.2);
    weaveAmp = rng.uniform(1.6, 3.6); weaveFreq = rng.uniform(1.0, 2.0);
    weavePhase = rng.uniform(0, 2 * Math.PI); turnBias = rng.uniform(-2.5, 2.5);
  }

  let ownVel = [0, 0, 0], ownPitch = 0, ownRoll = 0;
  const initG = goals[isMgo ? decoyIdx : 0];
  const tg0 = vSub(initG, tgtPos);
  let tgtVel = vMul(tg0, tgtSpd / (vNorm(tg0) + 1e-8));
  const rel0 = vSub(tgtPos, ownPos);
  let ownYaw = Math.atan2(rel0[1], rel0[0]);
  const r0 = vNorm(rel0), sig0 = noise * (r0 * r0 / STEREO_FB) * DISP_STD;
  let estPos = vAdd(ownPos, vMul(rel0, Math.max(1.5, r0 + rng.randn() * sig0) / (r0 + 1e-8)));
  let estVel = isMgo ? [rng.randn()*1.6, -7.0 + rng.randn()*1.6, -0.3 + rng.randn()*1.6] : vAdd(vMul(vSub(goals[0], estPos), 7.0 / (vNorm(vSub(goals[0], estPos)) + 1e-8)), [rng.randn()*2, rng.randn()*2, rng.randn()*2]);
  let estSig = sig0, belief = isMgo ? [1/3, 1/3, 1/3] : [1.0], blindSteps = 0;

  const expGoal = () => isMgo ? [0, 1, 2].map(k => belief[0]*goals[0][k] + belief[1]*goals[1][k] + belief[2]*goals[2][k]) : goals[0];
  let pipObj = computePip(estPos, estVel, ownPos, expGoal(), vMax);

  const frames = [];
  let fovC = 0, stepsC = 0, outcome = 'timeout', inferCalls = 0, inferMs = 0;

  for (let step = 0; step < MAX_STEPS; step++) {
    // 1. Build causal observation & compute command
    let vCmd, useCbf = false;
    if (method === 'APN') {
      const rp = vSub(estPos, ownPos), rv = vSub(estVel, ownVel), rn = vNorm(rp) + 1e-6;
      const los = vMul(rp, 1 / rn);
      if (isMgo) { vCmd = vMul(los, vMax); }
      else {
        const dot = rv[0]*los[0] + rv[1]*los[1] + rv[2]*los[2];
        const vp = [rv[0]-dot*los[0], rv[1]-dot*los[1], rv[2]-dot*los[2]];
        vCmd = [los[0]*vMax + 2.8*vp[0], los[1]*vMax + 2.8*vp[1], los[2]*vMax + 2.8*vp[2]];
      }
    } else if (method === 'PIP') {
      if (isMgo) {
        const topIdx = belief[0] >= belief[1] && belief[0] >= belief[2] ? 0 : (belief[1] >= belief[2] ? 1 : 2);
        const pAim = vAdd(estPos, vMul(vSub(goals[topIdx], estPos), 0.55));
        const vec = vSub(pAim, ownPos);
        vCmd = vMul(vec, vMax / (vNorm(vec) + 1e-8));
      } else {
        vCmd = pipObj.baseVel.slice();
      }
    } else {
      // REAL TRAINED 56KB RESIDUAL RL NEURAL NETWORK INFERENCE!
      const estRel = vSub(estPos, ownPos), ehd = Math.hypot(estRel[0], estRel[1]) + 1e-8;
      const eAz = Math.atan2(estRel[1], estRel[0]);
      const eAzErr = Math.atan2(Math.sin(eAz - ownYaw), Math.cos(eAz - ownYaw));
      const eElErr = Math.atan2(estRel[2], ehd) - (camMountUp - ownPitch);

      const relLoc = vMul(toLocal(estRel, ownYaw), 1 / 25);
      const rvLoc  = vMul(toLocal(vSub(estVel, ownVel), ownYaw), 1 / vMax);
      const pipLoc = vMul(toLocal(vSub(pipObj.pip, ownPos), ownYaw), 1 / 25);
      const bvLoc  = vMul(toLocal(pipObj.baseVel, ownYaw), 1 / vMax);
      const ovLoc  = vMul(toLocal(ownVel, ownYaw), 1 / vMax);

      let obs;
      if (isMgo) {
        const oi = nearestObsInfo(ownPos);
        const ovL = toLocal(oi.vec, ownYaw).map(v => clamp(v / 10, -2, 2));
        const ent = -(belief.reduce((s, b) => s + b * Math.log(Math.max(1e-6, b)), 0)) / Math.log(3);
        obs = Float32Array.from([
          ...relLoc, ...rvLoc, ...pipLoc, ...bvLoc, ...ovLoc, ...belief, ...ovL,
          clamp(estSig / 5, 0, 2), clamp((pipObj.tArr - pipObj.tEq) / 3, -1.5, 1.5),
          ownPitch / 0.8, ownRoll / 0.8, clamp(eElErr / fovV, -2.5, 2.5),
          clamp(eAzErr / FOV_H, -2.5, 2.5), clamp(blindSteps / 10, 0, 2), ent, clamp(oi.clr / 5, -0.5, 2)
        ]);
      } else {
        obs = Float32Array.from([
          ...relLoc, ...rvLoc, ...pipLoc, ...bvLoc, ...ovLoc,
          clamp(estSig / 5, 0, 2), clamp((pipObj.tArr - pipObj.tEq) / 3, -1.5, 1.5),
          ownPitch / 0.8, ownRoll / 0.8, clamp(eElErr / fovV, -2.5, 2.5),
          clamp(eAzErr / FOV_H, -2.5, 2.5), clamp(blindSteps / 10, 0, 2)
        ]);
      }
      const ti = performance.now();
      const raw = mlpForward(_decodedNets[isMgo ? 'mgo' : 'gen'], obs);
      inferMs += (performance.now() - ti); inferCalls++;
      const resW = fromLocal([Math.tanh(raw[0]), Math.tanh(raw[1]), Math.tanh(raw[2])], ownYaw);
      vCmd = vAdd(pipObj.baseVel, vMul(resW, 0.85 * vMax));
      useCbf = isMgo;
    }

    if (useCbf) vCmd = cbfFilter(vCmd, ownPos);
    const cn = vNorm(vCmd) + 1e-8;
    if (cn > vMax) vCmd = vMul(vCmd, vMax / cn);

    // 2. 6-DOF Quadrotor Dynamics + Wind Gusts + Pitch/Roll Tilt
    const tSec = (step + 1) * DT;
    const gust = vMul(windVec, 1 + 0.25 * Math.sin(2.05 * tSec));
    const drag = vMul(vSub(ownVel, gust), 0.12);
    let desAcc = vMul(vSub(vCmd, ownVel), 1 / tauV);
    const an = vNorm(desAcc) + 1e-8;
    const acc = an > aMax ? vMul(desAcc, aMax / an) : desAcc;
    const netAcc = vSub(acc, vMul(drag, 0.35));
    ownVel = vAdd(ownVel, vMul(netAcc, DT));
    ownPos = vAdd(ownPos, vMul(ownVel, DT));
    if (ownPos[2] < 0.8) ownPos[2] = 0.8;

    const er = vSub(estPos, ownPos), dYaw = Math.atan2(er[1], er[0]);
    const dy = Math.atan2(Math.sin(dYaw - ownYaw), Math.cos(dYaw - ownYaw));
    ownYaw += clamp(dy, -YAW_MAX * DT, YAW_MAX * DT);

    const thr = vAdd(acc, drag); thr[2] = Math.max(2.5, thr[2] + G);
    const lThr = toLocal(thr, ownYaw);
    const alA = DT / (TAU_ATT + DT);
    ownPitch = (1 - alA) * ownPitch + alA * Math.atan2(lThr[1], lThr[2]);
    ownRoll  = (1 - alA) * ownRoll  + alA * Math.atan2(lThr[0], lThr[2]);

    // 3. Target UAV Dynamics
    if (isMgo) {
      const ag = goals[step >= switchStep ? trueIdx : decoyIdx];
      const toG = vSub(ag, tgtPos);
      let dtv = vMul(toG, tgtSpd / (vNorm(toG) + 1e-8));
      for (const [ox, oy, rad, ho] of OBS_MGO) {
        if (tgtPos[2] < ho + 0.5) {
          const dx = tgtPos[0] - ox, dy = tgtPos[1] - oy, dxy = Math.hypot(dx, dy) + 1e-6;
          if (dxy < rad + 2.2) { const p = (rad + 2.2 - dxy) * 3.5; dtv[0] += p * dx / dxy; dtv[1] += p * dy / dxy; }
        }
      }
      dtv = vMul(dtv, tgtSpd / (vNorm(dtv) + 1e-8));
      tgtVel = vAdd(vMul(tgtVel, 0.84), vMul(dtv, 0.16));
    } else {
      const toG = vSub(goals[0], tgtPos), dG = vNorm(toG) + 1e-8, dirG = vMul(toG, 1 / dG);
      const pn = Math.hypot(dirG[0], dirG[1]) + 1e-8, perp = [-dirG[1] / pn, dirG[0] / pn, 0];
      const taper = clamp((dG - 2) / 14, 0, 1);
      const lat = taper * (turnBias + weaveAmp * Math.cos(weaveFreq * tSec + weavePhase));
      const rv = [dirG[0]*tgtSpd + perp[0]*lat, dirG[1]*tgtSpd + perp[1]*lat, dirG[2]*tgtSpd + 0.65*taper*Math.sin(1.4*tSec + weavePhase)];
      tgtVel = vMul(rv, tgtSpd / (vNorm(rv) + 1e-8));
    }
    tgtPos = vAdd(tgtPos, vMul(tgtVel, DT));

    // 4. Rigid Nose-Camera FoV + Stereo Depth Noise + Bayesian Belief Update
    const tr = vSub(tgtPos, ownPos), trueR = vNorm(tr), hd = Math.hypot(tr[0], tr[1]) + 1e-8;
    const tAz = Math.atan2(tr[1], tr[0]), azErr = Math.atan2(Math.sin(tAz - ownYaw), Math.cos(tAz - ownYaw));
    const elErr = Math.atan2(tr[2], hd) - (camMountUp - ownPitch);
    const inFov = Math.abs(azErr) <= FOV_H && Math.abs(elErr) <= fovV;
    const detected = inFov && (rng.rand() > 0.05);

    const predP = vAdd(estPos, vMul(estVel, DT));
    const sigR = noise * (trueR * trueR / STEREO_FB) * DISP_STD;
    if (detected) {
      const los = vMul(tr, 1 / (trueR + 1e-8));
      const lm = [los[0] + rng.randn()*noise*ANG_STD, los[1] + rng.randn()*noise*ANG_STD, los[2] + rng.randn()*noise*ANG_STD];
      const lmn = vNorm(lm) + 1e-8;
      const rM = Math.max(1.0, trueR + rng.randn() * sigR);
      const mPos = vAdd(ownPos, vMul(lm, rM / lmn));
      const kp = clamp(0.68 / (1 + 0.32 * sigR), 0.14, 0.72);
      const kv = clamp(0.28 / (1 + 0.45 * sigR), 0.04, 0.32);
      const inn = vSub(mPos, predP);
      estPos = vAdd(predP, vMul(inn, kp));
      estVel = [0, 1, 2].map(k => clamp(0.985 * estVel[k] + (kv / DT) * inn[k], -14, 14));
      estSig = sigR;
    } else {
      estPos = predP;
      estVel = vMul(estVel, 0.98);
      estSig = Math.min(10.0, estSig + 0.55);
    }
    blindSteps = inFov ? 0 : blindSteps + 1;

    if (isMgo) {
      const vn = vNorm(estVel) + 1e-6, vd = vMul(estVel, 1 / vn);
      const logP = [0, 1, 2].map(k => {
        const df = vSub(goals[k], estPos), dist = vNorm(df) + 1e-6;
        const cosA = (df[0]*vd[0] + df[1]*vd[1] + df[2]*vd[2]) / dist;
        return 0.86 * Math.log(Math.max(1e-4, belief[k])) + 0.35 * (3.2 * cosA - 0.04 * dist);
      });
      const mx = Math.max(...logP), ex = logP.map(v => Math.exp(v - mx)), sm = ex[0] + ex[1] + ex[2];
      belief = [ex[0] / sm, ex[1] / sm, ex[2] / sm];
    }

    pipObj = computePip(estPos, estVel, ownPos, expGoal(), vMax);

    const sep = vNorm(vSub(tgtPos, ownPos));
    const collided = isMgo && OBS_MGO.some(([ox, oy, rad, ho]) => ownPos[2] < ho && Math.hypot(ownPos[0] - ox, ownPos[1] - oy) < rad + 0.35);
    const captured = !collided && sep <= R_CAP;
    const breached = !collided && !captured && vNorm(vSub(tgtPos, goals[trueIdx])) <= R_GOAL;

    fovC += inFov ? 1 : 0; stepsC++;
    frames.push({
      own: ownPos.slice(), own_vel: ownVel.slice(), tgt: tgtPos.slice(), tgt_vel: tgtVel.slice(),
      est: estPos.slice(), pip: pipObj.pip.slice(), yaw: ownYaw,
      pitch: ownPitch * 180 / Math.PI, roll: ownRoll * 180 / Math.PI,
      in_fov: inFov, sep, sigma: estSig, t_eq: pipObj.tEq, belief: belief.slice()
    });
    if (collided) { outcome = 'collided'; break; }
    if (captured) { outcome = 'captured'; break; }
    if (breached) { outcome = 'goal_breached'; break; }
  }

  return {
    scenario, method, outcome,
    fov_keep_pct: Math.round(1000 * fovC / Math.max(1, stepsC)) / 10,
    min_sep_m: Math.round(Math.min(...frames.map(f => f.sep)) * 100) / 100,
    goals, true_goal_idx: trueIdx, decoy_goal_idx: decoyIdx,
    obstacles: isMgo ? OBS_MGO : [],
    fov_v_deg: Math.round(fovV * 1800 / Math.PI) / 10,
    fov_h_deg: 40.0,
    cam_mount_up_deg: Math.round(camMountUp * 1800 / Math.PI) / 10,
    wind_vec: windVec, dt: DT, frames,
    browser_infer_ms: inferCalls ? +(inferMs / inferCalls).toFixed(3) : 0,
    total_sim_ms: +(performance.now() - t0Perf).toFixed(1)
  };
}
