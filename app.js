const toggleBtn = document.getElementById("toggle");
const resetBtn = document.getElementById("reset");
const measNoiseInput = document.getElementById("measNoise");
const procNoiseInput = document.getElementById("procNoise");
const agilityInput = document.getElementById("agility");
const statusEl = document.getElementById("status");
const metricsEl = document.getElementById("metrics");
const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");

let running = true;

const target = {
  x: canvas.width * 0.25,
  y: canvas.height * 0.4,
  vx: 120,
  vy: 80,
};

const trailTrue = [];
const trailMeas = [];
const trailEst = [];

const kf = {
  x: [target.x, target.y, 0, 0],
  P: [
    [300, 0, 0, 0],
    [0, 300, 0, 0],
    [0, 0, 300, 0],
    [0, 0, 0, 300],
  ],
};

function cloneMatrix(m) {
  return m.map((r) => [...r]);
}

function matMul(A, B) {
  const r = Array.from({ length: A.length }, () => Array(B[0].length).fill(0));
  for (let i = 0; i < A.length; i += 1) {
    for (let k = 0; k < B.length; k += 1) {
      for (let j = 0; j < B[0].length; j += 1) {
        r[i][j] += A[i][k] * B[k][j];
      }
    }
  }
  return r;
}

function matVecMul(A, v) {
  return A.map((row) => row.reduce((sum, val, i) => sum + val * v[i], 0));
}

function matAdd(A, B) {
  return A.map((row, i) => row.map((v, j) => v + B[i][j]));
}

function matSub(A, B) {
  return A.map((row, i) => row.map((v, j) => v - B[i][j]));
}

function transpose(A) {
  return A[0].map((_, c) => A.map((row) => row[c]));
}

function inv2(M) {
  const det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
  if (Math.abs(det) < 1e-9) return [[1, 0], [0, 1]];
  return [
    [M[1][1] / det, -M[0][1] / det],
    [-M[1][0] / det, M[0][0] / det],
  ];
}

function randn() {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function pushTrail(arr, pt, max = 140) {
  arr.push(pt);
  if (arr.length > max) arr.shift();
}

function reset() {
  target.x = canvas.width * 0.25;
  target.y = canvas.height * 0.4;
  target.vx = 120;
  target.vy = 80;

  kf.x = [target.x, target.y, 0, 0];
  kf.P = [
    [300, 0, 0, 0],
    [0, 300, 0, 0],
    [0, 0, 300, 0],
    [0, 0, 0, 300],
  ];

  trailTrue.length = 0;
  trailMeas.length = 0;
  trailEst.length = 0;
}

function updateTarget(dt) {
  const agility = Number(agilityInput.value) / 100;
  target.vx += randn() * agility * 8;
  target.vy += randn() * agility * 8;

  const speed = Math.hypot(target.vx, target.vy);
  if (speed > 260) {
    target.vx *= 260 / speed;
    target.vy *= 260 / speed;
  }

  target.x += target.vx * dt;
  target.y += target.vy * dt;

  if (target.x < 20 || target.x > canvas.width - 20) target.vx *= -1;
  if (target.y < 20 || target.y > canvas.height - 20) target.vy *= -1;

  target.x = Math.max(20, Math.min(canvas.width - 20, target.x));
  target.y = Math.max(20, Math.min(canvas.height - 20, target.y));
}

function kalmanStep(dt, z) {
  const q = Number(procNoiseInput.value);
  const r = Number(measNoiseInput.value);

  const F = [
    [1, 0, dt, 0],
    [0, 1, 0, dt],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
  const H = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
  ];
  const Q = [
    [q, 0, 0, 0],
    [0, q, 0, 0],
    [0, 0, q * 2, 0],
    [0, 0, 0, q * 2],
  ];
  const R = [
    [r * r, 0],
    [0, r * r],
  ];

  kf.x = matVecMul(F, kf.x);
  kf.P = matAdd(matMul(matMul(F, kf.P), transpose(F)), Q);

  const y = [
    z[0] - (H[0][0] * kf.x[0] + H[0][1] * kf.x[1] + H[0][2] * kf.x[2] + H[0][3] * kf.x[3]),
    z[1] - (H[1][0] * kf.x[0] + H[1][1] * kf.x[1] + H[1][2] * kf.x[2] + H[1][3] * kf.x[3]),
  ];

  const S = matAdd(matMul(matMul(H, kf.P), transpose(H)), R);
  const K = matMul(matMul(kf.P, transpose(H)), inv2(S));

  kf.x = [
    kf.x[0] + K[0][0] * y[0] + K[0][1] * y[1],
    kf.x[1] + K[1][0] * y[0] + K[1][1] * y[1],
    kf.x[2] + K[2][0] * y[0] + K[2][1] * y[1],
    kf.x[3] + K[3][0] * y[0] + K[3][1] * y[1],
  ];

  const I = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
  const KH = matMul(K, H);
  kf.P = matMul(matSub(I, KH), cloneMatrix(kf.P));
}

function drawTrail(points, color, radius = 2) {
  if (points.length === 0) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  points.forEach((p, i) => {
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  });
  ctx.stroke();

  const last = points[points.length - 1];
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(last.x, last.y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function render() {
  ctx.fillStyle = "#040b16";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  for (let i = 0; i < 160; i += 1) {
    const x = (i * 73) % canvas.width;
    const y = (i * 131) % canvas.height;
    ctx.fillStyle = "rgba(120,170,240,0.05)";
    ctx.fillRect(x, y, 1.5, 1.5);
  }

  drawTrail(trailTrue, "#6ef5d3", 4);
  drawTrail(trailMeas, "#ffb978", 2);
  drawTrail(trailEst, "#7eb8ff", 3);

  const e = trailEst.length && trailTrue.length
    ? Math.hypot(
        trailEst[trailEst.length - 1].x - trailTrue[trailTrue.length - 1].x,
        trailEst[trailEst.length - 1].y - trailTrue[trailTrue.length - 1].y
      )
    : 0;

  const rmse = trailEst.length
    ? Math.sqrt(
        trailEst.reduce((sum, p, i) => {
          const t = trailTrue[i];
          if (!t) return sum;
          const dx = p.x - t.x;
          const dy = p.y - t.y;
          return sum + dx * dx + dy * dy;
        }, 0) / trailEst.length
      )
    : 0;

  metricsEl.innerHTML = [
    `Instant Error: ${e.toFixed(1)} px`,
    `Track RMSE: ${rmse.toFixed(1)} px`,
    `Velocity Estimate: (${kf.x[2].toFixed(1)}, ${kf.x[3].toFixed(1)})`,
    `Measurement Noise: ${measNoiseInput.value}`,
    `Process Noise: ${procNoiseInput.value}`,
  ]
    .map((x) => `<span class="pill">${x}</span>`)
    .join("");

  statusEl.textContent = running ? "Running" : "Paused";
}

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;

  if (running) {
    updateTarget(dt);

    const noise = Number(measNoiseInput.value);
    const meas = [
      target.x + randn() * noise,
      target.y + randn() * noise,
    ];

    kalmanStep(dt, meas);

    pushTrail(trailTrue, { x: target.x, y: target.y });
    pushTrail(trailMeas, { x: meas[0], y: meas[1] });
    pushTrail(trailEst, { x: kf.x[0], y: kf.x[1] });
  }

  render();
  requestAnimationFrame(frame);
}

toggleBtn.addEventListener("click", () => {
  running = !running;
  toggleBtn.textContent = running ? "Pause" : "Resume";
});

resetBtn.addEventListener("click", reset);

reset();
requestAnimationFrame(frame);
