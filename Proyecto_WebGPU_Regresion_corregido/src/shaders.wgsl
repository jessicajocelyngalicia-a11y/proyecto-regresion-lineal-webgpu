struct Params {
  n: u32,
  d: u32,
  lr: f32,
  pad: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> theta: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad: array<atomic<i32>>;
@group(0) @binding(4) var<uniform> p: Params;

const SCALE: f32 = 100000.0;

@compute @workgroup_size(256)
fn gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= p.n) { return; }

  var prediction = theta[0];
  for (var j: u32 = 0u; j < p.d; j = j + 1u) {
    prediction = prediction + x[row * p.d + j] * theta[j + 1u];
  }
  let error = prediction - y[row];

  // Acumulación atómica cuantizada para permitir contribuciones paralelas.
  atomicAdd(&grad[0], i32(round(error * SCALE)));
  for (var j: u32 = 0u; j < p.d; j = j + 1u) {
    atomicAdd(&grad[j + 1u],
      i32(round(error * x[row * p.d + j] * SCALE)));
  }
}

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j > p.d) { return; }
  let g = f32(atomicLoad(&grad[j])) / SCALE / f32(p.n);
  theta[j] = theta[j] - p.lr * g;
  atomicStore(&grad[j], 0);
}

@compute @workgroup_size(256)
fn predict_error(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= p.n) { return; }
  var prediction = theta[0];
  for (var j: u32 = 0u; j < p.d; j = j + 1u) {
    prediction = prediction + x[row * p.d + j] * theta[j + 1u];
  }
  let e = prediction - y[row];
  atomicAdd(&grad[p.d + 1u], i32(round(e * e * SCALE)));
}
