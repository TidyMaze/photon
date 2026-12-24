//!use common
// Owen-scrambled Sobol with padding (Burley 2020). Each draw is a new shuffled and scrambled group.
var<private> rng_seed: u32;
var<private> rng_index: u32;

fn rng_hash(x: u32) -> u32 {
  let state = x * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rng_permute(value: u32, seed: u32) -> u32 {
  var x = value + seed;
  x ^= x * 0x6c50b47cu;
  x ^= x * 0xb82f1e52u;
  x ^= x * 0xc7afe638u;
  x ^= x * 0x8d22f6e6u;
  return x;
}

// Owen scrambling of the bit-reversed value.
fn rng_scramble(reversed: u32, seed: u32) -> u32 {
  return reverseBits(rng_permute(reversed, seed));
}

// Second Sobol dimension, bit-reversed: its generator is the Pascal matrix, a superset XOR transform.
fn rng_sobol_second(index: u32) -> u32 {
  var v = index;
  v ^= (v >> 1u) & 0x55555555u;
  v ^= (v >> 2u) & 0x33333333u;
  v ^= (v >> 4u) & 0x0f0f0f0fu;
  v ^= (v >> 8u) & 0x00ff00ffu;
  v ^= v >> 16u;
  return v;
}

fn rng_unit(x: u32) -> f32 {
  return f32(x >> 8u) * (1.0 / 16777216.0);
}

// Seed and shuffled index of the next dimension group.
fn rng_group() -> vec2u {
  rng_seed = rng_hash(rng_seed);
  return vec2u(rng_seed, rng_scramble(reverseBits(rng_index), rng_seed));
}

fn rng_init(pixel: vec2u, sample: u32) {
  rng_seed = rng_hash(pixel.x ^ rng_hash(pixel.y));
  rng_index = sample;
}

fn rand1() -> f32 {
  let group = rng_group();
  return rng_unit(rng_scramble(group.y, rng_hash(group.x ^ 0x9e3779b9u)));
}

fn rand2() -> vec2f {
  let group = rng_group();
  return vec2f(
    rng_unit(rng_scramble(group.y, rng_hash(group.x ^ 0x9e3779b9u))),
    rng_unit(rng_scramble(rng_sobol_second(group.y), rng_hash(group.x ^ 0x7f4a7c15u))),
  );
}

fn rand3() -> vec3f {
  let pair = rand2();
  return vec3f(pair, rand1());
}

// Offset of sample `sample` from the centre of each pixel, in pixels: a gaussian filter of radius 1.5. One for the whole
// image, as temporal antialiasing does: drawn pixel by pixel, it dots every outline at low sample counts. Leaves the state
// seeded for NO_HIT, which stands for a pixel that does not exist.
fn rng_offset(sample: u32) -> vec2f {
  rng_init(vec2u(NO_HIT), sample);
  let jitter = rand2();
  let radius = 0.5 * sqrt(-2.0 * log(1.0 - jitter.x * 0.98889));
  let angle = 2.0 * PI * jitter.y;
  return radius * vec2f(cos(angle), sin(angle));
}
