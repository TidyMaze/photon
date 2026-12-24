//!use common

// Owen-scrambled Sobol with padding (Burley 2020). Each draw is a new shuffled and scrambled group.
uint rng_seed;
uint rng_index;

// GLSL ES 3.00 has no bitfieldReverse.
uint reverse_bits(uint x) {
  x = ((x >> 1u) & 0x55555555u) | ((x & 0x55555555u) << 1u);
  x = ((x >> 2u) & 0x33333333u) | ((x & 0x33333333u) << 2u);
  x = ((x >> 4u) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4u);
  x = ((x >> 8u) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8u);
  return (x >> 16u) | (x << 16u);
}

uint rng_hash(uint x) {
  uint state = x * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

uint rng_permute(uint value, uint seed) {
  uint x = value + seed;
  x ^= x * 0x6c50b47cu;
  x ^= x * 0xb82f1e52u;
  x ^= x * 0xc7afe638u;
  x ^= x * 0x8d22f6e6u;
  return x;
}

// Owen scrambling of the bit-reversed value.
uint rng_scramble(uint reversed, uint seed) {
  return reverse_bits(rng_permute(reversed, seed));
}

// Second Sobol dimension, bit-reversed: its generator is the Pascal matrix, a superset XOR transform.
uint rng_sobol_second(uint index) {
  uint v = index;
  v ^= (v >> 1u) & 0x55555555u;
  v ^= (v >> 2u) & 0x33333333u;
  v ^= (v >> 4u) & 0x0f0f0f0fu;
  v ^= (v >> 8u) & 0x00ff00ffu;
  v ^= v >> 16u;
  return v;
}

float rng_unit(uint x) {
  return float(x >> 8u) * (1.0 / 16777216.0);
}

// Seed and shuffled index of the next dimension group.
uvec2 rng_group() {
  rng_seed = rng_hash(rng_seed);
  return uvec2(rng_seed, rng_scramble(reverse_bits(rng_index), rng_seed));
}

void rng_init(uvec2 pixel, uint sampleIndex) {
  rng_seed = rng_hash(pixel.x ^ rng_hash(pixel.y));
  rng_index = sampleIndex;
}

float rand1() {
  uvec2 group = rng_group();
  return rng_unit(rng_scramble(group.y, rng_hash(group.x ^ 0x9e3779b9u)));
}

vec2 rand2() {
  uvec2 group = rng_group();
  return vec2(
    rng_unit(rng_scramble(group.y, rng_hash(group.x ^ 0x9e3779b9u))),
    rng_unit(rng_scramble(rng_sobol_second(group.y), rng_hash(group.x ^ 0x7f4a7c15u))));
}

vec3 rand3() {
  vec2 pair = rand2();
  return vec3(pair, rand1());
}

// The subpixel offset of sample `sample_`, one for the whole image: gaussian pixel filter of sigma 0.5, cut at 1.5
// pixels. NO_HIT stands for a pixel that does not exist. Leaves the generator seeded for it: seed again after.
vec2 rng_offset(uint sample_) {
  rng_init(uvec2(NO_HIT), sample_);
  vec2 jitter = rand2();
  float radius = 0.5 * sqrt(-2.0 * log(1.0 - jitter.x * 0.98889));
  float angle = 2.0 * PI * jitter.y;
  return radius * vec2(cos(angle), sin(angle));
}
