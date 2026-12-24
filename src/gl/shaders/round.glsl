// Phones may truncate to half floats: a mean rounded that way sinks, sample after sample. Rounding in the shader, up
// as often as the value lies between two half floats, keeps it right whatever the GPU does.
vec4 round_half(vec4 v, float u) {
  vec4 ulp = exp2(max(floor(log2(max(abs(v), 1e-20))), -14.0) - 10.0);
  return sign(v) * floor(abs(v) / ulp + u) * ulp;
}

// A draw in [0, 1) for this pixel and this frame.
float round_draw(ivec2 p, int seed) {
  uint h = uint(p.x) * 1664525u + uint(p.y) * 1013904223u + uint(seed) * 2654435761u;
  h = (h ^ (h >> 16)) * 0x7feb352du;
  h = (h ^ (h >> 15)) * 0x846ca68bu;
  return float(h >> 8) / 16777216.0;
}
