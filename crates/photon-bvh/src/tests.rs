use super::*;

/// Deterministic xorshift in [0, 1).
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 16_777_216.0
    }
}

fn soup(count: u32, offset: f32, scale: f32) -> (Vec<f32>, Vec<u32>) {
    let mut rng = Rng(7);
    let mut positions = Vec::new();
    for _ in 0..count {
        let centre: [f32; 3] = std::array::from_fn(|_| rng.next() * 10.0);
        for _ in 0..3 {
            for c in centre {
                positions.push(offset + (c + rng.next()) * scale);
            }
        }
    }
    (positions, (0..count * 3).collect())
}

fn byte(words: &[u32], i: usize) -> u32 {
    (words[i / 4] >> (8 * (i % 4))) & 0xff
}

type Box3 = ([f64; 3], [f64; 3]);

/// Walks the tree with its own decoder: returns how often each original triangle is reached.
fn check(positions: &[f32], indices: &[u32]) -> Vec<u32> {
    let bvh = build(positions, indices).unwrap();
    assert!(bvh.triangles.iter().enumerate().all(|(i, f)| i % 12 == 3 || f.is_finite()));
    assert_eq!(bvh.nodes.len() % 20, 0);
    let mut seen = vec![0; indices.len() / 3];
    visit(&bvh, positions, indices, 0, 1, &mut seen);
    seen
}

/// Returns the exact bounds of everything below `node`.
fn visit(bvh: &Bvh, positions: &[f32], indices: &[u32], node: usize, depth: u32, seen: &mut [u32]) -> Box3 {
    assert!(depth <= MAX_DEPTH, "tree deeper than the shader stack");
    let w = &bvh.nodes[node * 20..node * 20 + 20];
    let mut bounds: Box3 = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let imask = w[3] >> 24;
    let mut internal = 0;
    for slot in 0..8 {
        let meta = byte(&w[6..8], slot);
        let mut child: Box3 = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        if imask & (1 << slot) != 0 {
            assert_eq!(meta, 0x20 | (24 + slot as u32));
            child = visit(bvh, positions, indices, w[4] as usize + internal, depth + 1, seen);
            internal += 1;
        } else if meta != 0 {
            let count = (meta >> 5).count_ones();
            assert!(meta >> 5 == (1 << count) - 1 && count <= 3);
            for t in 0..count {
                let at = (w[5] + (meta & 31) + t) as usize * 12;
                let tri = &bvh.triangles[at..at + 12];
                let original = tri[3].to_bits() as usize;
                seen[original] += 1;
                let v: Vec<&[f32]> = (0..3)
                    .map(|k| &positions[indices[original * 3 + k] as usize * 3..][..3])
                    .collect();
                for axis in 0..3 {
                    assert_eq!(tri[axis], v[0][axis]);
                    assert_eq!(tri[4 + axis], v[1][axis] - v[0][axis]);
                    assert_eq!(tri[8 + axis], v[2][axis] - v[0][axis]);
                    for p in &v {
                        child.0[axis] = child.0[axis].min(p[axis] as f64);
                        child.1[axis] = child.1[axis].max(p[axis] as f64);
                    }
                }
            }
        } else {
            continue;
        }
        for axis in 0..3 {
            let origin = f32::from_bits(w[axis]) as f64;
            let scale = 2f64.powi(byte(&w[3..4], axis) as i32 - 127);
            let lo = origin + byte(&w[8 + axis * 4..10 + axis * 4], slot) as f64 * scale;
            let hi = origin + byte(&w[10 + axis * 4..12 + axis * 4], slot) as f64 * scale;
            assert!(lo <= child.0[axis] && hi >= child.1[axis], "child box does not contain its triangles");
            bounds.0[axis] = bounds.0[axis].min(child.0[axis]);
            bounds.1[axis] = bounds.1[axis].max(child.1[axis]);
        }
    }
    bounds
}

#[test]
fn every_triangle_is_in_exactly_one_leaf_inside_its_boxes() {
    for (offset, scale) in [(0.0, 1.0), (1e4, 1.0), (-3.0, 1e-4)] {
        let (positions, indices) = soup(5000, offset, scale);
        assert!(check(&positions, &indices).iter().all(|&n| n == 1));
    }
}

#[test]
fn nodes_are_well_filled() {
    let (positions, indices) = soup(5000, 0.0, 1.0);
    let nodes = build(&positions, &indices).unwrap().nodes.len() / 20;
    assert!(nodes < 5000 / 6, "{nodes} nodes");
}

#[test]
fn empty_mesh_gives_a_childless_root_and_a_bindable_triangle_buffer() {
    let bvh = build(&[], &[]).unwrap();
    assert_eq!(bvh.nodes.len(), 20);
    assert_eq!(bvh.nodes[6..8], [0, 0]);
    assert_eq!(bvh.triangles, vec![0.0; 12]);
}

#[test]
fn one_triangle() {
    assert_eq!(check(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[0, 1, 2]), vec![1]);
}

#[test]
fn identical_triangles_stay_within_the_depth_bound() {
    let positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let indices: Vec<u32> = (0..10_000).flat_map(|_| [0, 1, 2]).collect();
    assert!(check(&positions, &indices).iter().all(|&n| n == 1));
}

#[test]
fn exponentially_spaced_triangles_stay_within_the_depth_bound() {
    // Each SAH split peels off one triangle unless the builder bounds the depth.
    let mut positions = Vec::new();
    for i in -126..127 {
        let x = 2f32.powi(i);
        positions.extend([x, 0.0, 0.0, x * 1.01, 0.0, 0.0, x, 1.0, 0.0]);
    }
    let indices: Vec<u32> = (0..759).collect();
    assert!(check(&positions, &indices).iter().all(|&n| n == 1));
    let tree = crate::bvh2::build(&positions, &indices);
    let depth = binary_depth(&tree, 0);
    assert!(depth <= MAX_DEPTH, "{depth} levels");
}

fn binary_depth(tree: &crate::bvh2::Tree, node: usize) -> u32 {
    let right = tree.nodes[node].right as usize;
    if right == 0 {
        return 0;
    }
    1 + binary_depth(tree, node + 1).max(binary_depth(tree, right))
}

#[test]
fn degenerate_triangles_are_kept() {
    let positions = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0];
    assert_eq!(check(&positions, &[0, 1, 2, 3, 3, 3]), vec![1, 1]);
}

#[test]
fn bad_input_is_refused() {
    assert!(build(&[0.0; 9], &[0, 1, 3]).is_err());
    assert!(build(&[0.0; 9], &[0, 1]).is_err());
    assert!(build(&[f32::NAN; 9], &[0, 1, 2]).is_err());
}
