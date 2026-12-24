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

/// Walks the tree with its own decoder: returns how often each original triangle is met, and checks that the boxes
/// lead to every part of each.
fn check(positions: &[f32], indices: &[u32]) -> Vec<u32> {
    let bvh = build(positions, indices).unwrap();
    assert!(bvh.triangles.iter().enumerate().all(|(i, f)| i % 12 == 3 || f.is_finite()));
    assert_eq!(bvh.nodes.len() % 20, 0);
    let mut seen = vec![0; indices.len() / 3];
    visit(&bvh, positions, indices, 0, 1, &mut seen);
    // Corners, edge middles and inner points: a split triangle's parts live in different leaves.
    let weights = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]];
    let inner = [[0.5, 0.0, 0.5], [0.25, 0.25, 0.5], [0.6, 0.3, 0.1], [0.05, 0.9, 0.05], [0.2, 0.15, 0.65]];
    // A sample of a large mesh: identical triangles make every descent try them all.
    for (id, triangle) in indices.chunks_exact(3).enumerate().step_by((indices.len() / 3000).max(1)) {
        for w in weights.iter().chain(&inner) {
            let point = std::array::from_fn(|axis| {
                (0..3).map(|k| w[k] * positions[triangle[k] as usize * 3 + axis] as f64).sum()
            });
            assert!(reaches(&bvh, 0, id, point), "no box leads to triangle {id} at {point:?}");
        }
    }
    seen
}

/// The box of a child as the shader decodes it.
fn child_box(w: &[u32], slot: usize) -> Box3 {
    let corner = |high: usize| {
        std::array::from_fn(|axis| {
            let scale = 2f64.powi(byte(&w[3..4], axis) as i32 - 127);
            let words = &w[8 + axis * 4 + high * 2..10 + axis * 4 + high * 2];
            f32::from_bits(w[axis]) as f64 + byte(words, slot) as f64 * scale
        })
    };
    (corner(0), corner(1))
}

/// Whether a descent through boxes holding `point` ends in a leaf with triangle `id`.
fn reaches(bvh: &Bvh, node: usize, id: usize, point: [f64; 3]) -> bool {
    let w = &bvh.nodes[node * 20..node * 20 + 20];
    let imask = w[3] >> 24;
    let mut internal = 0;
    (0..8).any(|slot| {
        let meta = byte(&w[6..8], slot);
        let inner = imask & (1 << slot) != 0;
        let at = w[4] as usize + internal;
        internal += inner as usize;
        let (lo, hi) = child_box(w, slot);
        // A relative hair of slack, for the rounding of the point itself.
        let holds = (0..3).all(|a| {
            let slack = point[a].abs() * 1e-12;
            lo[a] <= point[a] + slack && point[a] - slack <= hi[a]
        });
        if meta == 0 || !holds {
            return false;
        }
        if inner {
            return reaches(bvh, at, id, point);
        }
        (0..(meta >> 5).count_ones())
            .any(|t| bvh.triangles[(w[5] + (meta & 31) + t) as usize * 12 + 3].to_bits() as usize == id)
    })
}

/// Checks the shape of everything below `node` and counts its triangles.
fn visit(bvh: &Bvh, positions: &[f32], indices: &[u32], node: usize, depth: u32, seen: &mut [u32]) {
    assert!(depth <= MAX_DEPTH, "tree deeper than the shader stack");
    let w = &bvh.nodes[node * 20..node * 20 + 20];
    let imask = w[3] >> 24;
    let mut internal = 0;
    for slot in 0..8 {
        let meta = byte(&w[6..8], slot);
        if imask & (1 << slot) != 0 {
            assert_eq!(meta, 0x20 | (24 + slot as u32));
            visit(bvh, positions, indices, w[4] as usize + internal, depth + 1, seen);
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
                }
            }
        }
    }
}

#[test]
fn every_part_of_every_triangle_is_inside_the_boxes_of_a_leaf_that_holds_it() {
    for (offset, scale) in [(0.0, 1.0), (1e4, 1.0), (-3.0, 1e-4)] {
        let (positions, indices) = soup(5000, offset, scale);
        assert!(check(&positions, &indices).iter().all(|&n| n >= 1));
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
    assert!(check(&positions, &indices).iter().all(|&n| n >= 1));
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
    assert!(check(&positions, &indices).iter().all(|&n| n >= 1));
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

/// Surface area of all the nodes over that of the root: the expected visits of a random ray.
fn sah(tree: &crate::bvh2::Tree) -> f64 {
    tree.nodes.iter().map(|n| n.bounds.half_area()).sum::<f64>() / tree.nodes[0].bounds.half_area()
}

/// Every node bounds its children, and owns the triangles of both.
fn assert_consistent(tree: &crate::bvh2::Tree, triangles: usize) {
    let mut ids = tree.order.clone();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids, (0..triangles as u32).collect::<Vec<_>>());
    for (i, node) in tree.nodes.iter().enumerate() {
        if node.right == 0 {
            assert_eq!(node.count, 1);
            continue;
        }
        let (left, right) = (&tree.nodes[i + 1], &tree.nodes[node.right as usize]);
        assert_eq!((left.first, left.first + left.count), (node.first, right.first));
        assert_eq!(node.count, left.count + right.count);
        let mut union = left.bounds;
        union.grow(&right.bounds);
        assert_eq!((union.min, union.max), (node.bounds.min, node.bounds.max));
    }
}

#[test]
fn reinsertion_lowers_the_cost_of_the_tree_and_keeps_it_consistent() {
    // Triangles of very unequal sizes: what a top-down build handles worst.
    let mut rng = Rng(3);
    let mut positions = Vec::new();
    for _ in 0..4000 {
        let size = rng.next().powi(6) * 5.0;
        let centre: [f32; 3] = std::array::from_fn(|_| rng.next() * 10.0);
        for _ in 0..3 {
            for c in centre {
                positions.push(c + rng.next() * size);
            }
        }
    }
    let indices: Vec<u32> = (0..12_000).collect();
    let mut tree = crate::bvh2::build(&positions, &indices);
    let before = sah(&tree);
    crate::reinsert::optimise(&mut tree);
    assert_consistent(&tree, 4000);
    assert!(sah(&tree) < 0.97 * before, "{} against {before}", sah(&tree));
}

#[test]
fn slanted_triangles_are_split_within_the_budget() {
    // Long diagonal slivers among small triangles: their boxes are almost all empty.
    for scale in [1.0, 1e30] {
        let (mut positions, _) = soup(1000, 0.0, scale);
        for i in 0..100 {
            let x = i as f32 * 0.1;
            positions.extend([x, 0.0, 0.0, x + 8.0, 9.0, 10.0, x + 8.1, 9.0, 10.0].map(|c| c * scale));
        }
        let indices: Vec<u32> = (0..3300).collect();
        let seen = check(&positions, &indices);
        let references: u32 = seen.iter().sum();
        assert!(references > 1100 && references <= 1100 + 1100 / 4, "{references} references");
        assert!(seen[1000..].iter().any(|&n| n > 1), "no sliver was split");
        let bvh = build(&positions, &indices).unwrap();
        assert_eq!(bvh.nodes, build(&positions, &indices).unwrap().nodes);
    }
}

#[test]
fn a_large_mesh_stores_each_triangle_once() {
    // The slivers of the split test, among enough small triangles to pass the limit.
    let (mut positions, _) = soup(OPTIMISE_UP_TO as u32, 0.0, 1.0);
    for i in 0..100 {
        let x = i as f32 * 0.1;
        positions.extend([x, 0.0, 0.0, x + 8.0, 9.0, 10.0, x + 8.1, 9.0, 10.0]);
    }
    let indices: Vec<u32> = (0..positions.len() as u32 / 3).collect();
    let bvh = build(&positions, &indices).unwrap();
    assert_eq!(bvh.triangles.len() / 12, indices.len() / 3);
}

#[test]
fn triangles_that_all_overlap_build_in_bounded_time() {
    let count = 50_000;
    let corner = |k: u32| 1.0 + k as f32 * 1e-4;
    let positions: Vec<f32> = (0..count).map(corner).flat_map(|s| [-s, -s, -s, s, -s, s, -s, s, s]).collect();
    let indices: Vec<u32> = (0..count * 3).collect();
    let start = std::time::Instant::now();
    build(&positions, &indices).unwrap();
    assert!(start.elapsed().as_secs() < 10, "{:?}", start.elapsed());
}
