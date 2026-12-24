//! Cost driven collapse of the BVH2 and encoding of the 80 byte nodes.

use crate::bvh2::{Aabb, Tree};
use crate::Bvh;

const NODE_COST: f32 = 1.0;
const TRIANGLE_COST: f32 = 0.3;
const MAX_LEAF: u32 = 3;

/// How to represent a BVH2 subtree with at most `i + 1` children of a wide node.
#[derive(Clone, Copy, Default)]
struct Plan {
    cost: [f32; 7],
    /// Children given to the left subtree, 0 to do as with one slot fewer.
    left: [u8; 7],
    /// Children given to the left subtree when this subtree is a wide node of its own.
    own_left: u8,
    leaf: bool,
}

#[derive(Clone, Copy)]
struct Child {
    node: u32,
    leaf: bool,
}

/// The wide tree and its number of levels below the root.
pub fn collapse(tree: &Tree, positions: &[f32], indices: &[u32]) -> (Bvh, u32) {
    let mut bvh = Bvh { nodes: Vec::new(), triangles: Vec::with_capacity(tree.order.len() * 12) };
    if tree.nodes.is_empty() {
        bvh.nodes = vec![0; 20];
        bvh.triangles = vec![0.0; 12];
        return (bvh, 0);
    }
    let plans = plan(tree);
    // Breadth first, so that the wide children of a node are contiguous.
    let mut queue = vec![0u32];
    let mut next = 0;
    // Breadth first: a level ends where the queue stood when it began.
    let (mut depth, mut level_end) = (0, 1);
    while next < queue.len() {
        if next == level_end {
            depth += 1;
            level_end = queue.len();
        }
        let node = queue[next];
        next += 1;
        let children = if plans[node as usize].leaf {
            vec![Child { node, leaf: true }]
        } else {
            wide_children(tree, &plans, node)
        };
        let slots = assign_slots(tree, node, &children);
        let child_base = queue.len() as u32;
        let triangle_base = (bvh.triangles.len() / 12) as u32;
        let mut meta = [0u8; 8];
        let mut imask = 0u32;
        for (slot, child) in slots.iter().enumerate() {
            let Some(child) = child else { continue };
            if child.leaf {
                let offset = (bvh.triangles.len() / 12) as u32 - triangle_base;
                let sub = &tree.nodes[child.node as usize];
                meta[slot] = (((1 << sub.count) - 1) << 5 | offset) as u8;
                for &id in &tree.order[sub.first as usize..(sub.first + sub.count) as usize] {
                    push_triangle(&mut bvh.triangles, positions, indices, id);
                }
            } else {
                meta[slot] = 0x20 | (24 + slot as u8);
                imask |= 1 << slot;
                queue.push(child.node);
            }
        }
        let boxes = slots.map(|child| child.map(|c| tree.nodes[c.node as usize].bounds));
        encode(&mut bvh.nodes, &tree.nodes[node as usize].bounds, &boxes, imask, child_base, triangle_base, meta);
    }
    (bvh, depth)
}

/// Dynamic programme of the paper, children before parents.
fn plan(tree: &Tree) -> Vec<Plan> {
    let root_area = tree.nodes[0].bounds.half_area().max(f64::MIN_POSITIVE);
    let mut plans = vec![Plan::default(); tree.nodes.len()];
    for index in (0..tree.nodes.len()).rev() {
        let node = &tree.nodes[index];
        let area = (node.bounds.half_area() / root_area) as f32;
        let mut plan = Plan::default();
        if node.count == 1 {
            plan.cost = [area * TRIANGLE_COST; 7];
            plan.leaf = true;
        } else {
            let left = plans[index + 1].cost;
            let right = plans[node.right as usize].cost;
            // Cheapest way to give `slots` children to the two subtrees.
            let distribute = |slots: usize| {
                (1..slots)
                    .filter(|&k| k <= 7 && slots - k <= 7)
                    .map(|k| (left[k - 1] + right[slots - k - 1], k as u8))
                    .fold((f32::INFINITY, 1), |best, next| if next.0 < best.0 { next } else { best })
            };
            let (own, own_left) = distribute(8);
            let internal = own + area * NODE_COST;
            let leaf = if node.count <= MAX_LEAF { area * node.count as f32 * TRIANGLE_COST } else { f32::INFINITY };
            plan.own_left = own_left;
            plan.leaf = leaf <= internal;
            plan.cost[0] = leaf.min(internal);
            for i in 1..7 {
                let (cost, k) = distribute(i + 1);
                if cost < plan.cost[i - 1] {
                    plan.cost[i] = cost;
                    plan.left[i] = k;
                } else {
                    plan.cost[i] = plan.cost[i - 1];
                }
            }
        }
        plans[index] = plan;
    }
    plans
}

fn wide_children(tree: &Tree, plans: &[Plan], node: u32) -> Vec<Child> {
    let mut children = Vec::with_capacity(8);
    let own_left = plans[node as usize].own_left as usize;
    collect(tree, plans, node + 1, own_left, &mut children);
    collect(tree, plans, tree.nodes[node as usize].right, 8 - own_left, &mut children);
    children
}

fn collect(tree: &Tree, plans: &[Plan], node: u32, slots: usize, out: &mut Vec<Child>) {
    let plan = &plans[node as usize];
    let mut slots = slots;
    while slots > 1 && plan.left[slots - 1] == 0 {
        slots -= 1;
    }
    if slots == 1 {
        out.push(Child { node, leaf: plan.leaf });
        return;
    }
    let left = plan.left[slots - 1] as usize;
    collect(tree, plans, node + 1, left, out);
    collect(tree, plans, tree.nodes[node as usize].right, slots - left, out);
}

/// Slot bits 4, 2, 1 say on which side of x, y, z a child sits, so a ray's signs order the slots.
fn assign_slots(tree: &Tree, node: u32, children: &[Child]) -> [Option<Child>; 8] {
    let parent = &tree.nodes[node as usize].bounds;
    let score = |child: &Child, slot: usize| {
        let bounds = &tree.nodes[child.node as usize].bounds;
        (0..3)
            .map(|axis| {
                let offset = bounds.centre(axis) - parent.centre(axis);
                if slot & (4 >> axis) != 0 { offset } else { -offset }
            })
            .sum::<f32>()
    };
    // Scored once: this is most of the collapse when each comparison recomputes it.
    let mut waiting: Vec<(Child, [f32; 8])> =
        children.iter().map(|&child| (child, std::array::from_fn(|slot| score(&child, slot)))).collect();
    let mut slots = [None; 8];
    while !waiting.is_empty() {
        let mut best = (0, 0, f32::NEG_INFINITY);
        for (c, (_, scores)) in waiting.iter().enumerate() {
            for (s, &value) in scores.iter().enumerate() {
                if slots[s].is_none() && value.total_cmp(&best.2).is_ge() {
                    best = (c, s, value);
                }
            }
        }
        slots[best.1] = Some(waiting.swap_remove(best.0).0);
    }
    slots
}

fn push_triangle(out: &mut Vec<f32>, positions: &[f32], indices: &[u32], id: u32) {
    let vertex = |k: usize| &positions[indices[id as usize * 3 + k] as usize * 3..][..3];
    let (v0, v1, v2) = (vertex(0), vertex(1), vertex(2));
    out.extend_from_slice(&[v0[0], v0[1], v0[2], f32::from_bits(id)]);
    out.extend_from_slice(&[v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2], 0.0]);
    out.extend_from_slice(&[v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2], 0.0]);
}

/// Child boxes are stored as bytes on a grid of power of two steps starting at the node's corner.
fn encode(
    out: &mut Vec<u32>,
    bounds: &Aabb,
    boxes: &[Option<Aabb>; 8],
    imask: u32,
    child_base: u32,
    triangle_base: u32,
    meta: [u8; 8],
) {
    let mut exponents = [0i32; 3];
    let mut quantised = [[0u8; 8]; 6];
    for axis in 0..3 {
        let origin = bounds.min[axis] as f64;
        let extent = bounds.max[axis] as f64 - origin;
        let mut exponent = ((extent / 255.0).log2().ceil() as i32).clamp(-126, 127);
        if (extent / 2f64.powi(exponent)).ceil() > 255.0 {
            exponent += 1;
        }
        let step = 2f64.powi(exponent);
        for (slot, child) in boxes.iter().enumerate() {
            let Some(child) = child else { continue };
            quantised[axis * 2][slot] = ((child.min[axis] as f64 - origin) / step).floor() as u8;
            quantised[axis * 2 + 1][slot] = ((child.max[axis] as f64 - origin) / step).ceil() as u8;
        }
        exponents[axis] = exponent;
    }
    let biased = |axis: usize| (exponents[axis] + 127) as u32;
    out.extend(bounds.min[..3].iter().map(|c| c.to_bits()));
    out.push(biased(0) | biased(1) << 8 | biased(2) << 16 | imask << 24);
    out.push(child_base);
    out.push(triangle_base);
    for bytes in std::iter::once(&meta).chain(quantised.iter()) {
        out.push(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        out.push(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]));
    }
}
