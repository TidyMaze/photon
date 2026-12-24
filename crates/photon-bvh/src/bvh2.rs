//! Top-down binned SAH build down to one triangle per leaf.

use crate::{MAX_DEPTH, OPTIMISE_UP_TO};

const BINS: usize = 16;

/// Four lanes so that LLVM vectorises the min and max.
#[derive(Clone, Copy)]
pub struct Aabb {
    pub min: [f32; 4],
    pub max: [f32; 4],
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb { min: [f32::INFINITY; 4], max: [f32::NEG_INFINITY; 4] };

    pub fn grow(&mut self, other: &Aabb) {
        for i in 0..4 {
            // Plain selects, not f32::min: without its NaN rules this compiles to wasm SIMD.
            self.min[i] = if other.min[i] < self.min[i] { other.min[i] } else { self.min[i] };
            self.max[i] = if other.max[i] > self.max[i] { other.max[i] } else { self.max[i] };
        }
    }

    pub fn centre(&self, axis: usize) -> f32 {
        0.5 * self.min[axis] + 0.5 * self.max[axis]
    }

    /// In f64 so that huge scenes do not overflow.
    pub fn half_area(&self) -> f64 {
        let [x, y, z]: [f64; 3] = std::array::from_fn(|i| (self.max[i] as f64 - self.min[i] as f64).max(0.0));
        x * y + y * z + z * x
    }
}

pub struct Node {
    pub bounds: Aabb,
    /// The node's triangles are `order[first..first + count]`.
    pub first: u32,
    pub count: u32,
    /// The left child is the next node, this is the right one.
    pub right: u32,
}

pub struct Tree {
    /// Pre-order, empty for an empty mesh.
    pub nodes: Vec<Node>,
    /// Triangle of each leaf. A split triangle comes more than once.
    pub order: Vec<u32>,
}

/// One reference to a triangle: all of it, or the part a box holds.
#[derive(Clone, Copy)]
pub struct Prim {
    pub bounds: Aabb,
    pub id: u32,
}

pub fn build(positions: &[f32], indices: &[u32]) -> Tree {
    let mut prims: Vec<Prim> = indices
        .chunks_exact(3)
        .enumerate()
        .map(|(id, triangle)| Prim { bounds: bounds_of(positions, triangle), id: id as u32 })
        .collect();
    if prims.len() <= OPTIMISE_UP_TO {
        crate::split::presplit(&mut prims, positions, indices);
    }
    let mut nodes = Vec::with_capacity(prims.len() * 2);
    if !prims.is_empty() {
        split(&mut nodes, &mut prims, 0, 0);
    }
    Tree { nodes, order: prims.iter().map(|p| p.id).collect() }
}

fn bounds_of(positions: &[f32], triangle: &[u32]) -> Aabb {
    let mut bounds = Aabb::EMPTY;
    for &vertex in triangle {
        let p = &positions[vertex as usize * 3..][..3];
        let point = [p[0], p[1], p[2], 0.0];
        bounds.grow(&Aabb { min: point, max: point });
    }
    padded(bounds)
}

/// So that the GPU's rounding of the ray cannot slip past a flat box.
pub fn padded(mut bounds: Aabb) -> Aabb {
    let largest = (0..3).fold(0f32, |m, axis| m.max(bounds.min[axis].abs()).max(bounds.max[axis].abs()));
    let pad = largest * 2f32.powi(-22) + 1e-30;
    for axis in 0..3 {
        bounds.min[axis] -= pad;
        bounds.max[axis] += pad;
    }
    bounds
}

fn split(nodes: &mut Vec<Node>, prims: &mut [Prim], first: u32, depth: u32) {
    let mut bounds = Aabb::EMPTY;
    let mut centres = Aabb::EMPTY;
    for prim in prims.iter() {
        bounds.grow(&prim.bounds);
        let c = [prim.bounds.centre(0), prim.bounds.centre(1), prim.bounds.centre(2), 0.0];
        centres.grow(&Aabb { min: c, max: c });
    }
    let index = nodes.len();
    let count = prims.len();
    nodes.push(Node { bounds, first, count: count as u32, right: 0 });
    if count == 1 {
        return;
    }
    // Once only just enough levels remain for a balanced tree, stop following the SAH.
    let balanced_only = count.next_power_of_two().trailing_zeros() >= MAX_DEPTH - depth;
    let sah = if balanced_only { None } else { partition_by_sah(prims, &centres) };
    let middle = sah.unwrap_or_else(|| partition_by_median(prims, &centres));
    let (left, right) = prims.split_at_mut(middle);
    split(nodes, left, first, depth + 1);
    nodes[index].right = nodes.len() as u32;
    split(nodes, right, first + middle as u32, depth + 1);
}

fn partition_by_median(prims: &mut [Prim], centres: &Aabb) -> usize {
    let extent = |axis: usize| centres.max[axis] - centres.min[axis];
    let axis = (0..3).max_by(|&a, &b| extent(a).total_cmp(&extent(b))).unwrap_or(0);
    let middle = prims.len() / 2;
    prims.select_nth_unstable_by(middle, |a, b| a.bounds.centre(axis).total_cmp(&b.bounds.centre(axis)));
    middle
}

/// None when every centre falls on one point, or no plane separates them.
fn partition_by_sah(prims: &mut [Prim], centres: &Aabb) -> Option<usize> {
    let scale: [f32; 3] = std::array::from_fn(|axis| {
        let extent = centres.max[axis] - centres.min[axis];
        if extent > 0.0 { BINS as f32 / extent } else { 0.0 }
    });
    let bin_of = |prim: &Prim, axis: usize| {
        (((prim.bounds.centre(axis) - centres.min[axis]) * scale[axis]) as usize).min(BINS - 1)
    };
    let mut bins = [[(Aabb::EMPTY, 0u32); BINS]; 3];
    for prim in prims.iter() {
        for (axis, axis_bins) in bins.iter_mut().enumerate() {
            let bin = &mut axis_bins[bin_of(prim, axis)];
            bin.0.grow(&prim.bounds);
            bin.1 += 1;
        }
    }
    let (axis, plane) = best_plane(&bins)?;
    let mut middle = 0;
    for i in 0..prims.len() {
        if bin_of(&prims[i], axis) < plane {
            prims.swap(i, middle);
            middle += 1;
        }
    }
    Some(middle)
}

/// The axis and first bin of the right side with the lowest surface area cost.
fn best_plane(bins: &[[(Aabb, u32); BINS]; 3]) -> Option<(usize, usize)> {
    let mut best = None;
    let mut best_cost = f64::INFINITY;
    for (axis, axis_bins) in bins.iter().enumerate() {
        let mut right_cost = [0f64; BINS];
        let mut right = (Aabb::EMPTY, 0u32);
        let mut cost = f64::INFINITY;
        for i in (1..BINS).rev() {
            // An empty bin changes neither side: deep in the tree most of them are.
            if axis_bins[i].1 > 0 {
                right.0.grow(&axis_bins[i].0);
                right.1 += axis_bins[i].1;
                cost = right.0.half_area() * right.1 as f64;
            }
            right_cost[i] = cost;
        }
        let mut left = (Aabb::EMPTY, 0u32);
        for plane in 1..BINS {
            // Same split as the previous plane, which wins ties.
            if axis_bins[plane - 1].1 == 0 {
                continue;
            }
            left.0.grow(&axis_bins[plane - 1].0);
            left.1 += axis_bins[plane - 1].1;
            let cost = left.0.half_area() * left.1 as f64 + right_cost[plane];
            if cost < best_cost {
                best_cost = cost;
                best = Some((axis, plane));
            }
        }
    }
    best
}
