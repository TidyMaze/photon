//! Spatial splits ahead of the build (Ernst and Greiner 2007): a triangle that leaves most of its box empty is cut
//! into several references, each with a tighter box, so that large slanted triangles stop overlapping everything.

use crate::bvh2::{padded, Aabb, Prim};
use std::collections::BinaryHeap;

/// At most one reference more per this many triangles.
const BUDGET: usize = 4;
/// A box is cut when its empty area passes both this many times the mean and this share of the scene's area:
/// the second keeps fine meshes, which no ray sees one triangle of, from being cut for nothing.
const WORTH: f64 = 2.0;
const SEEN: f64 = 1e-5;

/// Cuts the worst box in two at the middle of its longest side, again and again while the budget lasts.
pub fn presplit(prims: &mut Vec<Prim>, positions: &[f32], indices: &[u32]) {
    let count = prims.len();
    if count == 0 {
        return;
    }
    let triangle = |id: u32| &indices[id as usize * 3..][..3];
    let mut scene = Aabb::EMPTY;
    let mut total = 0.0;
    for prim in prims.iter() {
        scene.grow(&prim.bounds);
        total += waste(&prim.bounds, positions, triangle(prim.id));
    }
    let floor = (WORTH * total / count as f64).max(SEEN * scene.half_area());
    // A non negative f64 orders as its bits.
    let entry = |at: usize, prim: &Prim| {
        let waste = waste(&prim.bounds, positions, triangle(prim.id));
        (waste > floor).then_some((waste.to_bits(), at))
    };
    let mut heap: BinaryHeap<(u64, usize)> = prims.iter().enumerate().filter_map(|(at, p)| entry(at, p)).collect();
    let mut budget = count / BUDGET;
    while budget > 0 {
        let Some((_, at)) = heap.pop() else { break };
        let Prim { bounds, id } = prims[at];
        let extent = |a: usize| bounds.max[a] - bounds.min[a];
        let axis = (0..3).max_by(|&a, &b| extent(a).total_cmp(&extent(b))).unwrap_or(0);
        let plane = bounds.centre(axis);
        let (mut low, mut high) = (bounds, bounds);
        low.max[axis] = plane;
        high.min[axis] = plane;
        let (Some(low), Some(high)) = (clip(positions, triangle(id), &low), clip(positions, triangle(id), &high)) else {
            continue;
        };
        prims[at].bounds = low;
        prims.push(Prim { bounds: high, id });
        budget -= 1;
        heap.extend(entry(at, &prims[at]));
        heap.extend(entry(prims.len() - 1, &prims[prims.len() - 1]));
    }
}

/// Area of the box that the triangle does not fill: a flat triangle facing an axis fills half of its box's.
fn waste(bounds: &Aabb, positions: &[f32], triangle: &[u32]) -> f64 {
    let [a, b, c] = corners(positions, triangle);
    let e: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
    let f: [f64; 3] = std::array::from_fn(|i| c[i] - a[i]);
    let normal = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
    (bounds.half_area() - normal.iter().map(|n| n.abs()).sum::<f64>()).max(0.0)
}

fn corners(positions: &[f32], triangle: &[u32]) -> [[f64; 3]; 3] {
    std::array::from_fn(|k| std::array::from_fn(|axis| positions[triangle[k] as usize * 3 + axis] as f64))
}

/// Box of the part of the triangle inside `cell`, None when there is none.
fn clip(positions: &[f32], triangle: &[u32], cell: &Aabb) -> Option<Aabb> {
    let mut polygon = corners(positions, triangle).to_vec();
    let mut kept = Vec::new();
    for axis in 0..3 {
        for (limit, sign) in [(cell.min[axis] as f64, 1.0), (cell.max[axis] as f64, -1.0)] {
            kept.clear();
            for (i, &a) in polygon.iter().enumerate() {
                let b = polygon[(i + 1) % polygon.len()];
                let (from, to) = (sign * (a[axis] - limit), sign * (b[axis] - limit));
                if from >= 0.0 {
                    kept.push(a);
                }
                if (from < 0.0) != (to < 0.0) {
                    let t = from / (from - to);
                    kept.push(std::array::from_fn(|k| a[k] + t * (b[k] - a[k])));
                }
            }
            std::mem::swap(&mut polygon, &mut kept);
        }
    }
    if polygon.is_empty() {
        return None;
    }
    let mut bounds = Aabb::EMPTY;
    for p in polygon {
        let point = [p[0] as f32, p[1] as f32, p[2] as f32, 0.0];
        bounds.grow(&Aabb { min: point, max: point });
    }
    // Padded as a whole triangle is, never outside the cell it was cut from.
    let mut bounds = padded(bounds);
    for axis in 0..3 {
        bounds.min[axis] = bounds.min[axis].max(cell.min[axis]);
        bounds.max[axis] = bounds.max[axis].min(cell.max[axis]);
    }
    Some(bounds)
}
