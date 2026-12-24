//! Insertion based optimisation of the BVH2 (Bittner, Hapala and Havran 2013): a subtree is taken out and put back
//! where it adds the least surface area.

use crate::bvh2::{Aabb, Node, Tree};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Passes over the tree, and the nodes moved in each: the largest 1 in SHARE, at most CAP of them.
/// The gain sits in the large boxes, so the cap costs little and bounds the build time.
const PASSES: usize = 3;
const SHARE: usize = 4;
const CAP: usize = 20_000;
/// Nodes looked at for each move: boxes that all overlap cannot be pruned, and would be searched whole each time.
const SEARCH: usize = 256;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Link {
    bounds: Aabb,
    parent: u32,
    /// Both NONE for a leaf.
    child: [u32; 2],
    /// Triangle of a leaf.
    id: u32,
}

pub fn optimise(tree: &mut Tree) {
    if tree.nodes.len() < 7 {
        return;
    }
    let mut links = link(tree);
    let mut queue = BinaryHeap::new();
    for _ in 0..PASSES {
        // Another residue each pass, so that the same nodes are not tried again and again.
        let mut areas: Vec<(f32, u32)> = (1..links.len() as u32)
            .map(|i| (links[i as usize].bounds.half_area() as f32, i))
            .collect();
        let count = (areas.len() / SHARE).clamp(1, CAP);
        areas.select_nth_unstable_by(count - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        areas.truncate(count);
        areas.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, node) in &areas {
            reinsert(&mut links, &mut queue, node);
        }
    }
    flatten(tree, &links);
}

fn link(tree: &Tree) -> Vec<Link> {
    let mut links: Vec<Link> = tree
        .nodes
        .iter()
        .map(|n| Link { bounds: n.bounds, parent: NONE, child: [NONE; 2], id: tree.order[n.first as usize] })
        .collect();
    for (i, node) in tree.nodes.iter().enumerate() {
        if node.right == 0 {
            continue;
        }
        links[i].child = [i as u32 + 1, node.right];
        links[i + 1].parent = i as u32;
        links[node.right as usize].parent = i as u32;
    }
    links
}

fn union(a: &Aabb, b: &Aabb) -> Aabb {
    let mut bounds = *a;
    bounds.grow(b);
    bounds
}

fn replace(links: &mut [Link], parent: u32, old: u32, new: u32) {
    let side = (links[parent as usize].child[1] == old) as usize;
    links[parent as usize].child[side] = new;
    links[new as usize].parent = parent;
}

/// Boxes from `node` up, until one does not change.
fn refit(links: &mut [Link], mut node: u32) {
    while node != NONE {
        let [a, b] = links[node as usize].child;
        let bounds = union(&links[a as usize].bounds, &links[b as usize].bounds);
        let old = &links[node as usize].bounds;
        if bounds.min == old.min && bounds.max == old.max {
            return;
        }
        links[node as usize].bounds = bounds;
        node = links[node as usize].parent;
    }
}

type Queue = BinaryHeap<Reverse<(u64, u32)>>;

/// Takes `node` and its parent out, then puts them back beside the node where the tree grows the least.
/// The root never moves, so it is neither a parent to take out nor a sibling.
fn reinsert(links: &mut [Link], queue: &mut Queue, node: u32) {
    let parent = links[node as usize].parent;
    if parent == NONE || links[parent as usize].parent == NONE {
        return;
    }
    let grandparent = links[parent as usize].parent;
    let [a, b] = links[parent as usize].child;
    let sibling = if a == node { b } else { a };
    replace(links, grandparent, parent, sibling);
    refit(links, grandparent);

    let moved = links[node as usize].bounds;
    let area = moved.half_area();
    // Area added by a new parent beside `at`: its own, and the growth of everything above.
    let growth = |links: &[Link], at: u32| {
        let bounds = &links[at as usize].bounds;
        union(bounds, &moved).half_area()
    };
    let mut best = sibling;
    let mut best_cost = growth(links, sibling);
    let mut up = grandparent;
    while up != 0 {
        best_cost += growth(links, up) - links[up as usize].bounds.half_area();
        up = links[up as usize].parent;
    }
    best_cost += growth(links, 0) - links[0].bounds.half_area();

    // Branch and bound. A non negative f64 orders as its bits.
    queue.clear();
    queue.push(Reverse((0, 0)));
    for _ in 0..SEARCH {
        let Some(Reverse((bits, at))) = queue.pop() else { break };
        let inherited = f64::from_bits(bits);
        if inherited + area >= best_cost {
            break;
        }
        let merged = growth(links, at);
        if at != 0 && inherited + merged < best_cost {
            best_cost = inherited + merged;
            best = at;
        }
        let below = inherited + (merged - links[at as usize].bounds.half_area()).max(0.0);
        let child = links[at as usize].child;
        if child[0] != NONE && below + area < best_cost {
            queue.push(Reverse((below.to_bits(), child[0])));
            queue.push(Reverse((below.to_bits(), child[1])));
        }
    }

    let above = links[best as usize].parent;
    replace(links, above, best, parent);
    links[parent as usize].child = [best, node];
    links[best as usize].parent = parent;
    links[parent as usize].bounds = union(&links[best as usize].bounds, &moved);
    refit(links, above);
}

/// Back to the pre-order layout, the triangles of a subtree in one run.
fn flatten(tree: &mut Tree, links: &[Link]) {
    tree.nodes.clear();
    tree.order.clear();
    // Right children wait on the stack with the index of the node that must learn where they land.
    let mut stack = vec![(0u32, NONE)];
    while let Some((at, right_of)) = stack.pop() {
        let link = &links[at as usize];
        let index = tree.nodes.len() as u32;
        if right_of != NONE {
            tree.nodes[right_of as usize].right = index;
        }
        let first = tree.order.len() as u32;
        tree.nodes.push(Node { bounds: link.bounds, first, count: 0, right: 0 });
        if link.child[0] == NONE {
            tree.order.push(link.id);
        } else {
            stack.push((link.child[1], index));
            stack.push((link.child[0], NONE));
        }
    }
    // Children come after their parent, so this runs backwards.
    for i in (0..tree.nodes.len()).rev() {
        let right = tree.nodes[i].right as usize;
        tree.nodes[i].count = if right == 0 { 1 } else { tree.nodes[i + 1].count + tree.nodes[right].count };
    }
}
