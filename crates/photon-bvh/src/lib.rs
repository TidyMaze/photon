//! Binned SAH BVH2 collapsed into the 8-wide compressed BVH of Ylitie, Karras and Laine (2017).

mod bvh2;
mod reinsert;
mod split;
mod wide;

use wasm_bindgen::prelude::*;

/// Wide levels from the root to a leaf. `bvh.wgsl` sizes its stack from it.
pub const MAX_DEPTH: u32 = 24;

/// Splits and reinsertion only below this: on a mesh of a million they cost load time and no ray got faster.
pub const OPTIMISE_UP_TO: usize = 200_000;

pub struct Bvh {
    /// 20 words per node.
    pub nodes: Vec<u32>,
    /// 12 floats per reference. A triangle split between leaves is stored once in each.
    pub triangles: Vec<f32>,
}

pub fn build(positions: &[f32], indices: &[u32]) -> Result<Bvh, String> {
    validate(positions, indices)?;
    let mut tree = bvh2::build(positions, indices);
    if indices.len() / 3 <= OPTIMISE_UP_TO {
        reinsert::optimise(&mut tree);
    }
    let (bvh, depth) = wide::collapse(&tree, positions, indices);
    if depth <= MAX_DEPTH {
        return Ok(bvh);
    }
    // Reinsertion does not bound the depth: a tree the shader stack cannot hold is rebuilt without it.
    Ok(wide::collapse(&bvh2::build(positions, indices), positions, indices).0)
}

fn validate(positions: &[f32], indices: &[u32]) -> Result<(), String> {
    if positions.len() % 3 != 0 || indices.len() % 3 != 0 {
        return Err("positions and indices must come in threes".into());
    }
    if indices.len() / 3 > 3 << MAX_DEPTH {
        return Err("too many triangles".into());
    }
    if let Some(index) = indices.iter().find(|&&i| i as usize >= positions.len() / 3) {
        return Err(format!("vertex index {index} is out of range"));
    }
    if positions.iter().any(|p| !p.is_finite()) {
        return Err("positions must be finite".into());
    }
    Ok(())
}

#[wasm_bindgen]
pub struct WasmBvh(Bvh);

#[wasm_bindgen]
impl WasmBvh {
    pub fn take_nodes(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.0.nodes)
    }

    pub fn take_triangles(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.0.triangles)
    }
}

#[wasm_bindgen]
pub fn build_bvh(positions: &[f32], indices: &[u32]) -> Result<WasmBvh, JsError> {
    build(positions, indices).map(WasmBvh).map_err(|message| JsError::new(&message))
}

#[cfg(test)]
mod tests;
