//! MorphCore flat C11-ABI FFI surface.
//!
//! Exposes an opaque [`McEngine`] handle and 64-bit generational [`NodeId`]
//! (`uint64_t`) handles for zero-overhead bindings across C, Python, Lua, C#, or Go.

use morphcore_core::arena::NodeId;
use morphcore_core::color::Oklch;
use morphcore_core::gpu_types::{GpuNodeInstance, ShapeKind};
use morphcore_core::scene::SceneSoA;
use morphcore_core::spring::SpringParams;

/// Packed semantic version `0.1.0` -> `0x00_01_00`.
pub const MC_VERSION: u32 = 0x00_01_00;

/// Error code returned when a required pointer argument is null.
pub const MC_ERR_NULL_PTR: i32 = -1;
/// Error code returned when a submitted command buffer fails decoding.
pub const MC_ERR_INVALID_CMD: i32 = -2;

/// Opaque MorphCore engine handle exposed across the C-ABI boundary.
pub struct McEngine {
    scene: SceneSoA,
}

impl McEngine {
    #[inline]
    pub fn scene(&self) -> &SceneSoA {
        &self.scene
    }

    #[inline]
    pub fn scene_mut(&mut self) -> &mut SceneSoA {
        &mut self.scene
    }
}

#[inline]
fn shape_from_u8(kind: u8) -> Option<ShapeKind> {
    match kind {
        0 => Some(ShapeKind::Circle),
        1 => Some(ShapeKind::RoundedRect),
        2 => Some(ShapeKind::Squircle),
        3 => Some(ShapeKind::RegularPolygon),
        4 => Some(ShapeKind::Star),
        5 => Some(ShapeKind::Capsule),
        6 => Some(ShapeKind::VectorPath),
        _ => None,
    }
}

/// Returns the packed MorphCore ABI version `(major << 16) | (minor << 8) | patch`.
#[unsafe(no_mangle)]
pub extern "C" fn mc_version() -> u32 {
    MC_VERSION
}

/// Creates a new [`McEngine`] instance pre-allocated for `initial_capacity` nodes.
///
/// The returned pointer must eventually be freed via [`mc_engine_destroy`].
#[unsafe(no_mangle)]
pub extern "C" fn mc_engine_create(initial_capacity: u32) -> *mut McEngine {
    let engine = Box::new(McEngine {
        scene: SceneSoA::with_capacity(initial_capacity as usize),
    });
    Box::into_raw(engine)
}

/// Destroys an [`McEngine`] created by [`mc_engine_create`]. Safe to call with `NULL`.
///
/// # Safety
/// `engine` must be either `NULL` or a valid pointer previously returned by [`mc_engine_create`]
/// that has not already been destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_engine_destroy(engine: *mut McEngine) {
    if !engine.is_null() {
        // SAFETY: Caller guarantees `engine` came from `Box::into_raw` and is uniquely owned here.
        unsafe {
            drop(Box::from_raw(engine));
        }
    }
}

/// Creates a new scene node under `parent_id` (`0` for root) and returns its `uint64_t` [`NodeId`].
///
/// Returns `0` (`MC_NODE_INVALID`) if `engine` is `NULL`.
///
/// # Safety
/// `engine` must be `NULL` or a valid, uniquely borrowed pointer to [`McEngine`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_node_create(engine: *mut McEngine, parent_id: u64) -> u64 {
    if engine.is_null() {
        return NodeId::INVALID.to_raw();
    }
    // SAFETY: Caller guarantees `engine` is valid and unaliased for the duration of the call.
    let engine = unsafe { &mut *engine };
    engine.scene.create_node(NodeId::from_raw(parent_id)).to_raw()
}

/// Destroys the node identified by `node_id`.
///
/// Returns `false` if `engine` is `NULL` or `node_id` is invalid/stale.
///
/// # Safety
/// `engine` must be `NULL` or a valid, uniquely borrowed pointer to [`McEngine`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_node_destroy(engine: *mut McEngine, node_id: u64) -> bool {
    if engine.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `engine` is valid and unaliased.
    let engine = unsafe { &mut *engine };
    engine.scene.destroy_node(NodeId::from_raw(node_id))
}

/// Decodes and applies a compact binary command buffer in zero heap allocations.
///
/// Returns the number of commands executed (`>= 0`), or a negative error code
/// (`MC_ERR_NULL_PTR = -1`, `MC_ERR_INVALID_CMD = -2`).
///
/// # Safety
/// `engine` must be a valid pointer to [`McEngine`], and if `len > 0`, `data` must
/// point to at least `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_submit_commands(
    engine: *mut McEngine,
    data: *const u8,
    len: usize,
) -> i32 {
    if engine.is_null() || (len > 0 && data.is_null()) {
        return MC_ERR_NULL_PTR;
    }
    if len == 0 {
        return 0;
    }
    // SAFETY: `engine` is valid and `data` is non-null with `len` readable bytes.
    let engine = unsafe { &mut *engine };
    let slice = unsafe { core::slice::from_raw_parts(data, len) };
    match engine.scene.apply_command_buffer(slice) {
        Ok(count) => i32::try_from(count).unwrap_or(i32::MAX),
        Err(_) => MC_ERR_INVALID_CMD,
    }
}

/// Advances all active spring animations by `dt_sec` and updates the GPU instance buffer in-place.
///
/// # Safety
/// `engine` must be `NULL` or a valid, uniquely borrowed pointer to [`McEngine`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_step_frame(engine: *mut McEngine, dt_sec: f32) {
    if engine.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `engine` is valid and unaliased.
    let engine = unsafe { &mut *engine };
    engine.scene.step_frame(dt_sec);
}

/// Returns the number of currently active nodes in the engine.
///
/// # Safety
/// `engine` must be `NULL` or a valid shared pointer to [`McEngine`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_node_count(engine: *const McEngine) -> usize {
    if engine.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `engine` is valid for shared access.
    let engine = unsafe { &*engine };
    engine.scene.len()
}

/// Performs front-to-back AABB hit-testing at logical coordinates `(x, y)`.
///
/// Returns the topmost hit `NodeId`, or `0` (`MC_NODE_INVALID`) if no node was hit.
///
/// # Safety
/// `engine` must be `NULL` or a valid shared pointer to [`McEngine`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_hit_test_aabb(engine: *const McEngine, x: f32, y: f32) -> u64 {
    if engine.is_null() {
        return NodeId::INVALID.to_raw();
    }
    // SAFETY: Caller guarantees `engine` is valid for shared access.
    let engine = unsafe { &*engine };
    engine.scene.hit_test_aabb(x, y).to_raw()
}

/// Sets a node's center position, half-extents, and rotation in radians.
///
/// # Safety
/// `engine` must be `NULL` or a valid, uniquely borrowed pointer to [`McEngine`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_set_node_transform(
    engine: *mut McEngine,
    node_id: u64,
    center_x: f32,
    center_y: f32,
    half_width: f32,
    half_height: f32,
    rotation_rad: f32,
) -> bool {
    if engine.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `engine` is valid and unaliased.
    let engine = unsafe { &mut *engine };
    engine.scene.set_transform(
        NodeId::from_raw(node_id),
        center_x,
        center_y,
        half_width,
        half_height,
        rotation_rad,
    )
}

/// Sets a node's analytical shape primitive (`ShapeKind` discriminant) and parameters.
///
/// # Safety
/// `engine` must be `NULL` or a valid, uniquely borrowed pointer to [`McEngine`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_set_node_shape(
    engine: *mut McEngine,
    node_id: u64,
    shape_kind: u8,
    param0: f32,
    param1: f32,
) -> bool {
    if engine.is_null() {
        return false;
    }
    let Some(shape) = shape_from_u8(shape_kind) else {
        return false;
    };
    // SAFETY: Caller guarantees `engine` is valid and unaliased.
    let engine = unsafe { &mut *engine };
    engine
        .scene
        .set_shape(NodeId::from_raw(node_id), shape, param0, param1)
}

/// Sets a node's solid fill color from OKLCH (`l`, `c`, `h_deg`, `alpha`).
///
/// # Safety
/// `engine` must be `NULL` or a valid, uniquely borrowed pointer to [`McEngine`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_set_node_fill_oklch(
    engine: *mut McEngine,
    node_id: u64,
    l: f32,
    c: f32,
    h_deg: f32,
    alpha: f32,
) -> bool {
    if engine.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `engine` is valid and unaliased.
    let engine = unsafe { &mut *engine };
    engine
        .scene
        .set_fill_oklch(NodeId::from_raw(node_id), Oklch::new(l, c, h_deg, alpha))
}

/// Starts a spring-driven shape morph toward `target_shape` and `target_param0`.
///
/// # Safety
/// `engine` must be `NULL` or a valid, uniquely borrowed pointer to [`McEngine`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_start_morph(
    engine: *mut McEngine,
    node_id: u64,
    target_shape: u8,
    target_param0: f32,
    stiffness: f32,
    damping: f32,
    mass: f32,
) -> bool {
    if engine.is_null() {
        return false;
    }
    let Some(shape) = shape_from_u8(target_shape) else {
        return false;
    };
    // SAFETY: Caller guarantees `engine` is valid and unaliased.
    let engine = unsafe { &mut *engine };
    engine.scene.start_morph(
        NodeId::from_raw(node_id),
        shape,
        target_param0,
        None,
        SpringParams::new(stiffness, damping, mass),
    )
}

/// Returns a read-only pointer to the packed `GpuNodeInstance` array (128 bytes/instance)
/// and writes the instance count to `out_count` if non-null.
///
/// # Safety
/// `engine` and `out_count` (if non-null) must be valid pointers. The returned pointer is
/// invalidated by any subsequent mutating call on `engine`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mc_gpu_instances_ptr(
    engine: *const McEngine,
    out_count: *mut usize,
) -> *const GpuNodeInstance {
    if engine.is_null() {
        if !out_count.is_null() {
            // SAFETY: Caller guarantees `out_count` is valid for write.
            unsafe { *out_count = 0 };
        }
        return core::ptr::null();
    }
    // SAFETY: Caller guarantees `engine` is valid for shared access.
    let engine = unsafe { &*engine };
    let slice = engine.scene.gpu_instances();
    if !out_count.is_null() {
        // SAFETY: Caller guarantees `out_count` is valid for write.
        unsafe { *out_count = slice.len() };
    }
    slice.as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;
    use morphcore_core::cmd::{CmdEncoder, Command};
    use morphcore_core::color::Oklab;

    #[test]
    fn c_abi_lifecycle_and_hit_test() {
        assert_eq!(mc_version(), MC_VERSION);

        let engine = mc_engine_create(64);
        assert!(!engine.is_null());

        unsafe {
            assert_eq!(mc_node_count(engine), 0);

            let n1 = mc_node_create(engine, 0);
            let n2 = mc_node_create(engine, n1);
            assert_ne!(n1, 0);
            assert_ne!(n2, 0);
            assert_eq!(mc_node_count(engine), 2);

            assert!(mc_set_node_transform(engine, n1, 100.0, 100.0, 50.0, 50.0, 0.0));
            assert!(mc_set_node_transform(engine, n2, 110.0, 110.0, 20.0, 20.0, 0.0));
            assert!(mc_set_node_shape(engine, n1, ShapeKind::Circle as u8, 0.0, 0.0));
            assert!(mc_set_node_fill_oklch(engine, n1, 0.7, 0.14, 240.0, 1.0));
            assert!(mc_start_morph(
                engine,
                n1,
                ShapeKind::Squircle as u8,
                12.0,
                280.0,
                24.0,
                1.0
            ));

            // Submit a command buffer updating n2 transform/z_index.
            let mut enc = CmdEncoder::new();
            enc.encode(&Command::SetTransform {
                node: NodeId::from_raw(n2),
                center_x: 110.0,
                center_y: 110.0,
                half_width: 20.0,
                half_height: 20.0,
                rotation_rad: 0.0,
                z_index: 5,
            });
            enc.encode(&Command::SetFill {
                node: NodeId::from_raw(n2),
                fill_kind: morphcore_core::gpu_types::FillKind::Solid,
                color_a: Oklab::new(0.8, 0.05, 0.1, 1.0),
                color_b: Oklab::new(0.8, 0.05, 0.1, 1.0),
                grad_geom: [0.0; 4],
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                opacity: 1.0,
            });
            let bytes = enc.as_bytes();
            assert_eq!(mc_submit_commands(engine, bytes.as_ptr(), bytes.len()), 2);

            mc_step_frame(engine, 1.0 / 120.0);

            let mut count = 0usize;
            let ptr = mc_gpu_instances_ptr(engine, &mut count);
            assert!(!ptr.is_null());
            assert_eq!(count, 2);

            // n2 has higher z_index (5 > 0) and overlaps (110, 110).
            assert_eq!(mc_hit_test_aabb(engine, 110.0, 110.0), n2);
            // (60, 60) hits only n1.
            assert_eq!(mc_hit_test_aabb(engine, 60.0, 60.0), n1);
            // (500, 500) misses everything.
            assert_eq!(mc_hit_test_aabb(engine, 500.0, 500.0), 0);

            assert!(mc_node_destroy(engine, n2));
            assert!(!mc_node_destroy(engine, n2));
            assert_eq!(mc_node_count(engine), 1);

            // Null safety and malformed command buffer checks.
            assert_eq!(mc_submit_commands(engine, [255u8].as_ptr(), 1), MC_ERR_INVALID_CMD);
            assert_eq!(mc_submit_commands(core::ptr::null_mut(), bytes.as_ptr(), bytes.len()), MC_ERR_NULL_PTR);

            mc_engine_destroy(engine);
            mc_engine_destroy(core::ptr::null_mut());
        }
    }
}
