#ifndef MORPHCORE_H
#define MORPHCORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to a MorphCore runtime engine instance. */
typedef struct McEngine McEngine;

/** 64-bit generational node handle (32-bit generation | 32-bit index). */
typedef uint64_t McNodeId;

/** Sentinel representing an invalid or null node handle. */
#define MC_NODE_INVALID ((McNodeId)0)

/** Return codes for mc_submit_commands. */
#define MC_ERR_NULL_PTR (-1)
#define MC_ERR_INVALID_CMD (-2)

/** Analytical and vector shape primitives (matches morphcore_core::gpu_types::ShapeKind). */
typedef enum McShapeKind {
    MC_SHAPE_CIRCLE = 0,
    MC_SHAPE_ROUNDED_RECT = 1,
    MC_SHAPE_SQUIRCLE = 2,
    MC_SHAPE_REGULAR_POLYGON = 3,
    MC_SHAPE_STAR = 4,
    MC_SHAPE_CAPSULE = 5,
    MC_SHAPE_VECTOR_PATH = 6
} McShapeKind;

/** CSG combination modes (matches morphcore_core::gpu_types::CsgOp). */
typedef enum McCsgOp {
    MC_CSG_NONE = 0,
    MC_CSG_UNION = 1,
    MC_CSG_SUBTRACT = 2,
    MC_CSG_INTERSECT = 3,
    MC_CSG_SMOOTH_MIN = 4
} McCsgOp;

/** Fill modes (matches morphcore_core::gpu_types::FillKind). */
typedef enum McFillKind {
    MC_FILL_SOLID = 0,
    MC_FILL_LINEAR_GRADIENT = 1,
    MC_FILL_RADIAL_GRADIENT = 2,
    MC_FILL_CONIC_GRADIENT = 3,
    MC_FILL_MESH_GRADIENT = 4,
    MC_FILL_PROCEDURAL = 5,
    MC_FILL_TEXTURE_RGBA = 6,
    MC_FILL_VIDEO_NV12 = 7,
    MC_FILL_MSDF_TEXT = 8
} McFillKind;

/** Packed 128-byte GPU instance layout (matches morphcore_core::gpu_types::GpuNodeInstance). */
typedef struct McGpuNodeInstance {
    float pos_size[4];
    float params_a[4];
    float params_b[4];
    float color_a[4];
    float color_b[4];
    float grad_geom[4];
    float uv_rect[4];
    uint32_t flags[4];
} McGpuNodeInstance;

/** Returns the packed ABI version: (major << 16) | (minor << 8) | patch. */
uint32_t mc_version(void);

/** Creates a new engine instance pre-allocated for `initial_capacity` nodes. */
McEngine* mc_engine_create(uint32_t initial_capacity);

/** Destroys an engine instance created by `mc_engine_create`. Safe on NULL. */
void mc_engine_destroy(McEngine* engine);

/** Creates a new node under `parent_id` (`MC_NODE_INVALID` for root). */
McNodeId mc_node_create(McEngine* engine, McNodeId parent_id);

/** Destroys `node_id` in O(1) time. Returns false if invalid or already freed. */
bool mc_node_destroy(McEngine* engine, McNodeId node_id);

/** Decodes and executes a compact binary command buffer in zero heap allocations.
 *  Returns the number of commands applied (>= 0), or a negative MC_ERR_* code. */
int32_t mc_submit_commands(McEngine* engine, const uint8_t* data, size_t len);

/** Advances all active springs by `dt_sec` and updates GPU instances in-place. */
void mc_step_frame(McEngine* engine, float dt_sec);

/** Returns the number of currently active nodes in the scene. */
size_t mc_node_count(const McEngine* engine);

/** Front-to-back AABB hit test at logical coordinates (x, y).
 *  Returns the topmost hit McNodeId or MC_NODE_INVALID if none. */
McNodeId mc_hit_test_aabb(const McEngine* engine, float x, float y);

/** Sets node center position, half-extents, and rotation in radians. */
bool mc_set_node_transform(
    McEngine* engine,
    McNodeId node_id,
    float center_x,
    float center_y,
    float half_width,
    float half_height,
    float rotation_rad
);

/** Sets node analytical shape primitive (`McShapeKind`) and shape parameters. */
bool mc_set_node_shape(
    McEngine* engine,
    McNodeId node_id,
    uint8_t shape_kind,
    float param0,
    float param1
);

/** Sets node solid fill in perceptual OKLCH space (l in [0,1], c >= 0, h_deg in [0,360), alpha in [0,1]). */
bool mc_set_node_fill_oklch(
    McEngine* engine,
    McNodeId node_id,
    float l,
    float c,
    float h_deg,
    float alpha
);

/** Starts an interruptible spring-driven shape morph toward `target_shape` and `target_param0`. */
bool mc_start_morph(
    McEngine* engine,
    McNodeId node_id,
    uint8_t target_shape,
    float target_param0,
    float stiffness,
    float damping,
    float mass
);

/** Returns a read-only pointer to the contiguous SSBO instance array and its element count. */
const McGpuNodeInstance* mc_gpu_instances_ptr(const McEngine* engine, size_t* out_count);

#ifdef __cplusplus
}
#endif

#endif /* MORPHCORE_H */
