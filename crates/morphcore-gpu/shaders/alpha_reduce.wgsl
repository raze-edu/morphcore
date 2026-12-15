// MorphCore Phase 2 GPU Alpha Reduction Compute Shader
// Computes tight non-transparent AABB (atomicMin/atomicMax) and 64x64 1-bit alpha bitmask (512 bytes).

struct AlphaReduceParams {
    width: u32,
    height: u32,
    alpha_eps: f32,
    _pad: u32,
};

struct AlphaReduceResult {
    min_x: atomic<u32>,
    min_y: atomic<u32>,
    max_x: atomic<u32>,
    max_y: atomic<u32>,
    bitmask: array<atomic<u32>, 128>,
};

@group(0) @binding(0) var<uniform> params: AlphaReduceParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> result: AlphaReduceResult;

var<workgroup> wg_min_x: atomic<u32>;
var<workgroup> wg_min_y: atomic<u32>;
var<workgroup> wg_max_x: atomic<u32>;
var<workgroup> wg_max_y: atomic<u32>;
var<workgroup> wg_any: atomic<u32>;
var<workgroup> wg_bitmask: array<atomic<u32>, 128>;

@compute @workgroup_size(8, 8, 1)
fn cs_alpha_reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let local_idx = lid.y * 8u + lid.x;

    if (local_idx == 0u) {
        atomicStore(&wg_min_x, 0xffffffffu);
        atomicStore(&wg_min_y, 0xffffffffu);
        atomicStore(&wg_max_x, 0u);
        atomicStore(&wg_max_y, 0u);
        atomicStore(&wg_any, 0u);
    }
    atomicStore(&wg_bitmask[local_idx], 0u);
    atomicStore(&wg_bitmask[local_idx + 64u], 0u);
    workgroupBarrier();

    let x = gid.x;
    let y = gid.y;
    if (x < params.width && y < params.height) {
        let texel = textureLoad(src_tex, vec2<i32>(i32(x), i32(y)), 0);
        if (texel.a > params.alpha_eps) {
            atomicMin(&wg_min_x, x);
            atomicMin(&wg_min_y, y);
            atomicMax(&wg_max_x, x);
            atomicMax(&wg_max_y, y);
            atomicStore(&wg_any, 1u);

            let gx = min((x * 64u) / params.width, 63u);
            let gy = min((y * 64u) / params.height, 63u);
            let bit_idx = gy * 64u + gx;
            let word_idx = bit_idx >> 5u;
            let bit_mask = 1u << (bit_idx & 31u);
            atomicOr(&wg_bitmask[word_idx], bit_mask);
        }
    }
    workgroupBarrier();

    if (local_idx == 0u && atomicLoad(&wg_any) != 0u) {
        atomicMin(&result.min_x, atomicLoad(&wg_min_x));
        atomicMin(&result.min_y, atomicLoad(&wg_min_y));
        atomicMax(&result.max_x, atomicLoad(&wg_max_x));
        atomicMax(&result.max_y, atomicLoad(&wg_max_y));
    }

    let b0 = atomicLoad(&wg_bitmask[local_idx]);
    if (b0 != 0u) {
        atomicOr(&result.bitmask[local_idx], b0);
    }
    let b1 = atomicLoad(&wg_bitmask[local_idx + 64u]);
    if (b1 != 0u) {
        atomicOr(&result.bitmask[local_idx + 64u], b1);
    }
}
