// MorphCore Phase 4 GPU NV12 Video Pipeline (BT.709 YUV->Linear sRGB)
// Supports both analytical SDF masks (+ SDF morph/CSG) and live-morphing N-vertex Bezier point-rings.

struct FrameUniforms {
    viewport: vec4<f32>,    // [width, height, dpi_scale, time_sec]
    camera: vec4<f32>,      // [pan_x, pan_y, zoom, theme_mix_t]
    focus_color: vec4<f32>, // [L, a, b, alpha] in OKLab
    counts: vec4<u32>,      // [instance_count, ring_n, total_vertices, frame_flags]
};

struct ThemeUbo {
    tokens: array<vec4<f32>, 256>,
};

struct GpuNodeInstance {
    pos_size: vec4<f32>,   // [center_x, center_y, half_width, half_height]
    params_a: vec4<f32>,   // [param0_a, param1_a, elevation_blur, elevation_spread]
    params_b: vec4<f32>,   // [param0_b, morph_t, smooth_k, rotation_rad]
    color_a: vec4<f32>,    // OKLab [L, a, b, alpha] (tint/opacity; all-zero defaults to white alpha=1)
    color_b: vec4<f32>,    // OKLab [L, a, b, alpha]
    grad_geom: vec4<f32>,  // [start_x, start_y, end_x, end_y]
    uv_rect: vec4<f32>,    // [u0, v0, u1, v1]
    flags: vec4<u32>,      // [packed_kinds, packed_tokens, node_flags, path_vertex_offset]
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> theme: ThemeUbo;
@group(0) @binding(2) var<storage, read> instances: array<GpuNodeInstance>;
@group(0) @binding(3) var<storage, read> src_vertices: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> dst_vertices: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> morphed_vertices_rw: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> morphed_vertices_ro: array<vec2<f32>>;
@group(0) @binding(7) var y_tex: texture_2d<f32>;
@group(0) @binding(8) var uv_tex: texture_2d<f32>;
@group(0) @binding(9) var nv12_sampler: sampler;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_offset: vec2<f32>,
    @location(1) @interpolate(flat) instance_idx: u32,
};

const PI: f32 = 3.14159265359;

const SHAPE_CIRCLE: u32 = 0u;
const SHAPE_ROUNDED_RECT: u32 = 1u;
const SHAPE_SQUIRCLE: u32 = 2u;
const SHAPE_REGULAR_POLYGON: u32 = 3u;
const SHAPE_STAR: u32 = 4u;
const SHAPE_CAPSULE: u32 = 5u;
const SHAPE_VECTOR_PATH: u32 = 6u;

const CSG_NONE: u32 = 0u;
const CSG_UNION: u32 = 1u;
const CSG_SUBTRACT: u32 = 2u;
const CSG_INTERSECT: u32 = 3u;
const CSG_SMOOTH_MIN: u32 = 4u;

const FLAG_VISIBLE: u32 = 1u;
const FLAG_FOCUSED: u32 = 2u;
const FLAG_USE_TOKEN_A: u32 = 4u;

// --- Compute Stage: 120Hz Bezier Point-Ring Interpolation ---

@compute @workgroup_size(64)
fn cs_morph(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total_vertices = frame.counts.z;
    if (idx >= total_vertices) {
        return;
    }

    let ring_n = max(frame.counts.y, 1u);
    let path_idx = idx / ring_n;
    let t = clamp(instances[path_idx].params_b.y, 0.0, 1.0);
    morphed_vertices_rw[idx] = mix(src_vertices[idx], dst_vertices[idx], t);
}

// --- Vertex Stage ---

fn rotate_2d(v: vec2<f32>, angle: f32) -> vec2<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec2<f32>(v.x * c - v.y * s, v.x * s + v.y * c);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_idx: u32,
    @builtin(instance_index) instance_idx: u32,
) -> VertexOut {
    var out: VertexOut;
    out.instance_idx = instance_idx;

    let inst = instances[instance_idx];
    if ((inst.flags.z & FLAG_VISIBLE) == 0u) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.world_offset = vec2<f32>(0.0, 0.0);
        return out;
    }

    var corner = vec2<f32>(0.0, 0.0);
    switch (vertex_idx) {
        case 0u: { corner = vec2<f32>(-1.0, -1.0); }
        case 1u: { corner = vec2<f32>( 1.0, -1.0); }
        case 2u: { corner = vec2<f32>(-1.0,  1.0); }
        case 3u: { corner = vec2<f32>(-1.0,  1.0); }
        case 4u: { corner = vec2<f32>( 1.0, -1.0); }
        default: { corner = vec2<f32>( 1.0,  1.0); }
    }

    let half_size = max(inst.pos_size.zw, vec2<f32>(0.0));
    let blur = max(inst.params_a.z, 0.0);
    let spread = max(inst.params_a.w, 0.0);
    let focus_pad = select(0.0, 8.0, (inst.flags.z & FLAG_FOCUSED) != 0u);
    let aa_pad = 4.0;
    let shadow_pad = select(0.0, blur * 1.5 + spread + blur * 0.35, blur > 0.0 || spread > 0.0);
    let pad = aa_pad + focus_pad + shadow_pad;

    let rot = inst.params_b.w;
    let c = abs(cos(rot));
    let s = abs(sin(rot));
    let rot_half = vec2<f32>(
        c * half_size.x + s * half_size.y,
        s * half_size.x + c * half_size.y,
    ) + vec2<f32>(pad);

    let world_offset = corner * rot_half;
    let world_pos = inst.pos_size.xy + world_offset;
    let screen_pos = (world_pos - frame.camera.xy) * frame.camera.z;

    let inv_vp = 1.0 / max(frame.viewport.xy, vec2<f32>(1.0));
    let ndc_x = screen_pos.x * inv_vp.x * 2.0 - 1.0;
    let ndc_y = 1.0 - screen_pos.y * inv_vp.y * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.world_offset = world_offset;
    return out;
}

// --- Analytical SDF Primitives ---

fn sd_circle(p: vec2<f32>, half_size: vec2<f32>, param0: f32) -> f32 {
    let default_r = min(half_size.x, half_size.y);
    let r = select(default_r, param0, param0 > 0.0);
    return length(p) - r;
}

fn sd_rounded_rect(p: vec2<f32>, half_size: vec2<f32>, param0: f32) -> f32 {
    let max_r = min(half_size.x, half_size.y);
    let r = clamp(param0, 0.0, max_r);
    let q = abs(p) - (half_size - vec2<f32>(r));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn sd_squircle(p: vec2<f32>, half_size: vec2<f32>, param0: f32) -> f32 {
    let b = max(half_size, vec2<f32>(1e-4));
    let n = clamp(select(param0, 4.0, param0 < 1.5), 2.0, 16.0);
    let u = abs(p) / b;
    let m = max(u.x, u.y);
    if (m < 1e-6) {
        return -min(b.x, b.y);
    }
    let ux = u.x / m;
    let uy = u.y / m;
    let sum = pow(ux, n) + pow(uy, n);
    let g = m * pow(sum, 1.0 / n);
    let f = g - 1.0;

    let gx = pow(clamp(u.x / g, 0.0, 1.0), n - 1.0) / b.x;
    let gy = pow(clamp(u.y / g, 0.0, 1.0), n - 1.0) / b.y;
    let grad_len = max(length(vec2<f32>(gx, gy)), 1e-6);
    return f / grad_len;
}

fn sd_regular_polygon(p_in: vec2<f32>, half_size: vec2<f32>, param0: f32) -> f32 {
    let r = min(half_size.x, half_size.y);
    let n = clamp(round(select(param0, 6.0, param0 < 3.0)), 3.0, 32.0);
    let an = PI / n;
    let acs = vec2<f32>(cos(an), sin(an));

    if (length(p_in) < 1e-6) {
        return -r * acs.x;
    }

    var p = vec2<f32>(abs(p_in.x), -p_in.y);
    let a = atan2(p.x, p.y);
    let sector = 2.0 * an;
    let bn = a - sector * floor(a / sector) - an;
    p = length(p) * vec2<f32>(cos(bn), abs(sin(bn)));
    p = p - r * acs;
    p.y = p.y + clamp(-p.y, 0.0, r * acs.y);
    return length(p) * sign(p.x);
}

fn sd_star(p_in: vec2<f32>, half_size: vec2<f32>, param0: f32, param1: f32) -> f32 {
    let r = min(half_size.x, half_size.y);
    let n = clamp(round(select(param0, 5.0, param0 < 3.0)), 3.0, 32.0);
    let rf = clamp(select(param1, 0.45, param1 <= 0.0 || param1 >= 1.0), 0.1, 0.95);
    let an = PI / n;

    if (length(p_in) < 1e-6) {
        return -r * rf;
    }

    let p = vec2<f32>(abs(p_in.x), -p_in.y);
    let a = atan2(p.x, p.y);
    let sector = 2.0 * an;
    let m = a - sector * floor(a / sector);
    let folded = select(sector - m, m, m <= an);

    let q = length(p) * vec2<f32>(sin(folded), cos(folded));
    let v0 = vec2<f32>(0.0, r);
    let v1 = r * rf * vec2<f32>(sin(an), cos(an));
    let e = v1 - v0;
    let w = q - v0;
    let h = clamp(dot(w, e) / max(dot(e, e), 1e-6), 0.0, 1.0);
    let d_seg = length(w - e * h);
    let cross_val = e.x * w.y - e.y * w.x;
    let sgn = select(-1.0, 1.0, cross_val > 0.0);
    return d_seg * sgn;
}

fn sd_capsule(p: vec2<f32>, half_size: vec2<f32>) -> f32 {
    let r = min(half_size.x, half_size.y);
    let inner = max(half_size - vec2<f32>(r), vec2<f32>(0.0));
    let q = max(abs(p) - inner, vec2<f32>(0.0));
    return length(q) - r;
}

fn eval_shape(kind: u32, p: vec2<f32>, half_size: vec2<f32>, param0: f32, param1: f32) -> f32 {
    switch (kind) {
        case SHAPE_CIRCLE: { return sd_circle(p, half_size, param0); }
        case SHAPE_ROUNDED_RECT: { return sd_rounded_rect(p, half_size, param0); }
        case SHAPE_SQUIRCLE: { return sd_squircle(p, half_size, param0); }
        case SHAPE_REGULAR_POLYGON: { return sd_regular_polygon(p, half_size, param0); }
        case SHAPE_STAR: { return sd_star(p, half_size, param0, param1); }
        case SHAPE_CAPSULE: { return sd_capsule(p, half_size); }
        default: { return sd_rounded_rect(p, half_size, param0); }
    }
}

fn eval_combined_sdf(inst: GpuNodeInstance, p: vec2<f32>) -> f32 {
    let kinds = inst.flags.x;
    let shape_a = kinds & 0xffu;
    let shape_b = (kinds >> 8u) & 0xffu;
    let csg_op = (kinds >> 24u) & 0xffu;

    let half_size = max(inst.pos_size.zw, vec2<f32>(0.5));
    let param0_a = inst.params_a.x;
    let param1_a = inst.params_a.y;
    let param0_b = inst.params_b.x;
    let morph_t = clamp(inst.params_b.y, 0.0, 1.0);
    let smooth_k = max(inst.params_b.z, 1e-4);

    let d_a = eval_shape(shape_a, p, half_size, param0_a, param1_a);

    if (csg_op == CSG_NONE) {
        if (morph_t <= 0.0001) {
            return d_a;
        }
        let d_b = eval_shape(shape_b, p, half_size, param0_b, param1_a);
        return (1.0 - morph_t) * d_a + morph_t * d_b;
    }

    let use_offset = (shape_a != SHAPE_STAR) && (shape_b != SHAPE_STAR) && (abs(param1_a) > 1e-5);
    let p_b = select(p, p - vec2<f32>(param1_a, 0.0), use_offset);
    let d_b = eval_shape(shape_b, p_b, half_size, param0_b, param1_a);

    var d_csg = d_a;
    switch (csg_op) {
        case CSG_UNION: { d_csg = min(d_a, d_b); }
        case CSG_SUBTRACT: { d_csg = max(d_a, -d_b); }
        case CSG_INTERSECT: { d_csg = max(d_a, d_b); }
        case CSG_SMOOTH_MIN: {
            let h = max(smooth_k - abs(d_a - d_b), 0.0) / smooth_k;
            d_csg = min(d_a, d_b) - h * h * smooth_k * 0.25;
        }
        default: { d_csg = d_a; }
    }
    return d_csg;
}

// --- Normalized N-Vertex Bezier Point-Ring Distance ---

fn eval_ring_sdf(p: vec2<f32>, half_size: vec2<f32>, start: u32, ring_n: u32) -> f32 {
    if (ring_n < 3u) {
        return 1e6;
    }

    var d2: f32 = 1e20;
    var winding: i32 = 0;

    var prev = morphed_vertices_ro[start + ring_n - 1u] * half_size;
    for (var i: u32 = 0u; i < ring_n; i = i + 1u) {
        let curr = morphed_vertices_ro[start + i] * half_size;
        let e = curr - prev;
        let w = p - prev;
        let ee = dot(e, e);
        let h = select(0.0, clamp(dot(w, e) / ee, 0.0, 1.0), ee > 1e-12);
        let diff = w - e * h;
        d2 = min(d2, dot(diff, diff));

        let is_left = e.x * w.y - e.y * w.x;
        if (prev.y <= p.y) {
            if (curr.y > p.y && is_left > 0.0) {
                winding = winding + 1;
            }
        } else {
            if (curr.y <= p.y && is_left < 0.0) {
                winding = winding - 1;
            }
        }
        prev = curr;
    }

    let dist = sqrt(d2);
    let sgn = select(1.0, -1.0, winding != 0);
    return dist * sgn;
}

fn eval_mask_distance(inst: GpuNodeInstance, instance_idx: u32, p: vec2<f32>) -> f32 {
    let shape_a = inst.flags.x & 0xffu;
    if (shape_a == SHAPE_VECTOR_PATH) {
        let ring_n = frame.counts.y;
        let start = select(inst.flags.w, instance_idx * ring_n, inst.flags.w == 0u);
        let half_size = max(inst.pos_size.zw, vec2<f32>(0.5));
        return eval_ring_sdf(p, half_size, start, ring_n);
    }
    return eval_combined_sdf(inst, p);
}

// --- Color Conversions: BT.709 NV12 -> linear sRGB, plus OKLab tinting ---

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(low, high, c > vec3<f32>(0.04045));
}

fn nv12_bt709_to_linear_srgb(uv: vec2<f32>) -> vec3<f32> {
    let y_raw = textureSampleLevel(y_tex, nv12_sampler, uv, 0.0).r;
    let uv_raw = textureSampleLevel(uv_tex, nv12_sampler, uv, 0.0).rg;

    // ITU-R BT.709 limited-range (Y: 16..235, Cb/Cr: 16..240)
    let y = clamp((y_raw - 16.0 / 255.0) * (255.0 / 219.0), 0.0, 1.0);
    let cb = (uv_raw.x - 128.0 / 255.0) * (255.0 / 224.0);
    let cr = (uv_raw.y - 128.0 / 255.0) * (255.0 / 224.0);

    let r_srgb = y + 1.5748 * cr;
    let g_srgb = y - 0.18732427 * cb - 0.46812427 * cr;
    let b_srgb = y + 1.8556 * cb;
    let srgb = clamp(vec3<f32>(r_srgb, g_srgb, b_srgb), vec3<f32>(0.0), vec3<f32>(1.0));
    return srgb_to_linear(srgb);
}

fn oklab_to_linear_srgb(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    let b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;

    return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let inst = instances[in.instance_idx];
    let is_visible = (inst.flags.z & FLAG_VISIBLE) != 0u;

    let rot = inst.params_b.w;
    let p = rotate_2d(in.world_offset, -rot);

    // Uniform control flow before fwidth
    let d = eval_mask_distance(inst, in.instance_idx, p);
    let aa = max(fwidth(d), 1e-4);
    let shape_cov = clamp(0.5 - d / aa, 0.0, 1.0);

    let half_size = max(inst.pos_size.zw, vec2<f32>(1e-4));
    let p_norm = p / half_size;
    let local_uv = clamp(p_norm * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let has_uv_rect = dot(abs(inst.uv_rect), vec4<f32>(1.0)) > 1e-5;
    let vid_uv = select(local_uv, mix(inst.uv_rect.xy, inst.uv_rect.zw, local_uv), has_uv_rect);

    let video_linear_rgb = nv12_bt709_to_linear_srgb(vid_uv);

    if (!is_visible) {
        discard;
    }

    let token_a = inst.flags.y & 0xffffu;
    let raw_col_a = select(inst.color_a, theme.tokens[token_a & 255u], (inst.flags.z & FLAG_USE_TOKEN_A) != 0u);
    let has_color = dot(abs(raw_col_a), vec4<f32>(1.0)) > 1e-5;
    let tint_rgb = select(vec3<f32>(1.0), oklab_to_linear_srgb(raw_col_a.xyz), has_color);
    let fill_alpha = select(1.0, clamp(raw_col_a.w, 0.0, 1.0), has_color);

    let final_linear_rgb = video_linear_rgb * tint_rgb;
    let shape_a = shape_cov * fill_alpha;
    var out_premul = vec4<f32>(final_linear_rgb * shape_a, shape_a);

    // Optional soft elevation shadow
    let blur = max(inst.params_a.z, 0.0);
    let spread = inst.params_a.w;
    if (blur > 0.001) {
        let shadow_world_offset = in.world_offset - vec2<f32>(0.0, blur * 0.28);
        let p_shadow = rotate_2d(shadow_world_offset, -rot);
        let d_shadow = eval_mask_distance(inst, in.instance_idx, p_shadow) - spread;
        let shadow_falloff = 1.0 - smoothstep(-blur * 0.3, blur, d_shadow);
        let shadow_a = shadow_falloff * 0.32 * fill_alpha;
        let shadow_premul = vec4<f32>(vec3<f32>(0.0), shadow_a);
        out_premul = out_premul + shadow_premul * (1.0 - out_premul.a);
    }

    // Optional accessible focus ring
    if ((inst.flags.z & FLAG_FOCUSED) != 0u) {
        let ring_d = abs(d - 3.0) - 1.25;
        let ring_cov = clamp(0.5 - ring_d / aa, 0.0, 1.0) * frame.focus_color.w;
        let ring_rgb = oklab_to_linear_srgb(frame.focus_color.xyz);
        let ring_premul = vec4<f32>(ring_rgb * ring_cov, ring_cov);
        out_premul = ring_premul + out_premul * (1.0 - ring_premul.a);
    }

    if (out_premul.a <= 0.0001) {
        discard;
    }
    return out_premul;
}
