// MorphCore Phase 1 Analytical SDF & Perceptual OKLab/OKLCH Renderer

struct FrameUniforms {
    viewport: vec4<f32>,    // [width, height, dpi_scale, time_sec]
    camera: vec4<f32>,      // [pan_x, pan_y, zoom, theme_mix_t]
    focus_color: vec4<f32>, // [L, a, b, alpha] in OKLab
    counts: vec4<u32>,      // [node_count, path_ring_vertices, frame_flags, reserved]
};

struct ThemeUbo {
    tokens: array<vec4<f32>, 256>,
};

struct GpuNodeInstance {
    pos_size: vec4<f32>,   // [center_x, center_y, half_width, half_height]
    params_a: vec4<f32>,   // [param0_a, param1_a, elevation_blur, elevation_spread]
    params_b: vec4<f32>,   // [param0_b, morph_t, smooth_k, rotation_rad]
    color_a: vec4<f32>,    // OKLab [L, a, b, alpha]
    color_b: vec4<f32>,    // OKLab [L, a, b, alpha]
    grad_geom: vec4<f32>,  // [start_x, start_y, end_x, end_y]
    uv_rect: vec4<f32>,    // [u0, v0, u1, v1]
    flags: vec4<u32>,      // [packed_kinds, packed_tokens, node_flags, extra_or_path_offset]
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> theme: ThemeUbo;
@group(0) @binding(2) var<storage, read> instances: array<GpuNodeInstance>;
@group(0) @binding(3) var atlas_tex: texture_2d<f32>;
@group(0) @binding(4) var atlas_sampler: sampler;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_offset: vec2<f32>,
    @location(1) @interpolate(flat) instance_idx: u32,
};

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

const SHAPE_CIRCLE: u32 = 0u;
const SHAPE_ROUNDED_RECT: u32 = 1u;
const SHAPE_SQUIRCLE: u32 = 2u;
const SHAPE_REGULAR_POLYGON: u32 = 3u;
const SHAPE_STAR: u32 = 4u;
const SHAPE_CAPSULE: u32 = 5u;

const CSG_NONE: u32 = 0u;
const CSG_UNION: u32 = 1u;
const CSG_SUBTRACT: u32 = 2u;
const CSG_INTERSECT: u32 = 3u;
const CSG_SMOOTH_MIN: u32 = 4u;

const FILL_SOLID: u32 = 0u;
const FILL_LINEAR_GRADIENT: u32 = 1u;
const FILL_RADIAL_GRADIENT: u32 = 2u;
const FILL_CONIC_GRADIENT: u32 = 3u;
const FILL_MESH_GRADIENT: u32 = 4u;
const FILL_PROCEDURAL: u32 = 5u;
const FILL_TEXTURE_RGBA: u32 = 6u;

const FLAG_VISIBLE: u32 = 1u;
const FLAG_FOCUSED: u32 = 2u;
const FLAG_USE_TOKEN_A: u32 = 4u;
const FLAG_USE_TOKEN_B: u32 = 8u;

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

    // Two triangles covering [-1, 1]^2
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
    let aa_pad = 3.0;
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

// --- Perceptual OKLab / OKLCH Color Math ---

fn mix_oklch_from_oklab(c0: vec4<f32>, c1: vec4<f32>, t_in: f32) -> vec4<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let l = mix(c0.x, c1.x, t);
    let alpha = mix(c0.w, c1.w, t);

    let ch0 = length(c0.yz);
    let ch1 = length(c1.yz);

    if (ch0 < 1e-4 && ch1 < 1e-4) {
        return vec4<f32>(l, mix(c0.yz, c1.yz, t), alpha);
    }

    let h0 = select(atan2(c0.z, c0.y), atan2(c1.z, c1.y), ch0 < 1e-4);
    let h1 = select(atan2(c1.z, c1.y), h0, ch1 < 1e-4);

    let dh = atan2(sin(h1 - h0), cos(h1 - h0));
    let h = h0 + dh * t;
    let ch = mix(ch0, ch1, t);

    return vec4<f32>(l, ch * cos(h), ch * sin(h), alpha);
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

fn resolve_node_colors(inst: GpuNodeInstance) -> array<vec4<f32>, 2> {
    let token_a = inst.flags.y & 0xffffu;
    let token_b = (inst.flags.y >> 16u) & 0xffffu;
    let c_a = select(inst.color_a, theme.tokens[token_a & 255u], (inst.flags.z & FLAG_USE_TOKEN_A) != 0u);
    let c_b = select(inst.color_b, theme.tokens[token_b & 255u], (inst.flags.z & FLAG_USE_TOKEN_B) != 0u);
    return array<vec4<f32>, 2>(c_a, c_b);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let inst = instances[in.instance_idx];
    let is_visible = (inst.flags.z & FLAG_VISIBLE) != 0u;

    let rot = inst.params_b.w;
    let p = rotate_2d(in.world_offset, -rot);

    let d = eval_combined_sdf(inst, p);
    let aa = max(fwidth(d), 1e-4);
    let shape_cov = clamp(0.5 - d / aa, 0.0, 1.0);

    if (!is_visible) {
        discard;
    }

    // Evaluate fill in OKLab/OKLCH and convert to linear sRGB only at final output
    let colors = resolve_node_colors(inst);
    let col_a = colors[0];
    let col_b = colors[1];

    let half_size = max(inst.pos_size.zw, vec2<f32>(1e-4));
    let p_norm = p / half_size;
    let uv = clamp(p_norm * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));

    let has_uv_rect = dot(abs(inst.uv_rect), vec4<f32>(1.0)) > 1e-5;
    let tex_uv = select(uv, mix(inst.uv_rect.xy, inst.uv_rect.zw, uv), has_uv_rect);
    let tex_sample = textureSampleLevel(atlas_tex, atlas_sampler, tex_uv, 0.0);

    let fill_kind = (inst.flags.x >> 16u) & 0xffu;
    let morph_t = clamp(inst.params_b.y, 0.0, 1.0);

    let has_grad = dot(abs(inst.grad_geom), vec4<f32>(1.0)) > 1e-5;
    let gs = select(vec2<f32>(-1.0, 0.0), inst.grad_geom.xy, has_grad);
    let ge = select(vec2<f32>( 1.0, 0.0), inst.grad_geom.zw, has_grad);

    var fill_oklab = col_a;
    var final_linear_rgb = vec3<f32>(0.0);
    var fill_alpha = col_a.w;

    switch (fill_kind) {
        case FILL_SOLID: {
            fill_oklab = mix_oklch_from_oklab(col_a, col_b, morph_t);
            final_linear_rgb = oklab_to_linear_srgb(fill_oklab.xyz);
            fill_alpha = fill_oklab.w;
        }
        case FILL_LINEAR_GRADIENT: {
            let dir = ge - gs;
            let len2 = max(dot(dir, dir), 1e-5);
            let gt = clamp(dot(p_norm - gs, dir) / len2, 0.0, 1.0);
            fill_oklab = mix_oklch_from_oklab(col_a, col_b, gt);
            final_linear_rgb = oklab_to_linear_srgb(fill_oklab.xyz);
            fill_alpha = fill_oklab.w;
        }
        case FILL_RADIAL_GRADIENT: {
            let center = select(vec2<f32>(0.0, 0.0), gs, has_grad);
            let radius = select(1.0, max(length(ge - gs), 1e-4), has_grad && length(ge - gs) > 1e-4);
            let gt = clamp(length(p_norm - center) / radius, 0.0, 1.0);
            fill_oklab = mix_oklch_from_oklab(col_a, col_b, gt);
            final_linear_rgb = oklab_to_linear_srgb(fill_oklab.xyz);
            fill_alpha = fill_oklab.w;
        }
        case FILL_CONIC_GRADIENT: {
            let center = select(vec2<f32>(0.0, 0.0), gs, has_grad);
            let delta = p_norm - center;
            let base_ang = select(0.0, atan2(ge.y - gs.y, ge.x - gs.x), has_grad && length(ge - gs) > 1e-4);
            let ang = atan2(delta.y, delta.x) - base_ang;
            let gt = fract(ang / TWO_PI);
            fill_oklab = mix_oklch_from_oklab(col_a, col_b, gt);
            final_linear_rgb = oklab_to_linear_srgb(fill_oklab.xyz);
            fill_alpha = fill_oklab.w;
        }
        case FILL_MESH_GRADIENT: {
            let mid_c0 = vec4<f32>(mix(col_a.x, col_b.x, 0.5), col_b.y, col_a.z, mix(col_a.w, col_b.w, 0.5));
            let mid_c1 = vec4<f32>(mix(col_a.x, col_b.x, 0.5), col_a.y, col_b.z, mix(col_a.w, col_b.w, 0.5));
            let top = mix_oklch_from_oklab(col_a, mid_c0, uv.x);
            let bot = mix_oklch_from_oklab(mid_c1, col_b, uv.x);
            fill_oklab = mix_oklch_from_oklab(top, bot, uv.y);
            final_linear_rgb = oklab_to_linear_srgb(fill_oklab.xyz);
            fill_alpha = fill_oklab.w;
        }
        case FILL_PROCEDURAL: {
            let t_sec = frame.viewport.w;
            let wave = 0.5 + 0.5 * sin(p_norm.x * 4.0 + t_sec * 1.5) * cos(p_norm.y * 4.0 - t_sec * 1.1);
            fill_oklab = mix_oklch_from_oklab(col_a, col_b, wave);
            final_linear_rgb = oklab_to_linear_srgb(fill_oklab.xyz);
            fill_alpha = fill_oklab.w;
        }
        case FILL_TEXTURE_RGBA: {
            let tint = oklab_to_linear_srgb(col_a.xyz);
            final_linear_rgb = tex_sample.rgb * tint;
            fill_alpha = tex_sample.a * col_a.w;
        }
        default: {
            fill_oklab = mix_oklch_from_oklab(col_a, col_b, morph_t);
            final_linear_rgb = oklab_to_linear_srgb(fill_oklab.xyz);
            fill_alpha = fill_oklab.w;
        }
    }

    let shape_a = shape_cov * fill_alpha;
    var out_premul = vec4<f32>(final_linear_rgb * shape_a, shape_a);

    // Analytical soft elevation shadow behind the shape
    let blur = max(inst.params_a.z, 0.0);
    let spread = inst.params_a.w;
    if (blur > 0.001) {
        let shadow_world_offset = in.world_offset - vec2<f32>(0.0, blur * 0.28);
        let p_shadow = rotate_2d(shadow_world_offset, -rot);
        let d_shadow = eval_combined_sdf(inst, p_shadow) - spread;
        let shadow_falloff = 1.0 - smoothstep(-blur * 0.3, blur, d_shadow);
        let shadow_a = shadow_falloff * 0.32 * fill_alpha;
        let shadow_premul = vec4<f32>(vec3<f32>(0.0), shadow_a);
        // Composite shape over shadow (premultiplied Porter-Duff over)
        out_premul = out_premul + shadow_premul * (1.0 - out_premul.a);
    }

    // Accessible high-visibility focus ring conforming to the morphed SDF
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
