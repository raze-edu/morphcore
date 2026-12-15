// MorphCore Phase 4 Multi-Channel Signed Distance Field (MSDF) Text Shader

struct FrameUniforms {
    viewport: vec4<f32>,    // [width, height, dpi_scale, time_sec]
    camera: vec4<f32>,      // [pan_x, pan_y, zoom, theme_mix_t]
    focus_color: vec4<f32>, // [L, a, b, alpha] in OKLab
    counts: vec4<u32>,      // [node_count, path_ring_vertices, frame_flags, reserved]
};

struct MsdfGlyphInstance {
    pos_size: vec4<f32>,    // [center_x, center_y, half_width, half_height]
    uv_rect: vec4<f32>,     // [u0, v0, u1, v1]
    color_oklab: vec4<f32>, // [L, a, b, alpha]
    flags: vec4<u32>,       // [glyph_flags, px_range_bits, rotation_rad_bits, reserved]
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<MsdfGlyphInstance>;
@group(0) @binding(2) var atlas_tex: texture_2d<f32>;
@group(0) @binding(3) var atlas_sampler: sampler;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) instance_idx: u32,
};

const FLAG_VISIBLE: u32 = 1u;

fn median3(r: f32, g: f32, b: f32) -> f32 {
    return max(min(r, g), min(max(r, g), b));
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

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_idx: u32,
    @builtin(instance_index) instance_idx: u32,
) -> VertexOut {
    var out: VertexOut;
    out.instance_idx = instance_idx;

    let inst = instances[instance_idx];
    if ((inst.flags.x & FLAG_VISIBLE) == 0u) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.uv = vec2<f32>(0.0, 0.0);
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
    let local_pos = corner * half_size;
    let rot = bitcast<f32>(inst.flags.z);
    let c = cos(rot);
    let s = sin(rot);
    let rotated = vec2<f32>(
        local_pos.x * c - local_pos.y * s,
        local_pos.x * s + local_pos.y * c,
    );

    let world_pos = inst.pos_size.xy + rotated;
    let screen_pos = (world_pos - frame.camera.xy) * frame.camera.z;
    let inv_vp = 1.0 / max(frame.viewport.xy, vec2<f32>(1.0));
    let ndc_x = screen_pos.x * inv_vp.x * 2.0 - 1.0;
    let ndc_y = 1.0 - screen_pos.y * inv_vp.y * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, corner * 0.5 + vec2<f32>(0.5));
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let inst = instances[in.instance_idx];

    let msd = textureSample(atlas_tex, atlas_sampler, in.uv).rgb;
    let sd = median3(msd.r, msd.g, msd.b);

    let raw_px_range = bitcast<f32>(inst.flags.y);
    let px_range = select(4.0, raw_px_range, raw_px_range > 0.01);

    let atlas_dims = max(vec2<f32>(textureDimensions(atlas_tex)), vec2<f32>(1.0));
    let unit_range = vec2<f32>(px_range) / atlas_dims;
    let screen_tex_size = vec2<f32>(1.0) / max(fwidth(in.uv), vec2<f32>(1e-6));
    let screen_px_range = max(0.5 * dot(unit_range, screen_tex_size), 1.0);

    let screen_px_dist = screen_px_range * (sd - 0.5);
    let coverage = clamp(screen_px_dist + 0.5, 0.0, 1.0);
    let alpha = coverage * clamp(inst.color_oklab.w, 0.0, 1.0);

    if ((inst.flags.x & FLAG_VISIBLE) == 0u || alpha <= 0.0001) {
        discard;
    }

    let linear_rgb = oklab_to_linear_srgb(inst.color_oklab.xyz);
    return vec4<f32>(linear_rgb * alpha, alpha);
}
