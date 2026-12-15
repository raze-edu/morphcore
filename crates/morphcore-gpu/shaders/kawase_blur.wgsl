// Dual-Filter Kawase Blur (Downsample & Upsample) for real-time glassmorphism

struct BlurParams {
    half_texel_and_offset: vec4<f32>, // [half_texel_x, half_texel_y, offset, reserved]
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BlurParams;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    // Fullscreen triangle covering [-1, 1]^2
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_downsample(in: VsOut) -> @location(0) vec4<f32> {
    let hp = params.half_texel_and_offset.xy * params.half_texel_and_offset.z;
    var sum = textureSample(src_tex, src_sampler, in.uv) * 4.0;
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x,  hp.y));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x,  hp.y));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x, -hp.y));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x, -hp.y));
    return sum * 0.125;
}

@fragment
fn fs_upsample(in: VsOut) -> @location(0) vec4<f32> {
    let hp = params.half_texel_and_offset.xy * params.half_texel_and_offset.z;
    var sum = textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x * 2.0, 0.0));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x * 2.0, 0.0));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(0.0,  hp.y * 2.0));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(0.0, -hp.y * 2.0));
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x,  hp.y)) * 2.0;
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x,  hp.y)) * 2.0;
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>(-hp.x, -hp.y)) * 2.0;
    sum += textureSample(src_tex, src_sampler, in.uv + vec2<f32>( hp.x, -hp.y)) * 2.0;
    return sum / 12.0;
}
