//! MorphCore geometry: SVG path parser, normalized point-rings, BVH, hit-testing.

pub mod bvh;
pub mod hittest;
pub mod normalize;
pub mod svg;

pub use bvh::{Aabb2, BVH_STACK_CAP, BvhEntry, DynamicBvh};
pub use hittest::{
    AlphaBitmask64, DEFAULT_ALPHA_EPS, FillRule, HitElement, HitGeometry, PathSpace,
    build_element_bvh, collect_opaque_regions, compute_opaque_regions,
    compute_opaque_regions_from_aabbs, eval_combined_sdf, eval_shape_sdf, hit_test_elements,
    point_in_ring_nonzero, point_in_rings_evenodd, point_in_rings_nonzero,
    sample_hit_element_contour, sample_sdf_world_contour, winding_number_ring,
};
pub use normalize::{
    AlignmentResult, DEFAULT_RING_N, HIGH_RES_RING_N, NormalizedRing, PointRing, apply_alignment,
    normalize_points_in_place, optimal_ring_alignment, resample_polyline, ring_signed_area,
    sample_analytical_shape, sample_cubics_arc_length,
};
pub use svg::{CubicBezier, Subpath, SvgParseError, SvgPath, parse_svg_path};
