use core::f32::consts::PI;

use morphcore_core::{CsgOp, ShapeKind};
use morphcore_geom::{
    AlphaBitmask64, DEFAULT_ALPHA_EPS, FillRule, HitElement, HitGeometry, NormalizedRing,
    PathSpace, PointRing, SvgParseError, build_element_bvh, collect_opaque_regions,
    eval_combined_sdf, eval_shape_sdf, hit_test_elements, parse_svg_path, point_in_ring_nonzero,
    point_in_rings_evenodd, point_in_rings_nonzero,
};

fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

#[test]
fn svg_parse_all_commands_and_relative() {
    // Mix of M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z, implicit L, compact arc flags
    let d = "M 0 0 10 0 h 5 v 10 L 5 10 l -5 -5 Z \
             m 20 20 c 5 0 5 10 10 10 s 5 -10 10 -10 \
             Q 45 5 50 15 t 10 0 \
             A 10 10 0 0170 25 a 5,5 45 10-10,5 z";
    let parsed = parse_svg_path(d).expect("valid SVG path");
    assert_eq!(parsed.subpaths.len(), 2);
    assert!(parsed.subpaths[0].closed);
    assert!(parsed.subpaths[1].closed);
    assert!(parsed.total_cubics() >= 10);

    // First subpath starts at (0,0), visits (10,0), (15,0), (15,10), (5,10), (0,5), closes to (0,0)
    let sp0 = &parsed.subpaths[0];
    assert_eq!(sp0.start, [0.0, 0.0]);
    assert_eq!(sp0.segments.len(), 6);
    assert_eq!(sp0.segments[0].p3, [10.0, 0.0]);
    assert_eq!(sp0.segments[1].p3, [15.0, 0.0]);
    assert_eq!(sp0.segments[2].p3, [15.0, 10.0]);
    assert_eq!(sp0.segments[3].p3, [5.0, 10.0]);
    assert_eq!(sp0.segments[4].p3, [0.0, 5.0]);
    assert_eq!(sp0.segments[5].p3, [0.0, 0.0]);

    // Quadratic Q (0,0) (10,20) (20,0) midpoint at t=0.5 must be (10, 10)
    let q = parse_svg_path("M 0 0 Q 10 20 20 0").unwrap();
    let mid = q.subpaths[0].segments[0].eval(0.5);
    assert!((mid[0] - 10.0).abs() < 1e-5);
    assert!((mid[1] - 10.0).abs() < 1e-5);

    // Smooth cubic S and smooth quad T continuity
    let smooth = parse_svg_path("M 0 0 C 0 10 10 10 10 0 S 20 -10 20 0").unwrap();
    let c1_s = smooth.subpaths[0].segments[1].p1;
    // Reflection of (10, 10) across (10, 0) is (10, -10)
    assert!((c1_s[0] - 10.0).abs() < 1e-5);
    assert!((c1_s[1] - (-10.0)).abs() < 1e-5);

    // Elliptical arc radius accuracy check (unit circle semicircle)
    let arc = parse_svg_path("M -1 0 A 1 1 0 0 1 1 0").unwrap();
    for seg in &arc.subpaths[0].segments {
        let p_mid = seg.eval(0.5);
        let r = (p_mid[0] * p_mid[0] + p_mid[1] * p_mid[1]).sqrt();
        assert!((r - 1.0).abs() < 1e-3, "arc deviation r={r}");
    }

    // Error cases
    assert!(matches!(
        parse_svg_path("L 10 10"),
        Err(SvgParseError::MissingMoveCommand { .. })
    ));
    assert!(matches!(
        parse_svg_path("M 0 0 A 5 5 0 2 0 10 10"),
        Err(SvgParseError::InvalidArcFlag { .. })
    ));
}

#[test]
fn arc_length_normalization_all_primitives_and_open_path() {
    // Open path endpoints must be preserved exactly
    let open = parse_svg_path("M 0 0 C 0 100 100 100 100 0").unwrap();
    let ring = PointRing::from_cubics(&open.subpaths[0].segments, 65, false, false);
    assert_eq!(ring.len(), 65);
    assert!(dist(ring.points[0], [0.0, 0.0]) < 1e-4);
    assert!(dist(ring.points[64], [100.0, 0.0]) < 1e-4);

    // Uniform arc-length chord check on Circle and RoundedRect
    for kind in [
        ShapeKind::Circle,
        ShapeKind::RoundedRect,
        ShapeKind::Squircle,
        ShapeKind::RegularPolygon,
        ShapeKind::Star,
        ShapeKind::Capsule,
    ] {
        let ring = NormalizedRing::<64>::from_shape(kind, [80.0, 50.0], 12.0, 0.45);
        for p in &ring.points {
            assert!(p[0].abs() <= 1.001 && p[1].abs() <= 1.001, "out of [-1,1] for {kind:?}: {p:?}");
        }
        let mut min_d = f32::INFINITY;
        let mut max_d = 0.0f32;
        let mut sum_d = 0.0f32;
        for i in 0..64 {
            let d = dist(ring.points[i], ring.points[(i + 1) % 64]);
            min_d = min_d.min(d);
            max_d = max_d.max(d);
            sum_d += d;
        }
        let avg_d = sum_d / 64.0;
        assert!(min_d > 0.01, "degenerate edge in {kind:?}");
        if matches!(kind, ShapeKind::Star | ShapeKind::RegularPolygon) {
            // Chords straddling sharp tips are shorter than arc step, never longer.
            assert!(
                max_d / avg_d < 1.25,
                "unexpectedly long edge in {kind:?}: avg={avg_d}, max={max_d}"
            );
        } else {
            assert!(
                max_d / min_d < 1.25,
                "non-uniform arc spacing in {kind:?}: {min_d}..{max_d}"
            );
        }
    }
}

#[test]
fn twist_free_optimal_rotational_alignment_star_and_circle() {
    // 5-pointed SVG star in clockwise / non-origin-aligned vertex order
    let star_d = "M 50 0 L 61.8 35.4 L 98.8 35.4 L 68.8 57.2 L 80.2 92.6 \
                  L 50 70.8 L 19.8 92.6 L 31.2 57.2 L 1.2 35.4 L 38.2 35.4 Z";
    let star_svg = parse_svg_path(star_d).unwrap();
    let star_ring = NormalizedRing::<64>::from_svg_path(&star_svg);
    let circle_ring = NormalizedRing::<64>::from_shape(ShapeKind::Circle, [1.0, 1.0], 0.0, 0.0);

    // Deliberately reverse & shift the star to create maximum twist if unaligned
    let twisted_star = star_ring.reversed().rotated(27);
    let (aligned, res) = twisted_star.aligned_to(&circle_ring);

    // Check against every possible brute-force cyclic shift + reversal
    let mut brute_best = f32::INFINITY;
    for rev in [false, true] {
        let base = if rev {
            twisted_star.reversed()
        } else {
            twisted_star
        };
        for shift in 0..64 {
            let shifted = base.rotated(shift);
            let cost: f32 = shifted
                .points
                .iter()
                .zip(circle_ring.points.iter())
                .map(|(a, b)| {
                    let dx = a[0] - b[0];
                    let dy = a[1] - b[1];
                    dx * dx + dy * dy
                })
                .sum();
            brute_best = brute_best.min(cost);
        }
    }
    assert!((res.squared_distance - brute_best).abs() < 1e-4);

    // Every morph chord vector (circle[i] - aligned[i]) must match winding direction
    // (dot product with radial vector > 0; no point crosses the origin to the opposite side).
    for i in 0..64 {
        let dot = aligned.points[i][0] * circle_ring.points[i][0]
            + aligned.points[i][1] * circle_ring.points[i][1];
        assert!(dot > 0.0, "twist detected at vertex {i}: dot={dot}");
    }

    // Self-alignment under arbitrary rotation + reversal recovers exact original ring
    let dynamic_star = PointRing::from_svg_path(&star_svg, 128);
    let mut shifted_pts = dynamic_star.points.clone();
    shifted_pts.reverse();
    shifted_pts.rotate_left(41);
    let disturbed = PointRing::new(shifted_pts, true);
    let (recovered, rec_res) = disturbed.aligned_to(&dynamic_star);
    assert!(rec_res.squared_distance < 1e-5);
    for (a, b) in recovered.points.iter().zip(dynamic_star.points.iter()) {
        assert!(dist(*a, *b) < 1e-4);
    }
}

#[test]
fn exact_narrow_phase_sdf_and_morph_and_csg() {
    // Circle
    assert!(eval_shape_sdf(ShapeKind::Circle, [0.0, 0.0], [20.0, 20.0], 0.0, 0.0) < 0.0);
    assert!(eval_shape_sdf(ShapeKind::Circle, [21.0, 0.0], [20.0, 20.0], 0.0, 0.0) > 0.0);

    // RoundedRect corners are transparent outside radius
    assert!(eval_shape_sdf(ShapeKind::RoundedRect, [19.5, 19.5], [20.0, 20.0], 10.0, 0.0) > 0.0);
    assert!(eval_shape_sdf(ShapeKind::RoundedRect, [0.0, 19.0], [20.0, 20.0], 10.0, 0.0) < 0.0);

    // Squircle, RegularPolygon, Star, Capsule
    assert!(eval_shape_sdf(ShapeKind::Squircle, [0.0, 0.0], [30.0, 30.0], 4.0, 0.0) < 0.0);
    assert!(eval_shape_sdf(ShapeKind::RegularPolygon, [0.0, 0.0], [30.0, 30.0], 6.0, 0.0) < 0.0);
    assert!(eval_shape_sdf(ShapeKind::Star, [0.0, -28.0], [30.0, 30.0], 5.0, 0.45) < 0.0);
    // Concave valley between star tips at angle PI/5 (36 deg), distance 25 > 30*0.45=13.5 -> outside!
    let ang = PI / 5.0;
    assert!(
        eval_shape_sdf(
            ShapeKind::Star,
            [25.0 * ang.sin(), -25.0 * ang.cos()],
            [30.0, 30.0],
            5.0,
            0.45
        ) > 0.0
    );
    assert!(eval_shape_sdf(ShapeKind::Capsule, [35.0, 0.0], [40.0, 10.0], 0.0, 0.0) < 0.0);
    assert!(eval_shape_sdf(ShapeKind::Capsule, [39.0, 9.0], [40.0, 10.0], 0.0, 0.0) > 0.0);

    // Morph Circle -> RoundedRect (corner at (18, 18) is outside circle r=20, inside rect 20x20,
    // and halfway at t=0.5 it matches (1-t)*d_circle + t*d_rect)
    let d_morph = eval_combined_sdf(
        [18.0, 18.0],
        [20.0, 20.0],
        ShapeKind::Circle,
        ShapeKind::RoundedRect,
        0.0,
        0.0,
        0.0,
        0.5,
        CsgOp::None,
        0.0,
    );
    let d_a = eval_shape_sdf(ShapeKind::Circle, [18.0, 18.0], [20.0, 20.0], 0.0, 0.0);
    let d_b = eval_shape_sdf(ShapeKind::RoundedRect, [18.0, 18.0], [20.0, 20.0], 0.0, 0.0);
    assert!((d_morph - (0.5 * d_a + 0.5 * d_b)).abs() < 1e-5);

    // CSG Subtract: inner hole is outside
    let d_ring = eval_combined_sdf(
        [0.0, 0.0],
        [30.0, 30.0],
        ShapeKind::Circle,
        ShapeKind::Circle,
        30.0,
        0.0,
        15.0,
        0.0,
        CsgOp::Subtract,
        0.0,
    );
    assert!(d_ring > 0.0);
}

#[test]
fn winding_number_concave_star_and_donut() {
    // 5-pointed star polygon in local coords
    let mut star = Vec::with_capacity(10);
    for k in 0..10 {
        let r = if k % 2 == 0 { 50.0 } else { 20.0 };
        let theta = k as f32 * PI / 5.0;
        star.push([r * theta.sin(), -r * theta.cos()]);
    }
    assert!(point_in_ring_nonzero([0.0, 0.0], &star));
    assert!(point_in_ring_nonzero([0.0, -45.0], &star));
    // Valley between tips is concave exterior
    let valley_ang = PI / 5.0;
    assert!(!point_in_ring_nonzero(
        [35.0 * valley_ang.sin(), -35.0 * valley_ang.cos()],
        &star
    ));

    // Donut: outer CCW square [-40, 40]^2 + inner CW square [-15, 15]^2
    let outer_ccw = [[-40.0, -40.0], [40.0, -40.0], [40.0, 40.0], [-40.0, 40.0]];
    let inner_cw = [[-15.0, -15.0], [-15.0, 15.0], [15.0, 15.0], [15.0, -15.0]];
    let rings_nonzero: [&[[f32; 2]]; 2] = [&outer_ccw, &inner_cw];
    assert!(!point_in_rings_nonzero([0.0, 0.0], &rings_nonzero));
    assert!(point_in_rings_nonzero([25.0, 0.0], &rings_nonzero));
    assert!(!point_in_rings_nonzero([45.0, 0.0], &rings_nonzero));

    // Even-odd works even when both outer and inner rings have the SAME winding
    let inner_ccw = [[-15.0, -15.0], [15.0, -15.0], [15.0, 15.0], [-15.0, 15.0]];
    let rings_same: [&[[f32; 2]]; 2] = [&outer_ccw, &inner_ccw];
    assert!(!point_in_rings_evenodd([0.0, 0.0], &rings_same));
    assert!(point_in_rings_evenodd([25.0, 0.0], &rings_same));
}

#[test]
fn alpha_bitmask64_and_bvh_hittest_and_opaque_regions() {
    assert_eq!(core::mem::size_of::<AlphaBitmask64>(), 512);

    let mut mask = AlphaBitmask64::ZERO;
    for y in 16..48 {
        for x in 16..48 {
            mask.set_bit(x, y, true);
        }
    }
    let roundtrip = AlphaBitmask64::from_bytes(mask.as_bytes()).unwrap();
    assert_eq!(mask, roundtrip);
    assert!(roundtrip.sample(0.5, 0.5));
    assert!(!roundtrip.sample(0.1, 0.1));
    assert!(!roundtrip.sample(-0.1, 0.5));

    let uv_bounds = roundtrip.tight_uv_bounds().unwrap();
    assert!((uv_bounds[0] - 0.25).abs() < 1e-6);
    assert!((uv_bounds[1] - 0.25).abs() < 1e-6);
    assert!((uv_bounds[2] - 0.75).abs() < 1e-6);
    assert!((uv_bounds[3] - 0.75).abs() < 1e-6);

    // Scene with:
    // 0: background circle at (100, 100), r=60, z=1
    // 1: foreground donut vector path at (100, 100), outer=40, hole=15, z=10
    // 2: raster sprite at (300, 100), half_size=(64, 64), only middle [16..48]^2 opaque, z=5
    // 3: invisible node at (100, 100), z=100
    let outer_ccw = [[-40.0, -40.0], [40.0, -40.0], [40.0, 40.0], [-40.0, 40.0]];
    let inner_cw = [[-15.0, -15.0], [-15.0, 15.0], [15.0, 15.0], [15.0, -15.0]];
    let donut_rings: [&[[f32; 2]]; 2] = [&outer_ccw, &inner_cw];

    let mut hidden = HitElement::sdf(
        99,
        [100.0, 100.0],
        [50.0, 50.0],
        0.0,
        100,
        1.0,
        ShapeKind::RoundedRect,
        0.0,
        0.0,
    );
    hidden.visible = false;

    let elements = [
        HitElement::sdf(
            10,
            [100.0, 100.0],
            [60.0, 60.0],
            0.0,
            1,
            1.0,
            ShapeKind::Circle,
            0.0,
            0.0,
        ),
        HitElement {
            id: 20,
            center: [100.0, 100.0],
            half_size: [40.0, 40.0],
            rotation_rad: 0.0,
            z_index: 10,
            alpha: 1.0,
            visible: true,
            geometry: HitGeometry::VectorPath {
                rings: &donut_rings,
                fill_rule: FillRule::NonZero,
                space: PathSpace::Local,
            },
        },
        HitElement {
            id: 30,
            center: [300.0, 100.0],
            half_size: [64.0, 64.0],
            rotation_rad: 0.0,
            z_index: 5,
            alpha: 1.0,
            visible: true,
            geometry: HitGeometry::RasterMask { bitmask: &roundtrip },
        },
        hidden,
    ];

    let mut bvh = morphcore_geom::DynamicBvh::new();
    let mut entries = Vec::new();
    build_element_bvh(&mut bvh, &elements, &mut entries, DEFAULT_ALPHA_EPS);

    // Click inside donut rim -> hits foreground donut (id 20)
    assert_eq!(
        hit_test_elements(&bvh, &elements, [125.0, 100.0], DEFAULT_ALPHA_EPS),
        Some(20)
    );
    // Click inside donut hole -> clicks through donut and hits background circle (id 10)!
    assert_eq!(
        hit_test_elements(&bvh, &elements, [100.0, 100.0], DEFAULT_ALPHA_EPS),
        Some(10)
    );
    // Click outside circle corner at (155, 155) -> miss!
    assert_eq!(
        hit_test_elements(&bvh, &elements, [155.0, 155.0], DEFAULT_ALPHA_EPS),
        None
    );
    // Click opaque center of raster mask -> hits id 30; transparent padding -> miss!
    assert_eq!(
        hit_test_elements(&bvh, &elements, [300.0, 100.0], DEFAULT_ALPHA_EPS),
        Some(30)
    );
    assert_eq!(
        hit_test_elements(&bvh, &elements, [240.0, 40.0], DEFAULT_ALPHA_EPS),
        None
    );

    // Opaque regions: donut [60..140]^2 is strictly inside circle [40..160]^2 so merged;
    // hidden node skipped; raster mask emits tight [268, 68, 332, 132]!
    let regions = collect_opaque_regions(&elements, DEFAULT_ALPHA_EPS);
    assert_eq!(regions.len(), 2);
    assert!(regions.contains(&[40.0, 40.0, 160.0, 160.0]));
    assert!(regions.contains(&[268.0, 68.0, 332.0, 132.0]));
}
