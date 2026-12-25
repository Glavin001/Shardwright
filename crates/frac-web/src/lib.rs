//! Shardwright for browsers. A closed triangle mesh goes in; out come a few
//! convex hulls ([`hulls`]), or the pieces that the part would break into,
//! each of convex hulls, with what holds them together
//! ([`fracture::fracture`]). The module has no imports and no bindings
//! generator; the caller writes into its memory (see `README.md`).
//!
//! Use a fresh instance per mesh. A mesh that the algorithm cannot handle
//! traps, and an instance that trapped must not be used again.

pub mod fracture;

use frac_collision::coacd::{
    CoacdParams, HbMode, MergeCost, Solid, decompose_detailed, hull, limit_vertices,
};
use frac_geom::{DVec3, TriMesh};

/// Vertices closer than this share of the longest side are one vertex.
const WELD: f64 = 1e-7;

/// Cutting-plane search effort. Upstream's 150 iterations take half a minute on
/// one thread for a part with 25k triangles; these take seconds and fit
/// nearly as well (see `README.md`).
const ITERATIONS: u32 = 30;
const RESOLUTION: u32 = 1000;

/// A triangle soup (`x y z` per corner, three corners per triangle) as a
/// mesh whose triangles share their corners, and for each triangle its number
/// in the soup. `None` for a mesh without volume.
fn welded(soup: &[f32]) -> Option<(TriMesh, Vec<u32>)> {
    let verts: Vec<DVec3> = soup
        .chunks_exact(3)
        .map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
        .collect();
    if verts.len() < 12 || !verts.iter().all(|v| v.is_finite()) {
        return None;
    }
    let tris = (0..verts.len() as u32 / 3)
        .map(|t| [3 * t, 3 * t + 1, 3 * t + 2])
        .collect();
    let mesh = TriMesh { verts, tris };
    let side = mesh.aabb().extent().max_element();
    let mut mesh = mesh.weld(side * WELD);
    let whole = |t: &[u32; 3]| t[0] != t[1] && t[1] != t[2] && t[2] != t[0];
    let source = (0..mesh.tris.len() as u32)
        .filter(|&t| whole(&mesh.tris[t as usize]))
        .collect();
    mesh.tris.retain(whole);
    let empty = Solid::new(mesh.clone()).volume().abs() <= side.powi(3) * 1e-12;
    (!empty).then_some((mesh, source))
}

/// [`welded`], but only for a closed surface, with its triangles facing
/// outwards.
fn closed_mesh(soup: &[f32]) -> Option<(TriMesh, Vec<u32>)> {
    let (mesh, source) = welded(soup)?;
    let t = mesh.topology();
    if t.boundary_edges + t.nonmanifold_edges + t.inconsistent_edges > 0 {
        return None;
    }
    let inside_out = mesh.signed_volume() < 0.0;
    Some((if inside_out { mesh.flipped() } else { mesh }, source))
}

/// How far a surface may lie inside its hull before it is cut further, as a
/// share of half the longest side.
const THRESHOLD: f64 = 0.05;

/// At most `most` hulls of a closed mesh, with at most `max_vertices` each.
fn decompose(mesh: &TriMesh, most: usize, max_vertices: usize, threshold: f64) -> Vec<Vec<DVec3>> {
    if most <= 1 {
        let whole = hull(&mesh.verts).map(|h| limit_vertices(&h.poly, max_vertices.max(4)));
        return whole.iter().map(|h| h.vertices().to_vec()).collect();
    }
    let params = CoacdParams {
        threshold,
        mcts_iterations: ITERATIONS,
        resolution: RESOLUTION,
        max_convex_hull: Some(most.max(1)),
        merge_cost: MergeCost::CollisionAware,
        hb: HbMode::Exact,
        ..Default::default()
    };
    decompose_detailed(mesh, &params)
        .iter()
        .map(|(h, _)| limit_vertices(h, max_vertices.max(4)).vertices().to_vec())
        .collect()
}

/// Hulls of a triangle soup (`x y z` per corner, three corners per
/// triangle): at most `max_hulls`, each with at most `max_vertices`
/// vertices. Empty for a mesh without volume.
pub fn hulls(soup: &[f32], max_hulls: usize, max_vertices: usize) -> Vec<Vec<DVec3>> {
    welded(soup).map_or(Vec::new(), |(mesh, _)| {
        decompose(&mesh, max_hulls, max_vertices, THRESHOLD)
    })
}

/// Room for `floats` 32-bit numbers in the module's memory. It lives as long
/// as the instance.
#[unsafe(no_mangle)]
pub extern "C" fn reserve(floats: usize) -> *mut f32 {
    Box::leak(vec![0f32; floats].into_boxed_slice()).as_mut_ptr()
}

/// [`hulls`] of the `floats` numbers at `soup`. The answer is a list of
/// 64-bit numbers: how many hulls, then for each its vertex count and
/// `x y z` per vertex.
///
/// # Safety
/// `soup` must come from [`reserve`] with at least `floats` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn split(
    soup: *const f32,
    floats: usize,
    max_hulls: usize,
    max_vertices: usize,
) -> *const f64 {
    let soup = unsafe { std::slice::from_raw_parts(soup, floats) };
    let mut out = Vec::new();
    put_hulls(&mut out, &hulls(soup, max_hulls, max_vertices));
    Box::leak(out.into_boxed_slice()).as_ptr()
}

fn put_hulls(out: &mut Vec<f64>, hulls: &[Vec<DVec3>]) {
    out.push(hulls.len() as f64);
    for hull in hulls {
        out.push(hull.len() as f64);
        out.extend(hull.iter().flat_map(|v| [v.x, v.y, v.z]));
    }
}

/// [`fracture::fracture`] of the `floats` numbers at `soup`. The answer is a
/// list of 64-bit numbers, laid out as `README.md` says. It starts with how
/// many pieces there are: 0 when the part cannot be searched.
///
/// # Safety
/// `soup` must come from [`reserve`] with at least `floats` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fracture(
    soup: *const f32,
    floats: usize,
    max_pieces: usize,
    max_hulls: usize,
    max_vertices: usize,
    smallest: f64,
    weakness: f64,
) -> *const f64 {
    let soup = unsafe { std::slice::from_raw_parts(soup, floats) };
    let wanted = fracture::Wanted {
        pieces: max_pieces,
        hulls: max_hulls,
        vertices: max_vertices,
        smallest,
        weakness,
    };
    let found = fracture::fracture(soup, &wanted).unwrap_or_default();
    let mut out = vec![found.pieces.len() as f64];
    let put = |out: &mut Vec<f64>, v: DVec3| out.extend(v.to_array());
    let six = |out: &mut Vec<f64>, m: &frac_geom::DMat3| {
        let (x, y, z) = (m.x_axis, m.y_axis, m.z_axis);
        out.extend([x.x, y.y, z.z, x.y, x.z, y.z]);
    };
    for p in &found.pieces {
        out.push(p.volume);
        put(&mut out, p.com);
        six(&mut out, &p.inertia);
        put_hulls(&mut out, &p.hulls);
        out.push(p.surface.len() as f64);
        for (t, &from) in p.surface.iter().zip(&p.source) {
            out.push(from as f64);
            t.iter().for_each(|&v| put(&mut out, v));
        }
        out.push(p.cuts.len() as f64);
        p.cuts.iter().flatten().for_each(|&v| put(&mut out, v));
    }
    out.push(found.bonds.len() as f64);
    for b in &found.bonds {
        out.extend([b.pieces[0] as f64, b.pieces[1] as f64, b.area]);
        put(&mut out, b.centroid);
        put(&mut out, b.normal);
        six(&mut out, &b.second);
        out.push(b.weakness);
    }
    Box::leak(out.into_boxed_slice()).as_ptr()
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn no_entropy(_: &mut [u8]) -> Result<(), getrandom::Error> {
    Err(getrandom::Error::UNSUPPORTED)
}
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
getrandom::register_custom_getrandom!(no_entropy);

#[cfg(test)]
mod tests {
    use super::*;
    use frac_collision::coacd::hull;
    use frac_geom::mesh::box_mesh;

    fn soup(m: &TriMesh) -> Vec<f32> {
        m.tris
            .iter()
            .flatten()
            .flat_map(|&v| m.verts[v as usize].to_array().map(|x| x as f32))
            .collect()
    }

    /// An L of two boxes that share a face, as one closed surface.
    fn ell() -> Vec<f32> {
        let outline = [(0., 0.), (4., 0.), (4., 1.), (1., 1.), (1., 3.), (0., 3.)];
        let caps = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)];
        let at = |i: usize, z: f64| DVec3::new(outline[i].0, outline[i].1, z);
        let mut m = TriMesh::default();
        let mut tri = |a, b, c| {
            let n = m.verts.len() as u32;
            m.verts.extend([a, b, c]);
            m.tris.push([n, n + 1, n + 2]);
        };
        for (a, b, c) in caps {
            tri(at(a, 0.), at(c, 0.), at(b, 0.));
            tri(at(a, 1.), at(b, 1.), at(c, 1.));
        }
        for i in 0..6 {
            let j = (i + 1) % 6;
            tri(at(i, 0.), at(j, 0.), at(j, 1.));
            tri(at(i, 0.), at(j, 1.), at(i, 1.));
        }
        soup(&m)
    }

    fn volume(hulls: &[Vec<DVec3>]) -> f64 {
        hulls.iter().map(|h| hull(h).unwrap().volume).sum()
    }

    #[test]
    fn a_box_stays_one_hull() {
        let found = hulls(
            &soup(&box_mesh(DVec3::ZERO, DVec3::new(3., 2., 1.))),
            16,
            24,
        );
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].len(), 8);
        assert!((volume(&found) - 6.0).abs() < 1e-6);
    }

    #[test]
    fn an_l_is_cut_at_its_corner() {
        let found = hulls(&ell(), 16, 24);
        assert_eq!(found.len(), 2);
        assert!((volume(&found) - 6.0).abs() < 1e-3, "{}", volume(&found));
    }

    #[test]
    fn limits_hold() {
        assert_eq!(hulls(&ell(), 1, 24).len(), 1);
        assert!(hulls(&ell(), 16, 6).iter().all(|h| h.len() <= 6));
    }

    #[test]
    fn nothing_to_split() {
        assert!(hulls(&[], 16, 24).is_empty());
        let flat = [0., 0., 0., 1., 0., 0., 0., 1., 0.].repeat(4);
        assert!(hulls(&flat, 16, 24).is_empty());
        assert!(hulls(&[f32::NAN; 36], 16, 24).is_empty());
    }
}
