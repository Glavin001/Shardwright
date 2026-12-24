//! Where a part would break: a few pieces, each of convex hulls, and the
//! bonds that hold them together.
//!
//! The part is cut into cells, its fracture modes say between which cells it
//! gives way first, and the cells are gathered into pieces along those cuts.
//! Then every cut that is not weak is closed again, so a compact part stays
//! whole and nothing falls into crumbs.

use crate::{THRESHOLD, closed_mesh, decompose};
use frac_assemble::assemble::{BuiltComponent, assemble};
use frac_assemble::{level1, manifold};
use frac_cells::recipes::{CellParams, Recipe, build_cells};
use frac_collision::coacd::hull;
use frac_core::input::PartMeta;
use frac_core::settings::ModeSettings;
use frac_core::*;
use frac_geom::integrals::sym_eigen3;
use frac_geom::polygon::{AreaIntegrals, outer, plane_basis};
use frac_geom::{DMat3, DVec3, TriMesh};
use frac_material::MaterialLibrary;
use std::collections::{BTreeMap, BTreeSet};

/// What to look for.
#[derive(Clone, Copy, Debug)]
pub struct Wanted {
    /// The most pieces.
    pub pieces: usize,
    /// The most hulls when the part stays whole, and the most vertices of
    /// each. Every further piece may have one more, because its cut leaves a
    /// shape that takes more hulls to follow.
    pub hulls: usize,
    pub vertices: usize,
    /// No piece is shorter than this along its longest side.
    pub smallest: f64,
    /// Cuts with a higher [`Bond::weakness`] are closed again.
    pub weakness: f64,
}

/// One piece. Lengths are those of the mesh that came in; the density is 1.
#[derive(Clone, Debug)]
pub struct Piece {
    pub volume: f64,
    pub com: DVec3,
    /// About the centre of mass.
    pub inertia: DMat3,
    pub hulls: Vec<Vec<DVec3>>,
    /// Its share of the part's surface, and for each triangle the triangle
    /// of the input that it lies in.
    pub surface: Vec<[DVec3; 3]>,
    pub source: Vec<u32>,
    /// Where it was cut from its neighbours.
    pub cuts: Vec<[DVec3; 3]>,
}

/// What holds two pieces together.
#[derive(Clone, Debug)]
pub struct Bond {
    pub pieces: [u32; 2],
    pub area: f64,
    pub centroid: DVec3,
    /// Mean direction from the first piece to the second.
    pub normal: DVec3,
    /// `∫ (x-c)(x-c)ᵀ dA` about the centroid.
    pub second: DMat3,
    /// The force at the far end of the smaller piece that snaps the bond,
    /// compared with the force that a compact lump of that piece's volume
    /// would take: `W / (l V^(2/3))` for section modulus `W`, lever `l` and
    /// volume `V`. About 0.3 for a cube cut in half, and 0.03 for a square
    /// bar cut in the middle that is six times as long as it is thick.
    pub weakness: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Fractured {
    pub pieces: Vec<Piece>,
    pub bonds: Vec<Bond>,
}

/// Cells to look for cuts between. More find narrower necks and take longer.
const CELLS: usize = 160;
/// Fracture modes to compute.
const MODES: usize = 8;
/// No piece holds less than this share of the part.
const LEAST_SHARE: f64 = 0.04;

/// Cuts up to this many times the wanted weakness are kept when the part would
/// otherwise stay whole.
const NEARLY: f64 = 1.5;

/// The highest threshold for the hulls of a small piece.
const COARSEST: f64 = 0.3;

/// The search only compares places of one uniform part, so any stiffness and
/// strength give the same answer.
const MATERIAL: &str = r#"
library_version = "1.0.0"
[[material]]
id = "uniform"
density = 1.0
youngs_modulus = 1.0
poisson = 0.35
fracture_energy = 100.0
"#;

/// The part's weak spots, or `None` when it cannot be searched: a surface
/// that is not closed, or a search that does not get through. The caller
/// should then keep the part whole. A part without weak spots is one piece.
pub fn fracture(soup: &[f32], wanted: &Wanted) -> Option<Fractured> {
    let (mesh, source) = closed_mesh(soup)?;
    // settings downstream are absolute lengths, so the part gets length 1
    let (bb, side) = (mesh.aabb(), mesh.aabb().extent().max_element());
    let middle = bb.center();
    let solid = mesh.transformed(|x| (x - middle) / side);
    let found = pieces_of(solid, &source, wanted, wanted.smallest / side)?;
    Some(found.scaled(middle, side))
}

impl Fractured {
    fn scaled(mut self, middle: DVec3, s: f64) -> Fractured {
        let back = |x: &mut DVec3| *x = *x * s + middle;
        for p in &mut self.pieces {
            p.volume *= s.powi(3);
            p.inertia *= s.powi(5);
            back(&mut p.com);
            p.hulls.iter_mut().flatten().for_each(back);
            p.surface.iter_mut().flatten().for_each(back);
            p.cuts.iter_mut().flatten().for_each(back);
        }
        for b in &mut self.bonds {
            b.area *= s * s;
            b.second *= s.powi(4);
            back(&mut b.centroid);
        }
        self
    }
}

fn pieces_of(solid: TriMesh, source: &[u32], wanted: &Wanted, smallest: f64) -> Option<Fractured> {
    let lib = MaterialLibrary::from_toml(MATERIAL).ok()?;
    let volume = solid.signed_volume();
    let cells = build_cells(
        &solid,
        &CellParams {
            recipe: Recipe::ClusteredVoronoi,
            analysis_target: CELLS,
            fine_per_analysis: 1,
            max_fine: 4 * CELLS,
            asset_seed: 1,
            component: 0,
            variant: 0,
            grain: None,
            min_cell_volume: 1e-3 * volume / CELLS as f64,
            min_thickness_ratio: 0.05,
            spacing: None,
        },
    )
    .ok()?
    .cells;
    let mut asset = Asset::default();
    let infos = assemble(
        &mut asset,
        vec![BuiltComponent {
            name: "part".into(),
            meta: PartMeta::default(),
            role: ComponentRole::default(),
            material: MaterialId(0),
            solid,
            surface: SurfaceAttributes::default(),
            reconstructed: false,
            render_surface: None,
            cells,
            grain: None,
            unfractured: false,
            joint: None,
            wood: false,
        }],
        &lib,
    );
    let (comp, info) = (&asset.components[0], &infos[0]);
    let adj = level1::analysis_adjacency(&asset, comp, info, &lib, false, &[]);
    let modes = ModeSettings {
        k: MODES,
        solver: "admm".into(),
        ..Default::default()
    };
    let cfg = level1::ModesConfig {
        settings: &modes,
        seed: 1,
        component: 0,
        anchor_height: None,
    };
    let target = (2 * wanted.pieces).max(2);
    let found = level1::level1(
        &asset,
        comp,
        info,
        &adj,
        &lib,
        &PartMeta::default(),
        &cfg,
        target,
        1.0,
    );
    // the fallback gathers cells by size alone, which says nothing about where
    // the part is weak
    if found.method == "agglomeration" {
        return None;
    }
    let mut labels = found.labels;
    manifold::repair_labels(comp, info, &adj, &mut labels, None);
    let piece_of_cell: Vec<u32> = info
        .cell_analysis
        .iter()
        .map(|&a| labels[a as usize])
        .collect();
    let mut parts = Parts::new(&asset, &piece_of_cell, volume);
    parts.close_strong_cuts(wanted, smallest);
    let found = parts.finish(source, wanted);
    // a surface that folds through itself can lose or double some of the part
    let whole: f64 = found.pieces.iter().map(|p| p.volume).sum();
    let sound = (whole - volume).abs() < 1e-3 * volume
        && found
            .pieces
            .iter()
            .all(|p| p.volume > 0.0 && !p.hulls.is_empty());
    sound.then_some(found)
}

/// The pieces while cuts are being closed.
struct Parts<'a> {
    asset: &'a Asset,
    /// Of each cell.
    label: Vec<u32>,
    volume: f64,
}

struct Side {
    volume: f64,
    points: Vec<DVec3>,
}

impl<'a> Parts<'a> {
    fn new(asset: &'a Asset, labels: &[u32], volume: f64) -> Self {
        Parts {
            asset,
            label: labels.to_vec(),
            volume,
        }
    }

    fn sides(&self) -> BTreeMap<u32, Side> {
        let g = &self.asset.components[0].geometry;
        let mut verts: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for e in &g.ext_polys {
            verts
                .entry(self.label[e.cell.idx()])
                .or_default()
                .extend(e.verts.iter());
        }
        for p in &g.patches {
            for c in [p.cells.0, p.cells.1] {
                verts
                    .entry(self.label[c.idx()])
                    .or_default()
                    .extend(p.loops.iter().flatten());
            }
        }
        verts
            .into_iter()
            .map(|(l, vs)| {
                let volume = self
                    .asset
                    .cells
                    .iter()
                    .filter(|c| self.label[c.id.idx()] == l)
                    .map(|c| c.mass.volume)
                    .sum();
                let points = vs.into_iter().map(|v| g.verts[v as usize]).collect();
                (l, Side { volume, points })
            })
            .collect()
    }

    fn bonds(&self, sides: &BTreeMap<u32, Side>) -> Vec<Bond> {
        let mut cuts: BTreeMap<(u32, u32), (AreaIntegrals, Vec<DVec3>)> = BTreeMap::new();
        for it in &self.asset.interfaces {
            let CellOrWorld::Cell(cb) = it.cells.1 else {
                continue;
            };
            let (a, b) = (self.label[it.cells.0.idx()], self.label[cb.idx()]);
            if a == b {
                continue;
            }
            let (sum, rim) = cuts.entry((a.min(b), a.max(b))).or_default();
            for poly in &it.polygons {
                let mut one = frac_bonds::polygon_integrals(poly);
                if a > b {
                    one.area_vec = -one.area_vec;
                }
                sum.add(&one);
                rim.extend(poly.loops.iter().flatten());
            }
        }
        cuts.into_iter()
            .map(|((a, b), (sum, rim))| {
                let normal = sum.area_vec.normalize_or(DVec3::X);
                let (at, second) = (sum.centroid(), sum.central_second());
                let small = if sides[&a].volume <= sides[&b].volume {
                    &sides[&a]
                } else {
                    &sides[&b]
                };
                let lever = small
                    .points
                    .iter()
                    .map(|p| p.distance(at))
                    .fold(1e-9, f64::max);
                Bond {
                    pieces: [a, b],
                    area: sum.area,
                    centroid: at,
                    normal,
                    second,
                    weakness: section_modulus(&second, normal, at, &rim)
                        / (lever * small.volume.cbrt().powi(2)),
                }
            })
            .collect()
    }

    /// Joins pieces across their strongest cut until all cuts are weak, no
    /// piece is a crumb and there are not too many.
    ///
    /// Joining two pieces can make their cuts to a third one a stronger
    /// section, so near the limit this may run on until the part is whole.
    /// Then the pieces with the weakest cuts on the way are taken after all,
    /// if they were [`NEARLY`] weak enough.
    fn close_strong_cuts(&mut self, wanted: &Wanted, smallest: f64) {
        let mut nearly: Option<(f64, Vec<u32>)> = None;
        loop {
            let sides = self.sides();
            let bonds = self.bonds(&sides);
            let crumb = |l: u32| {
                let s = &sides[&l];
                let mut bb = frac_geom::Aabb::EMPTY;
                s.points.iter().for_each(|&p| bb.grow(p));
                s.volume < LEAST_SHARE * self.volume || bb.extent().max_element() < smallest
            };
            let strongest = |only: &dyn Fn(&&Bond) -> bool| {
                bonds
                    .iter()
                    .filter(only)
                    .max_by(|a, b| a.weakness.total_cmp(&b.weakness))
            };
            let must = strongest(&|b| b.pieces.iter().any(|&l| crumb(l)))
                .or_else(|| strongest(&|_| sides.len() > wanted.pieces.max(1)));
            let close = must.or_else(|| strongest(&|b| b.weakness > wanted.weakness));
            let Some(&Bond {
                pieces: [a, b],
                weakness,
                ..
            }) = close
            else {
                if let (1, Some((_, label))) = (sides.len(), nearly) {
                    self.label = label;
                }
                return;
            };
            if must.is_none()
                && weakness <= NEARLY * wanted.weakness
                && nearly.as_ref().is_none_or(|(w, _)| weakness < *w)
            {
                nearly = Some((weakness, self.label.clone()));
            }
            self.label
                .iter_mut()
                .filter(|l| **l == b)
                .for_each(|l| *l = a);
        }
    }

    fn finish(self, source: &[u32], wanted: &Wanted) -> Fractured {
        let bonds = self.bonds(&self.sides());
        // numbered from the biggest
        let mut order: Vec<(f64, u32)> = self
            .sides()
            .into_iter()
            .map(|(l, s)| (s.volume, l))
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let number: BTreeMap<u32, u32> = order
            .iter()
            .enumerate()
            .map(|(n, &(_, l))| (l, n as u32))
            .collect();
        let g = &self.asset.components[0].geometry;
        let corners = |t: &[u32; 3]| t.map(|v| g.verts[v as usize]);
        let mut pieces = vec![
            Piece {
                volume: 0.0,
                com: DVec3::ZERO,
                inertia: DMat3::ZERO,
                hulls: Vec::new(),
                surface: Vec::new(),
                source: Vec::new(),
                cuts: Vec::new(),
            };
            order.len()
        ];
        for e in &g.ext_polys {
            let p = &mut pieces[number[&self.label[e.cell.idx()]] as usize];
            p.surface.extend(e.tris.iter().map(corners));
            p.source
                .extend(e.tris.iter().map(|_| source[e.src_tri as usize]));
        }
        for q in &g.patches {
            let (a, b) = (
                number[&self.label[q.cells.0.idx()]],
                number[&self.label[q.cells.1.idx()]],
            );
            if a == b {
                continue;
            }
            for t in &q.tris {
                let [x, y, z] = corners(t);
                pieces[a as usize].cuts.push([x, y, z]);
                pieces[b as usize].cuts.push([x, z, y]);
            }
        }
        let skins: Vec<TriMesh> = pieces.iter().map(skin_of).collect();
        let room = hull_room(&skins, wanted.hulls + skins.len() - 1);
        let side = self.asset.components[0].solid.aabb().extent().max_element();
        for ((p, skin), most) in pieces.iter_mut().zip(&skins).zip(room) {
            let v = skin.volume_integrals();
            let com = v.com();
            let spread = v.second - outer(com, com) * v.volume;
            p.volume = v.volume;
            p.com = com;
            p.inertia = DMat3::from_diagonal(DVec3::splat(
                spread.x_axis.x + spread.y_axis.y + spread.z_axis.z,
            )) - spread;
            // as close as the whole part would be, not closer: a piece judged
            // by its own size spends its hulls on the rough cut faces
            let own = skin.aabb().extent().max_element();
            let threshold = (THRESHOLD * side / own).clamp(THRESHOLD, COARSEST);
            p.hulls = decompose(skin, most, wanted.vertices, threshold);
        }
        let mut bonds: Vec<Bond> = bonds
            .into_iter()
            .map(|mut b| {
                b.pieces = b.pieces.map(|l| number[&l]);
                if b.pieces[0] > b.pieces[1] {
                    b.pieces.reverse();
                    b.normal = -b.normal;
                }
                b
            })
            .collect();
        bonds.sort_by_key(|b| b.pieces);
        Fractured { pieces, bonds }
    }
}

fn skin_of(p: &Piece) -> TriMesh {
    let verts: Vec<DVec3> = p.surface.iter().chain(&p.cuts).flatten().copied().collect();
    let tris = (0..verts.len() as u32 / 3)
        .map(|t| [3 * t, 3 * t + 1, 3 * t + 2])
        .collect();
    // corners are shared by position, exactly
    TriMesh { verts, tris }.weld(0.0)
}

/// How many hulls each piece may have: one each, and the rest to whichever
/// has the most empty space in its hull for each hull it already has.
fn hull_room(skins: &[TriMesh], most: usize) -> Vec<usize> {
    let empty: Vec<f64> = skins
        .iter()
        .map(|m| {
            let full = hull(&m.verts).map_or(0.0, |h| h.volume);
            let empty = full - m.signed_volume();
            if empty > 0.01 * full { empty } else { 0.0 }
        })
        .collect();
    let mut room = vec![1usize; skins.len()];
    for _ in skins.len()..most {
        let next = (0..skins.len()).max_by(|&a, &b| {
            (empty[a] / room[a] as f64)
                .total_cmp(&(empty[b] / room[b] as f64))
                .then(b.cmp(&a))
        });
        match next {
            Some(n) if empty[n] > 0.0 => room[n] += 1,
            _ => break,
        }
    }
    room
}

/// The smallest elastic section modulus of a cut, seen along its normal.
fn section_modulus(second: &DMat3, normal: DVec3, at: DVec3, rim: &[DVec3]) -> f64 {
    let (u, v) = plane_basis(normal);
    let part = |a: DVec3, b: DVec3| a.dot(*second * b);
    let flat = DMat3::from_cols_array(&[
        part(u, u),
        part(u, v),
        0.0,
        part(u, v),
        part(v, v),
        0.0,
        0.0,
        0.0,
        0.0,
    ]);
    let (values, axes) = sym_eigen3(&flat);
    (0..3)
        .filter(|&k| axes.col(k).z.abs() < 0.5)
        .map(|k| {
            let along = u * axes.col(k).x + v * axes.col(k).y;
            let far = rim
                .iter()
                .map(|p| (*p - at).dot(along).abs())
                .fold(1e-12, f64::max);
            values[k].max(0.0) / far
        })
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WANTED: Wanted = Wanted {
        pieces: 8,
        hulls: 16,
        vertices: 32,
        smallest: 0.01,
        weakness: 0.03,
    };

    /// Boxes on a grid of planes, joined into one closed surface.
    fn boxes(grid: [&[f64]; 3], filled: &dyn Fn(DVec3) -> bool) -> Vec<f32> {
        let n = grid.map(|g| g.len() as i32 - 1);
        let mid = |k: usize, i: i32| (grid[k][i as usize] + grid[k][i as usize + 1]) / 2.0;
        let full = |c: [i32; 3]| {
            (0..3).all(|k| c[k] >= 0 && c[k] < n[k])
                && filled(DVec3::new(mid(0, c[0]), mid(1, c[1]), mid(2, c[2])))
        };
        let mut soup = Vec::new();
        for i in 0..n[0] {
            for j in 0..n[1] {
                for l in 0..n[2] {
                    let c = [i, j, l];
                    if !full(c) {
                        continue;
                    }
                    for k in 0..3 {
                        for up in [0, 1] {
                            let mut next = c;
                            next[k] += 2 * up - 1;
                            if full(next) {
                                continue;
                            }
                            let (u, v) = ((k + 1) % 3, (k + 2) % 3);
                            let corner = |a: i32, b: i32| {
                                let mut p = [0.0f32; 3];
                                p[k] = grid[k][(c[k] + up) as usize] as f32;
                                p[u] = grid[u][(c[u] + a) as usize] as f32;
                                p[v] = grid[v][(c[v] + b) as usize] as f32;
                                p
                            };
                            let mut quad = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
                            if up == 0 {
                                quad.reverse();
                            }
                            for t in [[0, 1, 2], [0, 2, 3]] {
                                soup.extend(t.iter().flat_map(|&q: &usize| quad[q]));
                            }
                        }
                    }
                }
            }
        }
        soup
    }

    fn volume(f: &Fractured) -> f64 {
        f.pieces.iter().map(|p| p.volume).sum()
    }

    #[test]
    fn a_dumbbell_breaks_in_its_neck() {
        // two 40 mm cubes on a neck of 10 by 10 by 40 mm
        let at = [-0.02, -0.005, 0.005, 0.02];
        let soup = boxes([&[0.0, 0.04, 0.08, 0.12], &at, &at], &|p| {
            p.x < 0.04 || p.x > 0.08 || (p.y.abs() < 0.005 && p.z.abs() < 0.005)
        });
        let f = fracture(&soup, &WANTED).unwrap();
        assert!((volume(&f) / 132e-6 - 1.0).abs() < 1e-4);
        assert!(f.pieces.len() >= 2 && f.pieces.len() <= 4);
        assert_eq!(f.bonds.len(), f.pieces.len() - 1);
        for b in &f.bonds {
            assert!((0.036..=0.084).contains(&b.centroid.x), "{b:?}");
            // cut nearly square to the neck, so not much more than its section
            assert!(b.area >= 0.99e-4 && b.area < 2.5e-4, "{b:?}");
            assert!(b.normal.x.abs() > 0.7);
        }
        // the two heads are the biggest pieces, each with its own weight
        assert!(f.pieces[1].volume > 60e-6 && f.pieces[1].com.x.min(f.pieces[0].com.x) < 0.03);
    }

    #[test]
    fn a_long_angle_breaks_near_its_corner() {
        // legs of 100 mm, 8 mm thick, 20 mm wide
        let soup = boxes(
            [&[0.0, 0.008, 0.1], &[0.0, 0.008, 0.1], &[0.0, 0.02]],
            &|p| p.x < 0.008 || p.y < 0.008,
        );
        let f = fracture(&soup, &WANTED).unwrap();
        assert!(f.pieces.len() >= 2);
        let nearest = f
            .bonds
            .iter()
            .map(|b| b.centroid.x.max(b.centroid.y))
            .fold(f64::INFINITY, f64::min);
        assert!(nearest < 0.03, "{:?}", f.bonds);
        // hulls of the pieces follow the legs and leave the inside open
        let filled: f64 = f
            .pieces
            .iter()
            .flat_map(|p| &p.hulls)
            .map(|h| hull(h).unwrap().volume)
            .sum();
        assert!(filled < 1.5 * volume(&f));
    }

    #[test]
    fn a_cube_stays_whole_with_its_weight_and_balance() {
        let side = [0.01, 0.06];
        let f = fracture(&boxes([&side, &side, &side], &|_| true), &WANTED).unwrap();
        assert_eq!((f.pieces.len(), f.bonds.len()), (1, 0));
        let p = &f.pieces[0];
        assert!((p.volume / 125e-6 - 1.0).abs() < 1e-4);
        assert!(p.com.distance(DVec3::splat(0.035)) < 1e-6);
        let one = p.volume * 0.05f64.powi(2) / 6.0;
        assert!((p.inertia.x_axis.x / one - 1.0).abs() < 1e-3);
        assert_eq!((p.hulls.len(), p.hulls[0].len()), (1, 8));
        assert!(p.cuts.is_empty() && p.source.iter().all(|&t| t < 12));
    }

    #[test]
    fn an_open_surface_is_not_searched() {
        let side = [0.0, 0.05];
        let soup = boxes([&side, &side, &side], &|_| true);
        assert!(fracture(&soup[9..], &WANTED).is_none());
        assert!(fracture(&[], &WANTED).is_none());
    }
}
