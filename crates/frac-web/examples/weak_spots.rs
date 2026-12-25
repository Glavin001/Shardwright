//! Prints where parts break. Each argument is a file of 32-bit floats: a
//! triangle soup in metres.
use frac_web::fracture::{Wanted, fracture};

fn main() {
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path).expect("a file of 32-bit floats");
        let soup: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let t = std::time::Instant::now();
        let wanted = Wanted {
            pieces: 8,
            hulls: 16,
            vertices: 32,
            smallest: 0.01,
            weakness: 0.03,
        };
        let found = fracture(&soup, &wanted);
        print!(
            "{path}: {} triangles, {:.1} s: ",
            soup.len() / 9,
            t.elapsed().as_secs_f64()
        );
        match found {
            None => println!("cannot be searched"),
            Some(f) => {
                let hulls: usize = f.pieces.iter().map(|p| p.hulls.len()).sum();
                let whole: f64 = f.pieces.iter().map(|p| p.volume).sum();
                let filled: f64 = f
                    .pieces
                    .iter()
                    .flat_map(|p| &p.hulls)
                    .map(|h| frac_geom::hull::convex_hull(h).map_or(0.0, |m| m.signed_volume()))
                    .sum();
                let own = f
                    .pieces
                    .iter()
                    .map(|p| p.surface.len() + p.cuts.len())
                    .sum::<usize>();
                print!(
                    "hulls {:.0}% of the part, {own} triangles, ",
                    100.0 * filled / whole
                );
                let share: Vec<_> = f
                    .pieces
                    .iter()
                    .map(|p| format!("{:.0}%", 100.0 * p.volume / whole))
                    .collect();
                let weak: Vec<_> = f
                    .bonds
                    .iter()
                    .map(|b| format!("{}-{} {:.4}", b.pieces[0], b.pieces[1], b.weakness))
                    .collect();
                println!(
                    "{} pieces [{}], {hulls} hulls, bonds [{}]",
                    f.pieces.len(),
                    share.join(" "),
                    weak.join(", ")
                );
            }
        }
    }
}
