# frac-web

Shardwright as a WebAssembly module, for browsers and Node. A closed triangle
mesh goes in. Out come a few convex hulls, for a physics engine that wants
convex colliders, or the pieces that the part would break into, each of convex
hulls, with what holds them together.

```sh
rustup target add wasm32-unknown-unknown
crates/frac-web/build.sh out/frac_web.wasm
node crates/frac-web/check.mjs out/frac_web.wasm
```

The module has no imports. It exports its `memory` and three functions:

| Export | |
|---|---|
| `reserve(floats)` | room for the triangles, as 32-bit floats: `x y z` for each of three corners |
| `split(at, floats, max_hulls, max_vertices)` | address of a list of 64-bit floats: the number of hulls, then for each its vertex count and `x y z` per vertex |

| `fracture(at, floats, max_pieces, max_hulls, max_vertices, smallest, weakness)` | address of a list of 64-bit floats, described [below](#where-a-part-breaks) |

[`check.mjs`](check.mjs) shows both callers. Use a fresh instance per
mesh: memory is never given back, and a mesh that the algorithm cannot
handle traps.

- Hulls are at most `max_hulls`; a part that is already convex stays one hull.
- Vertices are a subset of the full hull's, so a hull never sticks out
  further because of `max_vertices`.
- The answer is the same every time. It runs on one thread; call it from a
  worker.
- The search is lighter than CoACD's defaults (30 iterations instead of
  150, half the samples), which makes it about 3 to 4 times faster. On three
  NIST test parts at 16 hulls the space filled outside the part went from
  5% to 11%, 19% to 22% and 56% to 45% of the part's volume.

## Where a part breaks

`fracture` cuts the part into about 160 cells, computes its fracture modes,
and gathers the cells into pieces along the cuts where it gives way first.
Then it closes every cut that is not weak. A compact part stays one piece, and
nothing falls into crumbs.

| Argument | |
|---|---|
| `max_pieces` | the most pieces; 8 is plenty |
| `max_hulls`, `max_vertices` | the most hulls of a part that stays whole, and vertices of each; every further piece may add one hull |
| `smallest` | no piece is shorter than this along its longest side |
| `weakness` | cuts with a higher weakness are closed, or half again as high when nothing else is left; 0.03 is a good start |

The weakness of a cut is `W / (l V^(2/3))`: its section modulus `W`, the
distance `l` from the cut to the far end of the smaller piece, and the volume
`V` of that piece. It is the force at the far end that snaps the cut, compared
with a compact lump of the same volume. A cube cut in half has about 0.3, a
square bar cut in the middle has 0.03 when it is about six times as long as it
is thick. The material does not change where a uniform part is weak, so it is
not asked for; the caller knows the strength and has the section's geometry.

The answer, in order:

- the number of pieces, from the biggest; 0 when the part cannot be searched,
  for example because its surface is open. Then for each piece:
  - volume, centre of mass (3), inertia about it at density 1
    (`xx yy zz xy xz yz`)
  - the number of hulls, and for each its vertex count and vertices
  - the number of triangles of its share of the surface, and for each the
    number of the input triangle that it lies in, and its corners (9)
  - the number of triangles of its cut faces, and for each its corners (9)
- the number of bonds. Then for each: its two pieces, area, centroid (3),
  mean normal from the first to the second (3), second moments
  `∫ (x-c)(x-c)ᵀ dA` about the centroid (`xx yy zz xy xz yz`), weakness

Small folds in the surface, which CAD kernels leave where fillets meet, do no
harm. The answer is checked: the pieces' volumes add up to the part's.

There is no Clarabel in this module, because it needs JavaScript imports. The
modes are solved with ADMM.
