# frac-web

The convex decomposition of `frac-collision` as a WebAssembly module, for
browsers and Node. A closed triangle mesh goes in; a few convex hulls come
out, for a physics engine that wants convex colliders.

```sh
rustup target add wasm32-unknown-unknown
crates/frac-web/build.sh out/frac_web.wasm
node crates/frac-web/check.mjs out/frac_web.wasm
```

The module has no imports. It exports its `memory` and two functions:

| Export | |
|---|---|
| `reserve(floats)` | room for the triangles, as 32-bit floats: `x y z` for each of three corners |
| `split(at, floats, max_hulls, max_vertices)` | address of a list of 64-bit floats: the number of hulls, then for each its vertex count and `x y z` per vertex |

[`check.mjs`](check.mjs) shows a caller in 15 lines. Use a fresh instance per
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
