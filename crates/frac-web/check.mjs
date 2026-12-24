// Runs the built module on a box, an L and a bar, as a browser would.
//   node crates/frac-web/check.mjs out/frac_web.wasm
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const module = new WebAssembly.Module(readFileSync(process.argv[2]));
assert.deepEqual(WebAssembly.Module.imports(module), []);

function split(soup, maxHulls, maxVertices) {
  const { exports } = new WebAssembly.Instance(module);
  const at = exports.reserve(soup.length);
  new Float32Array(exports.memory.buffer, at, soup.length).set(soup);
  let p = exports.split(at, soup.length, maxHulls, maxVertices) / 8;
  const found = new Float64Array(exports.memory.buffer);
  return Array.from({ length: found[p++] }, () => {
    const n = found[p++];
    const points = Array.from({ length: n }, (_, i) => [...found.slice(p + 3 * i, p + 3 * i + 3)]);
    p += 3 * n;
    return points;
  });
}

function fracture(soup, { pieces = 8, hulls = 16, vertices = 32, smallest = 0.01, weakness = 0.03 } = {}) {
  const { exports } = new WebAssembly.Instance(module);
  const at = exports.reserve(soup.length);
  new Float32Array(exports.memory.buffer, at, soup.length).set(soup);
  let p = exports.fracture(at, soup.length, pieces, hulls, vertices, smallest, weakness) / 8;
  const found = new Float64Array(exports.memory.buffer);
  const some = (n) => found.slice(p, (p += n));
  const list = (read) => Array.from({ length: found[p++] }, read);
  return {
    pieces: list(() => ({
      volume: found[p++],
      com: some(3),
      inertia: some(6),
      hulls: list(() => some(3 * found[p++])),
      surface: list(() => ({ from: found[p++], corners: some(9) })),
      cuts: list(() => some(9)),
    })),
    bonds: list(() => ({ pieces: some(2), area: found[p++], centroid: some(3), normal: some(3), second: some(6), weakness: found[p++] })),
  };
}

/** A flat outline with straight sides, from z = 0 to z = 1. `caps` are its triangles. */
function prism(outline, caps) {
  const at = (i, z) => [...outline[i], z];
  const soup = caps.flatMap(([a, b, c]) => [at(a, 0), at(c, 0), at(b, 0), at(a, 1), at(b, 1), at(c, 1)]);
  outline.forEach((_, i) => {
    const j = (i + 1) % outline.length;
    soup.push(at(i, 0), at(j, 0), at(j, 1), at(i, 0), at(j, 1), at(i, 1));
  });
  return soup.flat();
}

const box = split(prism([[0, 0], [3, 0], [3, 2], [0, 2]], [[0, 1, 2], [0, 2, 3]]), 16, 24);
assert.equal(box.length, 1);
assert.equal(box[0].length, 8);
const ell = split(prism([[0, 0], [4, 0], [4, 1], [1, 1], [1, 3], [0, 3]], [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]), 16, 24);
assert.equal(ell.length, 2);
assert.deepEqual(split([], 16, 24), []);

const near = (a, b, by) => assert.ok(Math.abs(a - b) < by, `${a} is not ${b}`);
const bar = fracture(prism([[0, 0], [12, 0], [12, 1], [0, 1]], [[0, 1, 2], [0, 2, 3]]));
assert.ok(bar.pieces.length >= 2 && bar.bonds.length === bar.pieces.length - 1);
near(bar.pieces.reduce((sum, piece) => sum + piece.volume, 0), 12, 1e-6);
for (const { area, normal } of bar.bonds) assert.ok(area > 0.99 && area < 2 && Math.abs(normal[0]) > 0.7);
const cube = fracture(prism([[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2], [0, 2, 3]]));
assert.deepEqual([cube.pieces.length, cube.bonds.length], [1, 0]);
near(cube.pieces[0].inertia[0], 1 / 6, 1e-9);
assert.equal(fracture([]).pieces.length, 0);
console.log('frac-web: ok');
