// Runs the built module on a box and an L, as a browser would.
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
console.log('frac-web: ok');
