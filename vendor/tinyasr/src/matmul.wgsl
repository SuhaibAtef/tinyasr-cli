// SPDX-License-Identifier: GPL-3.0-or-later
struct Dimensions { rows: u32, columns: u32, inner: u32 }
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> dims: Dimensions;

const tile = 16u;
var<workgroup> a: array<array<f32, tile>, tile>;
var<workgroup> b: array<array<f32, tile>, tile>;

@compute @workgroup_size(tile, tile)
fn multiply(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    let panel = col / tile;
    let x = lid.x;
    let y = lid.y;
    var sum = 0.0;
    if col < dims.columns {
        sum = bias[col];
    }
    for (var offset = 0u; offset < dims.inner; offset += tile) {
        a[y][x] = 0.0;
        b[y][x] = 0.0;
        if row < dims.rows && offset + x < dims.inner {
            a[y][x] = input[row * dims.inner + offset + x];
        }
        if offset + y < dims.inner {
            b[y][x] = weights[(panel * dims.inner + offset + y) * tile + x];
        }
        workgroupBarrier();
        for (var p = 0u; p < tile; p++) {
            sum += a[y][p] * b[p][x];
        }
        workgroupBarrier();
    }
    if row < dims.rows && col < dims.columns {
        output[row * dims.columns + col] = sum;
    }
}
