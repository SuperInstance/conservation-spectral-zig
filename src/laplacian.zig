const std = @import("std");
const graph = @import("graph.zig");

/// Build result for a Laplacian matrix.
pub const LaplacianResult = struct {
    values: []f64, // row-major n×n
    n: usize,
    normalized: bool,

    pub fn deinit(self: *LaplacianResult, allocator: std.mem.Allocator) void {
        allocator.free(self.values);
    }
};

/// Laplacian errors.
pub const LaplacianError = error{
    OutOfMemory,
};

// ---- SIMD helpers ----

const Vec4 = @Vector(4, f64);

/// SIMD dot product of two slices using @Vector(4, f64).
/// Falls back to scalar for non-multiple-of-4 tails.
pub fn simdDot(a: []const f64, b: []const f64) f64 {
    const n = a.len;
    var sum: f64 = 0;
    var i: usize = 0;

    // Process 4 at a time with SIMD
    const leftover = n % 4;
    const limit = n - leftover;
    while (i < limit) : (i += 4) {
        const va: Vec4 = a[i..][0..4].*;
        const vb: Vec4 = b[i..][0..4].*;
        const prod = va * vb;
        sum += prod[0] + prod[1] + prod[2] + prod[3];
    }

    // Tail
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }

    return sum;
}

/// SIMD matrix-vector multiply: y = A * x, using @Vector(4, f64).
pub fn simdMatvec(A: []const f64, x: []const f64, n: usize, allocator: std.mem.Allocator) ![]f64 {
    const y = try allocator.alloc(f64, n);
    errdefer allocator.free(y);

    const leftover = n % 4;
    for (0..n) |i| {
        const row = A[i * n .. i * n + n];
        var dot: f64 = 0;
        var j: usize = 0;
        const limit = n - leftover;
        while (j < limit) : (j += 4) {
            const vr: Vec4 = row[j..][0..4].*;
            const vx: Vec4 = x[j..][0..4].*;
            const prod = vr * vx;
            dot += prod[0] + prod[1] + prod[2] + prod[3];
        }
        while (j < n) : (j += 1) {
            dot += row[j] * x[j];
        }
        y[i] = dot;
    }

    return y;
}

/// SIMD Euclidean norm of a vector.
pub fn simdNorm(v: []const f64) f64 {
    return @sqrt(simdDot(v, v));
}

// ---- Construction ----

/// Build the graph Laplacian: L = D - W (unnormalized) or L_norm = I - D^{-1/2} W D^{-1/2}.
pub fn buildLaplacian(allocator: std.mem.Allocator, g: *const graph.TensionGraph(f64), normalized: bool) LaplacianError!LaplacianResult {
    const n = g.n;

    const values = try allocator.alloc(f64, n * n);
    errdefer allocator.free(values);
    @memset(values, 0);

    // Copy adjacency matrix
    @memcpy(values, g.adj_matrix);

    // Compute degrees
    var deg = try allocator.alloc(f64, n);
    defer allocator.free(deg);
    for (0..n) |i| deg[i] = g.degree(i);

    if (!normalized) {
        // L = D - W, already have W in values, just subtract from diagonal
        for (0..n) |i| {
            values[i * n + i] = deg[i] - values[i * n + i];
        }
        // Off-diagonal: L_ij = -W_ij
        for (0..n) |i| {
            for (0..n) |j| {
                if (i != j) {
                    values[i * n + j] = -values[i * n + j];
                }
            }
        }
    } else {
        // L = I - D^{-1/2} W D^{-1/2}
        var inv_sqrt_deg = try allocator.alloc(f64, n);
        defer allocator.free(inv_sqrt_deg);
        for (0..n) |i| {
            inv_sqrt_deg[i] = if (deg[i] > 0) 1.0 / @sqrt(deg[i]) else 0.0;
        }

        for (0..n) |i| {
            for (0..n) |j| {
                const val = inv_sqrt_deg[i] * values[i * n + j] * inv_sqrt_deg[j];
                if (i == j)
                    values[i * n + j] = 1.0 - val
                else
                    values[i * n + j] = -val;
            }
        }
    }

    return LaplacianResult{ .values = values, .n = n, .normalized = normalized };
}
