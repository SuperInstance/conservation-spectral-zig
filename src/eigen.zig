const std = @import("std");
const laplacian = @import("laplacian.zig");

/// Result of eigendecomposition.
pub const EigenResult = struct {
    eigenvalues: []f64, // length n, sorted ascending
    eigenvectors: []f64, // n×n column-major: column i = eigenvector for eigenvalue i
    n: usize,

    pub fn deinit(self: *EigenResult, allocator: std.mem.Allocator) void {
        allocator.free(self.eigenvalues);
        allocator.free(self.eigenvectors);
    }
};

pub const EigenError = error{
    AllocationFailed,
    NoConvergence,
};

/// Comptime-generic power iteration. Works for f32, f64, or any float type.
pub fn powerIteration(comptime T: type, matrix: []const T, n: usize, max_iters: usize) !struct { value: T, vector: []T } {
    const allocator = std.heap.page_allocator;

    var v = try allocator.alloc(T, n);
    errdefer allocator.free(v);

    // Initialize with varied seed
    for (0..n) |i| {
        v[i] = @as(T, @floatFromInt(i + 1));
    }

    // Normalize
    var norm: T = 0;
    for (v) |val| norm += val * val;
    norm = @sqrt(norm);
    if (norm > 0) {
        for (0..n) |i| v[i] /= norm;
    }

    var lambda: T = 0;

    for (0..max_iters) |_| {
        // w = A * v
        var w = try allocator.alloc(T, n);
        defer allocator.free(w);
        @memset(w, 0);

        for (0..n) |i| {
            var sum: T = 0;
            for (0..n) |j| {
                sum += matrix[i * n + j] * v[j];
            }
            w[i] = sum;
        }

        // Normalize w into v
        norm = 0;
        for (w) |val| norm += val * val;
        norm = @sqrt(norm);
        if (norm < 1e-30) break;
        for (0..n) |i| v[i] = w[i] / norm;

        // Rayleigh quotient: v^T A v
        var rq: T = 0;
        for (0..n) |i| {
            var av: T = 0;
            for (0..n) |j| av += matrix[i * n + j] * v[j];
            rq += v[i] * av;
        }

        if (@abs(rq - lambda) < 1e-12) {
            lambda = rq;
            break;
        }
        lambda = rq;
    }

    return .{ .value = lambda, .vector = v };
}

/// Compute k smallest eigenvalues/vectors of a Laplacian using power iteration
/// on the shifted matrix M = shift*I - L, then deflating.
pub fn eigendecomposeLaplacian(allocator: std.mem.Allocator, lap: *const laplacian.LaplacianResult, k: usize) (EigenError || error{OutOfMemory})!EigenResult {
    const n = lap.n;
    const n_ev = if (k == 0 or k > n) n else k;

    var evals = try allocator.alloc(f64, n);
    errdefer allocator.free(evals);
    @memset(evals, 0);

    var evecs = try allocator.alloc(f64, n * n);
    errdefer allocator.free(evecs);
    @memset(evecs, 0);

    // Shift = max diagonal element of L
    var shift: f64 = 0;
    for (0..n) |i| {
        const d = lap.values[i * n + i];
        if (d > shift) shift = d;
    }

    // M = shift*I - L
    var M = try allocator.alloc(f64, n * n);
    errdefer allocator.free(M);
    for (0..n * n) |idx| M[idx] = -lap.values[idx];
    for (0..n) |i| M[i * n + i] += shift;

    // Residual matrix for deflation
    var R = try allocator.alloc(f64, n * n);
    errdefer allocator.free(R);
    @memcpy(R, M);

    var v = try allocator.alloc(f64, n);
    errdefer allocator.free(v);
    var w = try allocator.alloc(f64, n);
    errdefer allocator.free(w);

    for (0..n_ev) |ev| {
        // Varied seed per eigenvector
        for (0..n) |i| {
            v[i] = 1.0 / @as(f64, @floatFromInt(i + 1 + ev));
        }

        // Normalize
        var norm: f64 = 0;
        for (v) |val| norm += val * val;
        norm = @sqrt(norm);
        if (norm > 0) {
            for (0..n) |i| v[i] /= norm;
        }

        var lambda: f64 = 0;
        const max_iter: usize = 5000;
        const tol: f64 = 1e-12;

        for (0..max_iter) |_| {
            // w = R * v
            @memset(w, 0);
            for (0..n) |i| {
                var sum: f64 = 0;
                for (0..n) |j| {
                    sum += R[i * n + j] * v[j];
                }
                w[i] = sum;
            }

            norm = 0;
            for (w) |val| norm += val * val;
            norm = @sqrt(norm);
            if (norm < 1e-30) break;
            for (0..n) |i| v[i] = w[i] / norm;

            // Rayleigh quotient
            for (0..n) |i| {
                var av: f64 = 0;
                for (0..n) |j| av += R[i * n + j] * v[j];
                w[i] = av;
            }
            var rq: f64 = 0;
            for (0..n) |i| rq += v[i] * w[i];

            if (@abs(rq - lambda) < tol) {
                lambda = rq;
                break;
            }
            lambda = rq;
        }

        // Eigenvalue of L = shift - lambda_M
        evals[ev] = shift - lambda;

        // Store eigenvector in column ev (column-major: ev*n + i)
        for (0..n) |i| {
            evecs[ev * n + i] = v[i];
        }

        // Deflate: R = R - lambda * v * v^T
        for (0..n) |i| {
            for (0..n) |j| {
                R[i * n + j] -= lambda * v[i] * v[j];
            }
        }
    }

    allocator.free(R);

    // Sort eigenvalues ascending (bubble sort for simplicity)
    for (0..n - 1) |i| {
        for (i + 1..n) |j| {
            if (evals[j] < evals[i]) {
                // Swap eigenvalues
                const tmp_e = evals[i];
                evals[i] = evals[j];
                evals[j] = tmp_e;
                // Swap eigenvectors (columns i and j)
                for (0..n) |r| {
                    const tv = evecs[i * n + r];
                    evecs[i * n + r] = evecs[j * n + r];
                    evecs[j * n + r] = tv;
                }
            }
        }
    }

    allocator.free(M);
    allocator.free(v);
    allocator.free(w);

    return EigenResult{ .eigenvalues = evals, .eigenvectors = evecs, .n = n };
}
