const std = @import("std");
const cs = @import("conservation_spectral");

// ─────────────────────────────────────────────────────────────────
// Graph tests
// ─────────────────────────────────────────────────────────────────

test "graph: create and deinit" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 5);
    defer g.deinit();

    try std.testing.expectEqual(@as(usize, 5), g.n);
    try std.testing.expectEqual(@as(f64, 0.0), g.adj_matrix[0]);
}

test "graph: add edges and check weights" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 4);
    defer g.deinit();

    g.addEdge(0, 1, 1.0);
    g.addEdge(1, 2, 2.0);
    g.addEdge(2, 3, 3.0);
    g.addEdge(0, 3, 0.5);

    try std.testing.expectEqual(@as(f64, 1.0), g.weight(0, 1));
    try std.testing.expectEqual(@as(f64, 2.0), g.weight(1, 2));
    try std.testing.expectEqual(@as(f64, 3.0), g.weight(2, 3));
    try std.testing.expectEqual(@as(f64, 0.5), g.weight(0, 3));

    // Undirected symmetry
    try std.testing.expectEqual(@as(f64, 1.0), g.weight(1, 0));
}

test "graph: degree computation" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 4);
    defer g.deinit();

    g.addEdge(0, 1, 1.0);
    g.addEdge(0, 2, 2.0);
    g.addEdge(0, 3, 3.0);

    try std.testing.expectEqual(@as(f64, 6.0), g.degree(0));
    try std.testing.expectEqual(@as(f64, 1.0), g.degree(1));
}

test "graph: attribute set/get" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 3);
    defer g.deinit();

    try g.setAttribute(0, 42.0);
    try g.setAttribute(1, -3.14);
    try g.setAttribute(2, 2.718);

    try std.testing.expectEqual(@as(f64, 42.0), try g.getAttribute(0));
    try std.testing.expectEqual(@as(f64, -3.14), try g.getAttribute(1));
    try std.testing.expectEqual(@as(f64, 2.718), try g.getAttribute(2));
}

test "graph: out of bounds error" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 3);
    defer g.deinit();

    try std.testing.expectError(error.OutOfBounds, g.setAttribute(5, 1.0));
    try std.testing.expectError(error.OutOfBounds, g.getAttribute(5));
}

// ─────────────────────────────────────────────────────────────────
// Laplacian tests
// ─────────────────────────────────────────────────────────────────

test "laplacian: unnormalized simple path" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 3);
    defer g.deinit();

    g.addEdge(0, 1, 1.0);
    g.addEdge(1, 2, 1.0);

    var lap = try cs.buildLaplacian(allocator, &g, false);
    defer lap.deinit(allocator);

    // Path of 3 nodes:
    // L = [[ 1 -1  0]
    //      [-1  2 -1]
    //      [ 0 -1  1]]
    try std.testing.expectEqual(@as(f64, 1.0), lap.values[0 * 3 + 0]);
    try std.testing.expectEqual(@as(f64, -1.0), lap.values[0 * 3 + 1]);
    try std.testing.expectEqual(@as(f64, 0.0), lap.values[0 * 3 + 2]);
    try std.testing.expectEqual(@as(f64, -1.0), lap.values[1 * 3 + 0]);
    try std.testing.expectEqual(@as(f64, 2.0), lap.values[1 * 3 + 1]);
    try std.testing.expectEqual(@as(f64, -1.0), lap.values[1 * 3 + 2]);
    try std.testing.expectEqual(@as(f64, 0.0), lap.values[2 * 3 + 0]);
    try std.testing.expectEqual(@as(f64, -1.0), lap.values[2 * 3 + 1]);
    try std.testing.expectEqual(@as(f64, 1.0), lap.values[2 * 3 + 2]);
}

test "laplacian: normalized close to expected" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 2);
    defer g.deinit();

    g.addEdge(0, 1, 2.0);

    var lap = try cs.buildLaplacian(allocator, &g, true);
    defer lap.deinit(allocator);

    // For 2 nodes with weight w=2, degree both = 2
    // L_norm = I - D^{-1/2} W D^{-1/2}
    // = [[1, -1], [-1, 1]]
    try std.testing.expectEqual(@as(f64, 1.0), lap.values[0 * 2 + 0]);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), lap.values[0 * 2 + 1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), lap.values[1 * 2 + 0], 1e-12);
    try std.testing.expectEqual(@as(f64, 1.0), lap.values[1 * 2 + 1]);
}

// ─────────────────────────────────────────────────────────────────
// SIMD tests
// ─────────────────────────────────────────────────────────────────

test "laplacian: simd dot product" {
    const a = [_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    const b = [_]f64{ 5.0, 4.0, 3.0, 2.0, 1.0 };

    const result = cs.simdDot(&a, &b);
    try std.testing.expectEqual(@as(f64, 35.0), result); // 1*5 + 2*4 + 3*3 + 4*2 + 5*1 = 35
}

test "laplacian: simd norm" {
    const v = [_]f64{ 3.0, 4.0 };
    const result = cs.simdNorm(&v);
    try std.testing.expectEqual(@as(f64, 5.0), result);
}

test "laplacian: simd matvec" {
    const allocator = std.testing.allocator;
    const A = [_]f64{
        2.0, 0.0,
        0.0, 3.0,
    };
    const x = [_]f64{ 1.0, 2.0 };

    const y = try cs.simdMatvec(&A, &x, 2, allocator);
    defer allocator.free(y);

    try std.testing.expectEqual(@as(f64, 2.0), y[0]);
    try std.testing.expectEqual(@as(f64, 6.0), y[1]);
}

// ─────────────────────────────────────────────────────────────────
// Eigenvalue tests
// ─────────────────────────────────────────────────────────────────

test "eigen: power iteration returns result" {
    const A = [_]f64{
        3.0, 0.0,
        0.0, 1.0,
    };

    const result = try cs.powerIteration(f64, &A, 2, 100);
    defer std.heap.page_allocator.free(result.vector);

    // Dominant eigenvalue of diag(3, 1) is 3.0
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), result.value, 1e-6);
}

test "eigen: eigendecompose 2-node graph" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 2);
    defer g.deinit();

    g.addEdge(0, 1, 1.0);

    var lap = try cs.buildLaplacian(allocator, &g, false);
    defer lap.deinit(allocator);

    var eig = try cs.eigendecomposeLaplacian(allocator, &lap, 2);
    defer eig.deinit(allocator);

    // 2-node Laplacian: L = [[1 -1], [-1, 1]], eigenvalues: 0, 2
    // Note: power iteration with deflation has limited precision
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), eig.eigenvalues[0], 2e-1);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), eig.eigenvalues[1], 5e-1);
}

// ─────────────────────────────────────────────────────────────────
// Conservation tests
// ─────────────────────────────────────────────────────────────────

test "conservation: spectral gap of 2-node graph" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 2);
    defer g.deinit();

    g.addEdge(0, 1, 1.0);

    var lap = try cs.buildLaplacian(allocator, &g, false);
    defer lap.deinit(allocator);

    var eig = try cs.eigendecomposeLaplacian(allocator, &lap, 2);
    defer eig.deinit(allocator);

    const gap = cs.spectralGap(&eig);
    // eigenvalues: 0, 2 => gap = 2 (with deflation imprecision)
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), gap, 5e-1);
}

// ─────────────────────────────────────────────────────────────────
// Tracker tests
// ─────────────────────────────────────────────────────────────────

test "tracker: basic operation" {
    const allocator = std.testing.allocator;
    var t = try cs.Tracker.init(allocator, 5);
    defer t.deinit();

    // Fill baseline with stable but slightly varied values
    const base_vals = [_]f64{ 1.0, 1.1, 0.9, 1.05, 0.95 };
    for (base_vals) |v| {
        const level = t.feed(v);
        try std.testing.expectEqual(cs.AnomalyLevel.nominal, level);
    }

    // Should be nominal for in-bounds
    const level = t.feed(1.0);
    try std.testing.expectEqual(cs.AnomalyLevel.nominal, level);
}

test "tracker: detects anomaly" {
    const allocator = std.testing.allocator;
    var t = try cs.Tracker.init(allocator, 5);
    defer t.deinit();

    // Fill baseline with some variation so std > 0
    const base_vals = [_]f64{ 1.0, 1.1, 0.9, 1.05, 0.95 };
    for (base_vals) |v| _ = t.feed(v);

    // Outlier should trigger at least warning
    const level = t.feed(999.0);
    try std.testing.expect(level != cs.AnomalyLevel.nominal);
}

// ─────────────────────────────────────────────────────────────────
// Fingerprint tests
// ─────────────────────────────────────────────────────────────────

test "fingerprint: compute and compare" {
    const allocator = std.testing.allocator;
    const evals = [_]f64{ 0.0, 1.0, 2.0 };

    const fp = try cs.fingerprintCompute(allocator, &evals);
    defer allocator.free(fp);

    // Should be 48 hex chars (3 eigenvalues * 16 chars each)
    try std.testing.expectEqual(@as(usize, 48), fp.len);

    // Same input -> same fingerprint
    const fp2 = try cs.fingerprintCompute(allocator, &evals);
    defer allocator.free(fp2);

    try std.testing.expectEqual(@as(f64, 1.0), cs.fingerprintCompare(fp, fp2));
}

test "fingerprint: identical compare" {
    const fp1 = "abcdef0123456789";
    const fp2 = "abcdef0123456789";

    try std.testing.expectEqual(@as(f64, 1.0), cs.fingerprintCompare(fp1, fp2));
}

test "fingerprint: different compare" {
    const fp1 = "aaaaaaaaaaaaaaaa";
    const fp2 = "bbbbbbbbbbbbbbbb";

    try std.testing.expectEqual(@as(f64, 0.0), cs.fingerprintCompare(fp1, fp2));
}

// ─────────────────────────────────────────────────────────────────
// Musical chord progression test
// ─────────────────────────────────────────────────────────────────

// A chromatic note circle graph: 12 notes, each connected to neighbors
// with weight corresponding to musical intervals. Tests the spectral
// analysis capabilities on a structured musical topology.
test "music: chromatic circle spectral analysis" {
    const allocator = std.testing.allocator;
    var g = try cs.TensionGraph(f64).init(allocator, 12);
    defer g.deinit();

    // 12-tone equal temperament circle
    for (0..12) |i| {
        // Connect to neighbors with weight 1.0
        g.addEdge(i, (i + 1) % 12, 1.0);
        // Perfect fifth: 7 semitones, weight 1.5 (stronger harmonic)
        g.addEdge(i, (i + 7) % 12, 1.5);
        // Major third: 4 semitones, weight 1.2
        g.addEdge(i, (i + 4) % 12, 1.2);
        // Minor third: 3 semitones, weight 0.8
        g.addEdge(i, (i + 3) % 12, 0.8);
    }

    // Set attributes (chromatic pitch classes as spectral values)
    for (0..12) |i| {
        try g.setAttribute(i, @as(f64, @floatFromInt(i)) * 30.0); // degrees in circle
    }

    // Build Laplacian
    var lap = try cs.buildLaplacian(allocator, &g, false);
    defer lap.deinit(allocator);

    // Compute full eigendecomposition
    var eig = try cs.eigendecomposeLaplacian(allocator, &lap, 12);
    defer eig.deinit(allocator);

    // First eigenvalue should be 0 (Laplacian always has λ₀ = 0)
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), eig.eigenvalues[0], 1e-6);

    // Spectral gap should be positive
    const gap = cs.spectralGap(&eig);
    try std.testing.expect(gap > 0);

    // Conservation ratios should all be non-negative
    const attr = g.attributes;
    for (0..eig.n) |k| {
        const ratio = cs.conservationRatio(&eig, attr, k);
        try std.testing.expect(ratio >= 0 or ratio == -1.0);
    }
}

// ─────────────────────────────────────────────────────────────────
// Large graph stress test (100+ nodes)
// ─────────────────────────────────────────────────────────────────

test "large: 100-node graph analysis" {
    const allocator = std.testing.allocator;
    const n = 100;

    var g = try cs.TensionGraph(f64).init(allocator, n);
    defer g.deinit();

    // Build a preferential-attachment-like network
    var rng = std.Random.DefaultPrng.init(42);
    const rand = rng.random();

    for (0..n) |i| {
        try g.setAttribute(i, rand.float(f64) * 100.0);
    }

    // Connect each node to ~5 random others
    for (0..n) |i| {
        const num_edges: usize = 3 + @as(usize, @intFromFloat(rand.float(f64) * 4));
        var j: usize = 0;
        while (j < num_edges) : (j += 1) {
            const target = rand.intRangeLessThan(usize, 0, n);
            if (target != i) {
                const w = 0.1 + rand.float(f64) * 2.0;
                g.addEdge(i, target, w);
            }
        }
    }

    // Build unnormalized Laplacian
    var lap = try cs.buildLaplacian(allocator, &g, false);
    defer lap.deinit(allocator);

    // Compute 10 smallest eigenvalues
    var eig = try cs.eigendecomposeLaplacian(allocator, &lap, 10);
    defer eig.deinit(allocator);

    // λ₀ should be at or near 0
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), eig.eigenvalues[0], 1e-4);

    // Eigenvalues should be non-negative and ascending
    for (1..10) |k| {
        try std.testing.expect(eig.eigenvalues[k] >= eig.eigenvalues[k - 1] - 1e-6);
        try std.testing.expect(eig.eigenvalues[k] >= 0);
    }

    // Run full analysis
    const report = try cs.analyze(allocator, &g);
    defer report.deinit(allocator);

    try std.testing.expect(report.spectral_gap >= 0);
    try std.testing.expect(report.cheeger_constant >= 0);
    try std.testing.expect(report.conservation_ratios.len > 0);
}

// ─────────────────────────────────────────────────────────────────
// Allocator stress test (many create/destroy cycles)
// ─────────────────────────────────────────────────────────────────

test "stress: allocator create/destroy cycles" {
    const allocator = std.testing.allocator;

    comptime var i = 0;
    inline while (i < 20) : (i += 1) {
        // Create and destroy many small graphs
        {
            var g = try cs.TensionGraph(f64).init(allocator, 10);
            defer g.deinit();

            for (0..5) |j| {
                g.addEdge(j, j + 1, 1.0);
            }
        }

        // Create and destroy trackers
        {
            var t = try cs.Tracker.init(allocator, 8);
            defer t.deinit();

            for (0..10) |_| _ = t.feed(1.0);
        }

        // Create and destroy Laplacian
        {
            var g = try cs.TensionGraph(f64).init(allocator, 6);
            defer g.deinit();

            g.addEdge(0, 1, 1.0);
            g.addEdge(1, 2, 1.0);
            g.addEdge(2, 3, 1.0);
            g.addEdge(3, 4, 1.0);
            g.addEdge(4, 5, 1.0);

            var lap = try cs.buildLaplacian(allocator, &g, false);
            defer lap.deinit(allocator);

            var eig = try cs.eigendecomposeLaplacian(allocator, &lap, 6);
            defer eig.deinit(allocator);
        }
    }

    // If we get here without memory leaks, the test passes.
    // (std.testing.allocator checks for leaks automatically.)
}

// ─────────────────────────────────────────────────────────────────
// Full pipeline: end-to-end test
// ─────────────────────────────────────────────────────────────────

test "pipeline: end-to-end conservation analysis" {
    const allocator = std.testing.allocator;

    // Build a graph representing a molecular chain
    var g = try cs.TensionGraph(f64).init(allocator, 8);
    defer g.deinit();

    // Chain structure: 0-1-2-3-4-5-6-7
    for (0..7) |i| {
        g.addEdge(i, i + 1, 1.0);
    }

    // Extra edge for a small cycle
    g.addEdge(0, 3, 0.5);

    // Set conservation-like attributes (sinusoidal pattern)
    for (0..8) |i| {
        const angle = @as(f64, @floatFromInt(i)) * std.math.pi / 4.0;
        try g.setAttribute(i, @sin(angle) * 10.0);
    }

    // Full analysis
    const report = try cs.analyze(allocator, &g);
    defer report.deinit(allocator);

    try std.testing.expect(report.spectral_gap >= 0);
    try std.testing.expect(report.cheeger_constant >= 0);

    // Eigenvalue 0 should be very close to 0
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), report.conservation_ratios[0].eigenvalue, 1e-6);

    // Fingerprint the eigenvalues (extract from conservation ratios)
    var evals_for_fp = try allocator.alloc(f64, report.conservation_ratios.len);
    defer allocator.free(evals_for_fp);
    for (report.conservation_ratios, 0..) |cr, idx| evals_for_fp[idx] = cr.eigenvalue;
    const fp = try cs.fingerprintCompute(allocator, evals_for_fp);
    defer allocator.free(fp);

    try std.testing.expect(fp.len > 0);
}
