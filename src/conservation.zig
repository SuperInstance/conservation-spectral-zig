const std = @import("std");
const graph = @import("graph.zig");
const laplacian = @import("laplacian.zig");
const eigen = @import("eigen.zig");

/// Conservation ratio for one eigenvector against an attribute array.
/// Measures the variance of the gradient of the attribute projected onto
/// the eigenvector. Lower variance = more conserved along that mode.
pub fn conservationRatio(eig: *const eigen.EigenResult, attr: []const f64, eigenvector_index: usize) f64 {
    if (eig.n != attr.len) return -1.0;
    const n = eig.n;

    // Project attribute onto eigenvector
    // Eigenvectors are column-major: column at index eigenvector_index
    var projection = std.heap.page_allocator.alloc(f64, n) catch return -1.0;
    defer std.heap.page_allocator.free(projection);

    for (0..n) |i| {
        projection[i] = attr[i] * eig.eigenvectors[eigenvector_index * n + i];
    }

    if (n < 2) return 0.0;

    // Gradient of projected values
    var gradient = std.heap.page_allocator.alloc(f64, n - 1) catch return -1.0;
    defer std.heap.page_allocator.free(gradient);

    for (0..n - 1) |i| {
        gradient[i] = projection[i + 1] - projection[i];
    }

    // Variance of gradient
    var mean: f64 = 0;
    for (gradient) |g| mean += g;
    mean /= @as(f64, @floatFromInt(n - 1));

    var variance: f64 = 0;
    for (gradient) |g| {
        const d = g - mean;
        variance += d * d;
    }
    variance /= @as(f64, @floatFromInt(n - 1));

    return variance;
}

/// Spectral gap = largest gap between consecutive eigenvalues (sorted ascending).
pub fn spectralGap(eig: *const eigen.EigenResult) f64 {
    if (eig.n < 2) return 0;
    var max_gap: f64 = 0;
    for (0..eig.n - 1) |i| {
        const gap = eig.eigenvalues[i + 1] - eig.eigenvalues[i];
        if (gap > max_gap) max_gap = gap;
    }
    return max_gap;
}

/// Cheeger constant approximation using the Fiedler vector (2nd eigenvector).
/// Uses the Laplacian to count cut edges.
pub fn cheegerConstant(lap: *const laplacian.LaplacianResult, fiedler: []const f64) f64 {
    const n = lap.n;
    if (n == 0) return 0;

    // Partition based on sign of Fiedler vector
    var in_s = std.heap.page_allocator.alloc(usize, n) catch return 0;
    defer std.heap.page_allocator.free(in_s);

    for (0..n) |i| {
        in_s[i] = if (fiedler[i] < 0) @as(usize, 1) else 0;
    }

    const allocator = std.heap.page_allocator;

    // Count edges crossing the cut
    var cut: f64 = 0;
    var vol_s: f64 = 0;

    // Build degree from diagonal of Laplacian (unnormalized has deg on diagonal)
    var deg = allocator.alloc(f64, n) catch return 0;
    defer allocator.free(deg);
    for (0..n) |i| deg[i] = lap.values[i * n + i];

    for (0..n) |i| {
        if (in_s[i] == 1) {
            vol_s += deg[i];
        }
        for (0..n) |j| {
            if (in_s[i] == 1 and in_s[j] == 0) {
                // Edge weight = -L_ij (since L_ij = -W_ij for i != j)
                cut += -lap.values[i * n + j];
            }
        }
    }

    var total_vol: f64 = 0;
    for (0..n) |i| total_vol += deg[i];

    const vol_comp = total_vol - vol_s;
    const min_vol = if (vol_s < vol_comp) vol_s else vol_comp;

    if (min_vol < 1e-15) return 0;
    return cut / min_vol;
}

/// A conservation ratio entry for one eigenvalue/eigenvector.
pub const ConservationRatio = struct {
    eigenvalue: f64,
    ratio: f64,
};

/// Full spectral conservation analysis report.
pub const AnalysisReport = struct {
    spectral_gap: f64,
    cheeger_constant: f64,
    conservation_ratios: []ConservationRatio,

    pub fn deinit(self: *const AnalysisReport, allocator: std.mem.Allocator) void {
        allocator.free(self.conservation_ratios);
    }
};

/// Run full conservation analysis on a graph.
pub fn analyze(allocator: std.mem.Allocator, g: *const graph.TensionGraph(f64)) !AnalysisReport {
    // Build unnormalized Laplacian
    var lap = try laplacian.buildLaplacian(allocator, g, false);
    defer lap.deinit(allocator);

    // Eigendecompose
    var eig = try eigen.eigendecomposeLaplacian(allocator, &lap, 0);
    defer eig.deinit(allocator);

    // Build attribute array
    const attr = g.attributes;

    // Compute conservation ratios for all eigenvectors
    const ratios = try allocator.alloc(ConservationRatio, eig.n);
    for (0..eig.n) |k| {
        ratios[k] = .{
            .eigenvalue = eig.eigenvalues[k],
            .ratio = conservationRatio(&eig, attr, k),
        };
    }

    const sgap = spectralGap(&eig);

    // Fiedler vector = 2nd eigenvector (index 1)
    var cheeger: f64 = 0;
    if (eig.n >= 2) {
        const fiedler = eig.eigenvectors[1 * eig.n .. 1 * eig.n + eig.n];
        cheeger = cheegerConstant(&lap, fiedler);
    }

    return AnalysisReport{
        .spectral_gap = sgap,
        .cheeger_constant = cheeger,
        .conservation_ratios = ratios,
    };
}
