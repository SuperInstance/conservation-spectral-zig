const std = @import("std");

/// Compute a hex fingerprint string from eigenvalues.
/// Uses XOR-fold mixing for hash-like output.
pub fn fingerprintCompute(allocator: std.mem.Allocator, eigenvalues: []const f64) ![]u8 {
    const n = eigenvalues.len;
    if (n == 0) return error.EmptyInput;

    // Each eigenvalue produces 16 hex chars
    const hex_len = n * 16;
    const hex = try allocator.alloc(u8, hex_len);
    errdefer allocator.free(hex);

    const hex_chars = "0123456789abcdef";

    for (0..n) |i| {
        // Hash the double bits
        var bits = @as(u64, @bitCast(eigenvalues[i]));
        bits ^= bits >> 33;
        bits *%= 0xff51afd7ed558ccd;
        bits ^= bits >> 33;
        bits *%= 0xc4ceb9fe1a85ec53;
        bits ^= bits >> 33;

        // Write 16 hex chars
        for (0..16) |j| {
            const shift = @as(u6, @intCast((15 - j) * 4));
            hex[i * 16 + j] = hex_chars[(@as(usize, @intCast((bits >> shift) & 0xF)))];
        }
    }

    return hex;
}

/// Compare two hex fingerprint strings. Returns similarity in [0, 1].
pub fn fingerprintCompare(fp1: []const u8, fp2: []const u8) f64 {
    if (fp1.len == 0 and fp2.len == 0) return 1.0;

    const min_len = if (fp1.len < fp2.len) fp1.len else fp2.len;
    const max_len = if (fp1.len > fp2.len) fp1.len else fp2.len;
    if (max_len == 0) return 1.0;

    var matches: usize = 0;
    for (0..min_len) |i| {
        if (fp1[i] == fp2[i]) matches += 1;
    }

    return @as(f64, @floatFromInt(matches)) / @as(f64, @floatFromInt(max_len));
}
