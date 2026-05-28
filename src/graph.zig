const std = @import("std");

/// Comptime-generic tension graph for any numeric type T.
/// Maintains a dense adjacency matrix (n×n) allocated flat.
pub fn TensionGraph(comptime T: type) type {
    return struct {
        const Self = @This();

        n: usize,
        attributes: []T,
        adj_matrix: []T, // flat n*n row-major
        allocator: std.mem.Allocator,

        pub fn init(allocator: std.mem.Allocator, n: usize) !Self {
            const attrs = try allocator.alloc(T, n);
            @memset(attrs, 0);
            const mat = try allocator.alloc(T, n * n);
            @memset(mat, 0);
            return Self{
                .n = n,
                .attributes = attrs,
                .adj_matrix = mat,
                .allocator = allocator,
            };
        }

        pub fn deinit(self: *Self) void {
            self.allocator.free(self.attributes);
            self.allocator.free(self.adj_matrix);
        }

        pub fn setAttribute(self: *Self, vertex: usize, value: T) !void {
            if (vertex >= self.n) return error.OutOfBounds;
            self.attributes[vertex] = value;
        }

        pub fn getAttribute(self: *const Self, vertex: usize) !T {
            if (vertex >= self.n) return error.OutOfBounds;
            return self.attributes[vertex];
        }

        pub fn addEdge(self: *Self, from: usize, to: usize, w: T) void {
            if (from >= self.n or to >= self.n) return;
            self.adj_matrix[from * self.n + to] += w;
            self.adj_matrix[to * self.n + from] += w; // undirected
        }

        pub fn weight(self: *const Self, from: usize, to: usize) T {
            if (from >= self.n or to >= self.n) return 0;
            return self.adj_matrix[from * self.n + to];
        }

        pub fn degree(self: *const Self, vertex: usize) T {
            if (vertex >= self.n) return 0;
            var d: T = 0;
            const row = self.adj_matrix[vertex * self.n .. vertex * self.n + self.n];
            for (row) |w| d += w;
            return d;
        }

        pub fn totalDegree(self: *const Self) T {
            var total: T = 0;
            for (0..self.n) |i| total += self.degree(i);
            return total;
        }
    };
}

// Type aliases for convenience
pub const GraphF64 = TensionGraph(f64);
pub const GraphF32 = TensionGraph(f32);
