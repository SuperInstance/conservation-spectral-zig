const std = @import("std");

/// Threshold levels for anomaly detection
pub const AnomalyLevel = enum(u2) {
    nominal = 0,
    warning = 1,
    critical = 2,
};

/// Sliding-window tracker for real-time anomaly detection.
/// Maintains a rolling window of observations and computes z-scores
/// against a baseline established from the first full window.
pub const Tracker = struct {
    const Self = @This();

    window_size: usize,
    count: usize,
    history: []f64,
    baseline_mean: f64,
    baseline_std: f64,
    baseline_set: bool,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, window_size: usize) !Self {
        const history = try allocator.alloc(f64, window_size);
        @memset(history, 0);
        return Self{
            .window_size = window_size,
            .count = 0,
            .history = history,
            .baseline_mean = 0,
            .baseline_std = 0,
            .baseline_set = false,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        self.allocator.free(self.history);
    }

    /// Feed a single observation. Returns the anomaly level.
    pub fn feed(self: *Self, observation: f64) AnomalyLevel {
        // Sliding window
        if (self.count < self.window_size) {
            self.history[self.count] = observation;
            self.count += 1;
        } else {
            // Shift left
            std.mem.copyForwards(f64, self.history[0 .. self.window_size - 1], self.history[1..]);
            self.history[self.window_size - 1] = observation;
        }

        // Establish baseline after first full window
        if (self.count == self.window_size and !self.baseline_set) {
            var sum: f64 = 0;
            for (self.history) |h| sum += h;
            self.baseline_mean = sum / @as(f64, @floatFromInt(self.window_size));

            var variance: f64 = 0;
            for (self.history) |h| {
                const d = h - self.baseline_mean;
                variance += d * d;
            }
            self.baseline_std = @sqrt(variance / @as(f64, @floatFromInt(self.window_size)));
            self.baseline_set = true;
            return .nominal;
        }

        return self.check();
    }

    /// Check current state without feeding.
    pub fn check(self: *const Self) AnomalyLevel {
        if (!self.baseline_set or self.count == 0) return .nominal;

        const latest = self.history[self.count - 1];
        if (self.baseline_std < 1e-15) {
            // Zero-variance baseline: any deviation at all is critical
            if (@abs(latest - self.baseline_mean) > 1e-15) return .critical;
            return .nominal;
        }

        const zscore = @abs(latest - self.baseline_mean) / self.baseline_std;

        if (zscore > 3.0) return .critical;
        if (zscore > 2.0) return .warning;
        return .nominal;
    }

    /// Reset the tracker.
    pub fn reset(self: *Self) void {
        self.count = 0;
        self.baseline_set = false;
        self.baseline_mean = 0;
        self.baseline_std = 0;
    }
};
