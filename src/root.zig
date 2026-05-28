//! Conservation Spectral SDK for Zig.
//!
//! Spectral graph analysis for conservation physics — leveraging Zig's comptime,
//! allocator pattern, SIMD, and error unions for zero-hidden-cost spectral analysis.
//!
//! Top-level re-export of all public API.

pub const graph = @import("graph.zig");
pub const laplacian = @import("laplacian.zig");
pub const eigen = @import("eigen.zig");
pub const conservation = @import("conservation.zig");
pub const tracker = @import("tracker.zig");
pub const fingerprint = @import("fingerprint.zig");

// Convenience re-exports
pub usingnamespace @import("graph.zig");
pub usingnamespace @import("laplacian.zig");
pub usingnamespace @import("eigen.zig");
pub usingnamespace @import("conservation.zig");
pub usingnamespace @import("tracker.zig");
pub usingnamespace @import("fingerprint.zig");
