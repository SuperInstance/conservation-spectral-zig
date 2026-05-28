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

// Re-export key types for flat access (avoid usingnamespace deprecation)
pub const TensionGraph = graph.TensionGraph;
pub const GraphF64 = graph.GraphF64;
pub const GraphF32 = graph.GraphF32;
pub const LaplacianResult = laplacian.LaplacianResult;
pub const LaplacianError = laplacian.LaplacianError;
pub const buildLaplacian = laplacian.buildLaplacian;
pub const simdDot = laplacian.simdDot;
pub const simdMatvec = laplacian.simdMatvec;
pub const simdNorm = laplacian.simdNorm;
pub const EigenResult = eigen.EigenResult;
pub const EigenError = eigen.EigenError;
pub const powerIteration = eigen.powerIteration;
pub const eigendecomposeLaplacian = eigen.eigendecomposeLaplacian;
pub const ConservationRatio = conservation.ConservationRatio;
pub const AnalysisReport = conservation.AnalysisReport;
pub const conservationRatio = conservation.conservationRatio;
pub const spectralGap = conservation.spectralGap;
pub const cheegerConstant = conservation.cheegerConstant;
pub const analyze = conservation.analyze;
pub const Tracker = tracker.Tracker;
pub const AnomalyLevel = tracker.AnomalyLevel;
pub const fingerprintCompute = fingerprint.fingerprintCompute;
pub const fingerprintCompare = fingerprint.fingerprintCompare;
