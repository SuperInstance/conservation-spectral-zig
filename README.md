# Conservation Spectral SDK for Zig

Spectral graph analysis for conservation physics — built with Zig's comptime,
allocator pattern, SIMD, and error unions for zero-hidden-cost spectral analysis.

## Features

- **Comptime-generic graph**: `TensionGraph(T)` works with `f32`, `f64`, or any float type
- **Explicit allocators**: Zero hidden allocations — all memory flows through Zig's `Allocator`
- **SIMD Laplacian**: `@Vector(4, f64)` dot products, norms, and matrix-vector multiplication
- **Eigendecomposition**: Power iteration with deflation for the k smallest eigenvalues
- **Conservation analysis**: Spectral gap, Cheeger constant, conservation ratios
- **Real-time anomaly detection**: Sliding-window z-score tracker
- **Spectral fingerprinting**: Hash-based fingerprint comparison

## Project Structure

```
conservation-spectral-zig/
├── build.zig          # Build configuration
├── src/
│   ├── root.zig       # Public API re-exports
│   ├── graph.zig      # TensionGraph (comptime-generic)
│   ├── laplacian.zig  # Laplacian with SIMD
│   ├── eigen.zig      # Eigendecomposition
│   ├── conservation.zig # Conservation analysis
│   ├── tracker.zig    # Real-time anomaly tracker
│   └── fingerprint.zig # Spectral fingerprinting
├── tests/
│   └── tests.zig      # 22 tests
└── README.md
```

## Usage

```zig
const cs = @import("conservation_spectral");

// Create a graph
var g = try cs.TensionGraph(f64).init(allocator, 100);
defer g.deinit();

// Add edges
g.addEdge(0, 1, 1.0);
g.addEdge(1, 2, 2.0);

// Set vertex attributes
try g.setAttribute(0, 42.0);

// Run conservation analysis
const report = try cs.analyze(allocator, &g);
defer report.deinit(allocator);

std.debug.print("Spectral gap: {d}\n", .{report.spectral_gap});
std.debug.print("Cheeger: {d}\n", .{report.cheeger_constant});
```

## Building & Testing

```bash
zig build        # Build the library
zig build test   # Run all tests
```

## Zig Features Used

| Feature | Where |
|---------|-------|
| **comptime** | `TensionGraph(T)` generic over float types |
| **Allocator** | Every allocation takes an explicit allocator |
| **SIMD** | `@Vector(4, f64)` in Laplacian operations |
| **Slices** | Zero-copy matrix views |
| **Error unions** | `!T` for allocation and bounds errors |
| **defer/errdefer** | Automatic resource cleanup |
| **enums** | `AnomalyLevel` for tracker states |
| **packed structs** | Efficient bit-level fingerprint hashing |

## Version

0.1.0

## License

MIT

Part of the [SuperInstance OpenConstruct](https://github.com/SuperInstance/OpenConstruct) ecosystem.
