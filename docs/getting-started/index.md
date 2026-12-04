# Getting started

mp-blas is header-only C++20. It composes two header-only sister libraries:

- [MTL5](https://github.com/stillwater-sc/mtl5) for linear algebra;
- [Universal](https://github.com/stillwater-sc/universal) for parameterized
  number systems (half precision, bfloat16, posits, quire
  super-accumulators, ...).

MTL5 deliberately has no dependency on Universal: it is the general
linear-algebra layer. mp-blas is the integration layer where MTL5's kernels
meet Universal's number types.

## Build

```bash
git clone https://github.com/stillwater-sc/mp-blas.git
cd mp-blas

# Dependencies (MTL5 + Universal) are pulled automatically via FetchContent.
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run the smoke tests
ctest --test-dir build --output-on-failure

# Run the dot-product accumulation demo (optional arg: vector length)
./build/applications/level1/dot_precision/dot_precision
```

CMake first looks for an installed Universal and MTL5 through `find_package`.
When it does not find one, it fetches that library's headers from `main` with
FetchContent.

| option | default | builds |
|---|---|---|
| `MPBLAS_BUILD_APPLICATIONS` | ON | the demonstration programs under `applications/` |
| `MPBLAS_BUILD_TESTS` | ON | the tests under `tests/` |

## Use local MTL5 and Universal checkouts

To build against local checkouts instead of fetching from GitHub:

```bash
cmake -B build \
  -DFETCHCONTENT_SOURCE_DIR_MTL5=../mtl5 \
  -DFETCHCONTENT_SOURCE_DIR_UNIVERSAL=../universal
```

## Layout

The repo is organized by BLAS level: **level 1** vector-vector operations
(axpy, dot, nrm2, scal), **level 2** matrix-vector operations (gemv, trsv,
ger), and **level 3** matrix-matrix operations (gemm, trsm, syrk).

```
include/sw/mp_blas/       shared composition-layer headers
applications/level1/      level-1 demos and studies (dot_precision, dot_accumulator_study, ...)
applications/level2/      level-2 studies
applications/level3/      level-3 studies and the matmul_accumulator_bench benchmark
tests/level1/             axpy + dot smoke test across number types, and the level-1 study tests
tests/level2/             gemv smoke test, and the level-2 study tests
tests/level3/             gemm smoke test, and the level-3 study tests
docs/                     this site's content
docs-site/                the Astro/Starlight site that publishes it
```

The [level-3 accumulator benchmark](../level3-accumulator-benchmark.md) shows how
to run `matmul_accumulator_bench`, and the [roadmap](../roadmap.md) lists the
milestones and known integration work.
