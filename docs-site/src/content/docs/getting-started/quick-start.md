---
title: Quick Start
description: Run the dot-product demo and call MTL5's level-1 kernels on Universal number types
sidebar:
  order: 2
---

## Run the dot-product accumulation demo

After [building](/mp-blas/getting-started/installation/), run the level-1 demo.
The optional argument is the vector length (default 65536):

```bash
./build/applications/level1/dot_precision/dot_precision
```

For each number type, it quantizes two deterministic pseudo-random vectors to
that type and compares two accumulation strategies against a `double`
reference computed from the same quantized values:

- **native**: `mtl::dot(x, y)`, with the products summed in the element type;
- **mixed**: `mtl::dot<double>(x, y)`, with the products summed in `double`.

## Level-1 kernels on Universal types

The MTL5 kernels run directly on Universal number types. This is the core of
the level-1 smoke test, `tests/level1/test_axpy_dot_smoke.cpp`:

```cpp
#include <mtl/vec/dense_vector.hpp>
#include <mtl/operation/axpy.hpp>
#include <mtl/operation/dot.hpp>
#include <universal/number/posit/posit.hpp>

using T = sw::universal::posit<16, 2>;

mtl::vec::dense_vector<T> x(8, T(1));
mtl::vec::dense_vector<T> y(8, T(2));

mtl::axpy(T(3), x, y);              // y <- 3*x + y
T      d  = mtl::dot(x, y);         // accumulate in T
double dm = mtl::dot<double>(x, y); // accumulate in double
```

The template argument of `mtl::dot` selects the accumulator, independently of
the element type. The [level-1 accumulator
study](/mp-blas/studies/level1-accumulator-study/) sweeps that choice,
including Universal's exact `quire`.

## Layout

The repo is organized by BLAS level:

```
include/sw/mp_blas/       shared composition-layer headers
applications/level1/      level-1 demos and studies
applications/level2/      level-2 studies
applications/level3/      level-3 studies and the matmul_accumulator_bench benchmark
tests/level1/ ... level3/ smoke tests and study tests, per level
docs/                     study write-ups
docs-site/                this site
```
