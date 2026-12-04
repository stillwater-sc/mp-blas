---
title: Installation
description: How to build mp-blas and use it from your own CMake project
sidebar:
  order: 1
---

mp-blas is a header-only C++20 library. Its two dependencies,
[MTL5](https://github.com/stillwater-sc/mtl5) (linear algebra) and
[Universal](https://github.com/stillwater-sc/universal) (number types), are
header-only too. CMake first looks for installed copies with `find_package`;
when it does not find one, it fetches that library's headers from `main` with
FetchContent, so you do not need to install them separately.

## Clone and build

```bash
git clone https://github.com/stillwater-sc/mp-blas.git
cd mp-blas

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run the tests

```bash
ctest --test-dir build --output-on-failure
```

## Build options

| Option | Default | Builds |
|--------|---------|--------|
| `MPBLAS_BUILD_APPLICATIONS` | ON | the demonstration programs and studies under `applications/` |
| `MPBLAS_BUILD_TESTS` | ON | the tests under `tests/` |

## Using local MTL5 and Universal checkouts

To build against local checkouts instead of fetching from GitHub:

```bash
cmake -B build \
  -DFETCHCONTENT_SOURCE_DIR_MTL5=../mtl5 \
  -DFETCHCONTENT_SOURCE_DIR_UNIVERSAL=../universal
```

## Using in your own CMake project

`cmake --install` installs the headers and a `mp_blas` config package that
exports the interface target `sw::mp_blas`:

```cmake
find_package(mp_blas CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE sw::mp_blas)
```
