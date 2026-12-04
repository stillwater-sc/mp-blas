# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## Project Overview

mp-blas is the **integration layer** for mixed-precision BLAS routines.
It composes two header-only sister libraries:

- [MTL5](https://github.com/stillwater-sc/mtl5) — C++20 linear algebra
  (dense/sparse kernels: `dot`, `axpy`, `mult` with pluggable accumulators).
- [Universal](https://github.com/stillwater-sc/universal) — parameterized number
  systems (`cfloat`, `posit`, `quire`, ...).

**Architectural rule:** MTL5 is the general linear-algebra layer and MUST NOT
depend on Universal. All MTL5 + Universal coupling lives here in mp-blas.

## Build Commands

```bash
# Dependencies are pulled automatically via FetchContent.
cmake -B build -DCMAKE_BUILD_TYPE=Release -Wno-dev
cmake --build build -j
ctest --test-dir build --output-on-failure

# Use local sister checkouts instead of fetching from GitHub:
cmake -B build -DFETCHCONTENT_SOURCE_DIR_MTL5=../mtl5 \
               -DFETCHCONTENT_SOURCE_DIR_UNIVERSAL=../universal
```

## Architecture

- Header-only composition under `include/sw/mp_blas/`. Namespace: `sw::mp_blas`.
- CMake: INTERFACE library `sw::mp_blas` linking MTL5 + Universal. Options:
  `MPBLAS_BUILD_APPLICATIONS`, `MPBLAS_BUILD_TESTS`.
- `applications/` and `tests/` are organized by BLAS level, in this order:
  `level1/` (vector-vector: axpy, dot, nrm2, scal), `level2/` (matrix-vector:
  gemv, trsv, ger), `level3/` (matrix-matrix: gemm, trsm, syrk).
- `applications/` — demonstration/benchmark programs (each its own CMakeLists).
- `tests/` — lightweight self-checking executables (no external framework);
  register with `mpblas_add_test`.
- `docs/roadmap.md` — milestones and known integration work.

## Documentation Site Architecture

The docs site (`docs-site/`) is an Astro/Starlight site deployed to GitHub Pages
at https://stillwater-sc.github.io/mp-blas/ by `.github/workflows/docs.yml`.

**CRITICAL RULE: `docs-site/src/content/docs/` is 100% GENERATED — NEVER write or edit files there.**

All documentation content lives in `docs/`:

- `docs/site/` — Starlight-specific MDX pages (the splash landing page `index.mdx`)
- `docs/getting-started/` — Installation, quick start
- `docs/*.md` — the studies (level-1 accumulator, dot-product characterization,
  interval BLAS, level-3 accumulator benchmark), the background primers
  (verified computing, interval arithmetic), and the roadmap
- `docs/img/` — Images (copied to `docs-site/public/img/`)
- `docs/results/` — raw benchmark CSVs; not site pages, linked on GitHub

The build pipeline (`npm run build` in `docs-site/`):
1. `sync-content.mjs` wipes `src/content/docs/` and `public/img/` entirely
   (`public/favicon.svg` is tracked and left alone)
2. Copies `docs/site/*.mdx` verbatim (already have frontmatter; an `editUrl` is
   added if missing)
3. Transforms `docs/**/*.md` → adds YAML frontmatter from the H1 and an `editUrl`
   pointing at the `docs/` source, rewrites `.md` links to site URLs and
   `img/` paths to `/mp-blas/img/`, sends other relative links (headers, tests,
   results) to GitHub, and turns ```` ```math ```` fences into `$$` blocks for KaTeX
4. Copies `docs/img/` → `public/img/`
5. Astro builds the static site from the generated content

To add a new doc page:
1. Write the `.md` file in `docs/<category>/` (pure markdown, H1 heading, no frontmatter needed)
2. Add the mapping to `FILE_MAP` in `docs-site/sync-content.mjs`
3. Add it to `sidebar` in `docs-site/astro.config.mjs` (Studies and Background
   list their pages explicitly; a new sidebar section needs a new group)

```bash
# Preview locally
cd docs-site && npm install && npm run dev
```

## Conventions

- C++20, header-only. Match the sister repos (mtl5, mp-spice, mp-iterative,
  mp-ode) for style and CMake structure.
- Conventional Commits. Feature branches + PRs to `main`; CI must pass.
- Never commit build artifacts or downloaded data.
