#!/usr/bin/env node
/**
 * Syncs ALL documentation content from docs/ into Starlight's
 * src/content/docs/ tree.
 *
 * ARCHITECTURAL RULE: src/content/docs/ is 100% GENERATED.
 * ─────────────────────────────────────────────────────────
 * Every page — whether "hand-written" or transformed from repo docs —
 * originates in docs/.  Nothing is ever authored directly in
 * src/content/docs/.  The entire directory is .gitignored.
 *
 * This eliminates the confusion where Claude Code (or humans) write
 * content into docs-site/src/content/docs/ instead of docs/, only to
 * have it ignored by .gitignore or overwritten by this script.
 *
 * Content categories:
 *   1. SITE pages  (docs/site/*.mdx) — copied verbatim (already have frontmatter)
 *   2. SYNCED docs (docs/**\/*.md)   — H1 extracted as title, frontmatter added,
 *                                      image paths & links rewritten, ```math
 *                                      fences turned into $$ blocks for KaTeX
 *
 * Run automatically via `npm run build` / `npm run dev`.
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync, cpSync, rmSync, statSync } from 'fs';
import { dirname, join, posix } from 'path';

const REPO = join(import.meta.dirname, '..');
const DOCS = join(REPO, 'docs');
const OUT  = join(import.meta.dirname, 'src', 'content', 'docs');
const BASE = '/mp-blas';  // Astro base path

// Starlight builds each page's "Edit page" link from editLink.baseUrl plus the
// GENERATED path (src/content/docs/...), which does not exist in the repo. So
// every page gets an editUrl pointing at the file it was made from.
const EDIT = 'https://github.com/stillwater-sc/mp-blas/edit/main';

// Relative links to repo files that are not pages (headers, tests, raw
// results) are sent to the file on GitHub.
const BLOB = 'https://github.com/stillwater-sc/mp-blas';

// ── Site pages (MDX with Starlight components) ────────────────────
// These are copied verbatim — they already contain frontmatter.
const SITE_FILES = {
  'site/index.mdx': 'index.mdx',
};

// ── Synced docs (source path relative to docs/ → dest relative to content/docs/) ──
const FILE_MAP = {
  // ── Getting Started ─────────────────────────────────────────────
  'getting-started/installation.md': 'getting-started/installation.md',
  'getting-started/quick-start.md':  'getting-started/quick-start.md',

  // ── Studies ─────────────────────────────────────────────────────
  'level1-accumulator-study.md':     'studies/level1-accumulator-study.md',
  'dot-product-characterization.md': 'studies/dot-product-characterization.md',
  'interval-blas-study.md':          'studies/interval-blas-study.md',
  'level3-accumulator-benchmark.md': 'studies/level3-accumulator-benchmark.md',

  // ── Background ──────────────────────────────────────────────────
  'verified-computing.md':           'background/verified-computing.md',
  'interval-arithmetic.md':          'background/interval-arithmetic.md',

  // ── Project ─────────────────────────────────────────────────────
  'roadmap.md':                      'project/roadmap.md',
};

// ── Link lookup ───────────────────────────────────────────────────

function buildLinkLookup() {
  const lookup = {};
  for (const [src, dest] of Object.entries(FILE_MAP)) {
    const slug = dest.replace(/\.md$/, '').replace(/\/index$/, '/');
    lookup[src] = `${BASE}/${slug.endsWith('/') ? slug : slug + '/'}`;
  }
  // Site pages are MDX, copied verbatim; a docs/ page can still link to one
  // by its source path (../site/<section>/<page>.mdx), which GitHub resolves.
  for (const [src, dest] of Object.entries(SITE_FILES)) {
    const slug = dest.replace(/\.mdx?$/, '').replace(/(^|\/)index$/, '$1');
    lookup[src] = `${BASE}/${slug === '' || slug.endsWith('/') ? slug : slug + '/'}`;
  }
  return lookup;
}

const LINK_LOOKUP = buildLinkLookup();

// ── Transforms ────────────────────────────────────────────────────

function rewriteLinks(content, srcRelative) {
  const srcDir = posix.dirname(srcRelative);
  // Match ](path.md) and ](path.md#anchor), or .mdx for a site page; the path
  // is resolved via the link lookup and a trailing #section anchor (if any) is
  // preserved verbatim, so cross-page section links survive the rewrite
  // instead of 404-ing.
  return content.replace(/\]\(([^)#]+\.mdx?)(#[^)]*)?\)/g, (match, target, anchor = '') => {
    if (target.startsWith('http://') || target.startsWith('https://')) return match;
    const resolved = posix.normalize(posix.join(srcDir, target));
    const url = LINK_LOOKUP[resolved];
    return url ? `](${url}${anchor})` : match;
  });
}

function rewriteRepoLinks(content, srcRelative) {
  // Every relative link still left after rewriteImagePaths and rewriteLinks
  // points at a repo file that is not a page (a header, a test, a results
  // directory), so it goes to that file on GitHub.
  const srcDir = posix.join('docs', posix.dirname(srcRelative));
  return content.replace(/\]\(([^)#\s]+)(#[^)]*)?\)/g, (match, target, anchor = '') => {
    if (/^[a-z]+:/.test(target) || target.startsWith('/')) return match;
    if (/\.mdx?$/.test(target)) return match;
    const resolved = posix.normalize(posix.join(srcDir, target)).replace(/\/$/, '');
    const abs = join(REPO, resolved);
    const kind = existsSync(abs) && statSync(abs).isDirectory() ? 'tree' : 'blob';
    return `](${BLOB}/${kind}/main/${resolved}${anchor})`;
  });
}

function rewriteMathFences(content) {
  // docs/ writes display math as ```math fences, which GitHub renders and which
  // markdown leaves untouched. On the site the fence would become a code block,
  // so turn it into a $$ block, which remark-math also reads verbatim.
  return content.replace(/^([ \t]*)```math[ \t]*\n([\s\S]*?)^\1```[ \t]*$/gm,
    (_match, indent, body) => `${indent}$$\n${body}${indent}$$`);
}

function extractTitle(content) {
  const match = content.match(/^#\s+(.+)$/m);
  return match ? match[1].trim() : 'Untitled';
}

function stripFirstHeading(content) {
  return content.replace(/^#\s+.+\n*/m, '');
}

function rewriteImagePaths(content) {
  // Source pages use a relative "img/..." or "../img/..." path so the images
  // also render in GitHub's markdown view. Collapse any leading "../"
  // segments to the site-absolute "/mp-blas/img/..." for the built site.
  return content.replace(/\]\((?:\.\.\/)*img\//g, `](${BASE}/img/`);
}

function addFrontmatter(content, srcRelative, editPath) {
  const title = extractTitle(content);
  let body = stripFirstHeading(content);
  body = rewriteMathFences(body);
  body = rewriteImagePaths(body);
  body = rewriteLinks(body, srcRelative);
  body = rewriteRepoLinks(body, srcRelative);
  const safeTitle = title.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  return `---\ntitle: "${safeTitle}"\neditUrl: "${EDIT}/${editPath}"\n---\n\n${body}`;
}

// A site page keeps its own frontmatter; add the editUrl unless it sets one.
function addEditUrl(content, editPath) {
  // Astro accepts frontmatter after a UTF-8 BOM; keep the BOM in front.
  const bom = content.startsWith('﻿') ? '﻿' : '';
  const text = content.slice(bom.length);
  const fm = text.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  // editUrl as a top-level key, bare or quoted.
  if (!fm || /^(['"]?)editUrl\1[ \t]*:/m.test(fm[1])) return content;
  return bom + text.replace(/^---\r?\n/, (open) => `${open}editUrl: "${EDIT}/${editPath}"${open.slice(3)}`);
}

// ── File operations ───────────────────────────────────────────────

function writeOut(destRelative, content) {
  const destPath = join(OUT, destRelative);
  mkdirSync(dirname(destPath), { recursive: true });
  writeFileSync(destPath, content);
}

function syncMarkdown(srcPath, srcRelative, destRelative, editPath) {
  if (!existsSync(srcPath)) {
    console.warn(`  SKIP (not found): ${srcPath}`);
    return;
  }
  const content = readFileSync(srcPath, 'utf-8');
  writeOut(destRelative, addFrontmatter(content, srcRelative, editPath));
}

function copySitePage(srcPath, destRelative, editPath) {
  if (!existsSync(srcPath)) {
    console.warn(`  SKIP (not found): ${srcPath}`);
    return;
  }
  const content = readFileSync(srcPath, 'utf-8');
  writeOut(destRelative, addEditUrl(content, editPath));
}

// ── Main ──────────────────────────────────────────────────────────

// Clear stale Astro data store cache
const astroCache = join(import.meta.dirname, 'node_modules', '.astro');
if (existsSync(astroCache)) {
  rmSync(astroCache, { recursive: true });
}

// Wipe the generated directories — they are 100% generated. Only these two:
// public/favicon.svg is tracked and must survive.
const PUB = join(import.meta.dirname, 'public');
const imgDest = join(PUB, 'img');
for (const dir of [OUT, imgDest]) {
  if (existsSync(dir)) rmSync(dir, { recursive: true });
}
mkdirSync(OUT, { recursive: true });

console.log('Syncing docs/ → docs-site/src/content/docs/ ...');

// 1. Copy site pages (MDX with components, already have frontmatter)
for (const [src, dest] of Object.entries(SITE_FILES)) {
  copySitePage(join(DOCS, src), dest, `docs/${src}`);
  console.log(`  site: ${src} → ${dest}`);
}

// 2. Sync docs/ markdown files (add frontmatter, rewrite links)
for (const [src, dest] of Object.entries(FILE_MAP)) {
  syncMarkdown(join(DOCS, src), src, dest, `docs/${src}`);
  console.log(`  sync: ${src} → ${dest}`);
}

// 3. Copy images to public/ (served as static assets at /mp-blas/img/)
const imgSrc = join(DOCS, 'img');
if (existsSync(imgSrc)) {
  mkdirSync(imgDest, { recursive: true });
  cpSync(imgSrc, imgDest, { recursive: true });
  console.log('  Copied docs/img/ → public/img/');
}

console.log('Done.');
