#!/usr/bin/env node
/**
 * Syncs ALL documentation content into Starlight's src/content/docs/ tree.
 *
 * ARCHITECTURAL RULE: src/content/docs/ is 100% GENERATED.
 * ─────────────────────────────────────────────────────────
 * Every page originates in docs/.  Nothing is ever authored directly in
 * src/content/docs/.  The entire directory is .gitignored.
 *
 * Content categories:
 *   1. SITE pages  (docs/site/*.mdx)  — copied verbatim (already have frontmatter)
 *   2. SYNCED docs (docs/**\/*.md)     — H1 extracted as title, frontmatter added,
 *                                       image paths & links rewritten, ```math
 *                                       fences turned into $$ blocks for KaTeX
 *
 * Run automatically via `npm run build` / `npm run dev`.
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync, cpSync, rmSync, statSync } from 'fs';
import { dirname, join, posix } from 'path';

const REPO = join(import.meta.dirname, '..');
const DOCS = join(REPO, 'docs');
const OUT  = join(import.meta.dirname, 'src', 'content', 'docs');
const PUB  = join(import.meta.dirname, 'public');
const BASE = '/mp-blas';  // Astro base path
const GITHUB = 'https://github.com/stillwater-sc/mp-blas';

// ── Site pages (MDX with Starlight components) ────────────────────
// These are copied verbatim — they already contain frontmatter.
const SITE_FILES = {
  'site/index.mdx': 'index.mdx',
};

// ── Synced docs (source path relative to docs/ → dest relative to content/docs/) ──
const FILE_MAP = {
  'getting-started/index.md':          'getting-started/index.md',
  'level1-accumulator-study.md':       'studies/level1-accumulator-study.md',
  'dot-product-characterization.md':   'studies/dot-product-characterization.md',
  'interval-blas-study.md':            'studies/interval-blas-study.md',
  'level3-accumulator-benchmark.md':   'studies/level3-accumulator-benchmark.md',
  'verified-computing.md':             'background/verified-computing.md',
  'interval-arithmetic.md':            'background/interval-arithmetic.md',
  'roadmap.md':                        'roadmap.md',
};

// ── Link lookup ───────────────────────────────────────────────────

function slugUrl(slug) {
  return `${BASE}/${slug.endsWith('/') ? slug : slug + '/'}`;
}

function buildLinkLookup() {
  const lookup = {};
  // Keys are paths relative to docs/, as a docs/ page resolves its links.
  for (const [src, dest] of Object.entries(FILE_MAP)) {
    lookup[src] = slugUrl(dest.replace(/\.md$/, '').replace(/(^|\/)index$/, '$1'));
  }
  for (const [src, dest] of Object.entries(SITE_FILES)) {
    lookup[src] = slugUrl(dest.replace(/\.mdx?$/, '').replace(/(^|\/)index$/, '$1'));
  }
  return lookup;
}

const LINK_LOOKUP = buildLinkLookup();

// ── Transforms ────────────────────────────────────────────────────

function rewriteLinks(content, srcRelative) {
  const srcDir = posix.dirname(srcRelative);
  // Match ](path.md) and ](path.md#anchor), or .mdx for a site page; the path
  // is resolved via the link lookup and a trailing #section anchor (if any) is
  // preserved verbatim, so cross-page section links survive the rewrite.
  return content.replace(/\]\(([^)#]+\.mdx?)(#[^)]*)?\)/g, (match, target, anchor = '') => {
    if (target.startsWith('http://') || target.startsWith('https://')) return match;
    const resolved = posix.normalize(posix.join(srcDir, target));
    const url = LINK_LOOKUP[resolved];
    return url ? `](${url}${anchor})` : match;
  });
}

function rewriteRepoLinks(content, srcRelative) {
  // Every remaining relative link that is not a page or an image (headers,
  // sources, tests, raw results) points at a file in the repository, so it
  // goes to that file on GitHub. Runs after rewriteImagePaths and
  // rewriteLinks, which leave only such links relative.
  const srcDir = posix.join('docs', posix.dirname(srcRelative));
  return content.replace(/\]\(([^)#\s]+)(#[^)]*)?\)/g, (match, target, anchor = '') => {
    if (/^[a-z]+:/.test(target) || target.startsWith('/')) return match;
    if (/\.mdx?$/.test(target)) return match;
    const resolved = posix.normalize(posix.join(srcDir, target)).replace(/\/$/, '');
    const abs = join(REPO, resolved);
    const kind = existsSync(abs) && statSync(abs).isDirectory() ? 'tree' : 'blob';
    return `](${GITHUB}/${kind}/main/${resolved}${anchor})`;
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
  // docs/ pages use a relative "img/..." or "../img/..." path so the images
  // also render in GitHub's markdown view. Collapse it to the site-absolute
  // "/mp-blas/img/..." for the built site.
  return content.replace(/\]\((?:\.\.\/)*img\//g, `](${BASE}/img/`);
}

function frontmatter(title, extra = '') {
  const safeTitle = title.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  return `---\ntitle: "${safeTitle}"\n${extra}---\n\n`;
}

function addFrontmatter(content, srcRelative) {
  let body = stripFirstHeading(content);
  body = rewriteMathFences(body);
  body = rewriteImagePaths(body);
  body = rewriteLinks(body, srcRelative);
  body = rewriteRepoLinks(body, srcRelative);
  // Starlight builds an edit link from editLink.baseUrl plus the GENERATED
  // path (src/content/docs/...), which is not where the page is written.
  const edit = `editUrl: "${GITHUB}/edit/main/docs/${srcRelative}"\n`;
  return frontmatter(extractTitle(content), edit) + body;
}

// ── File operations ───────────────────────────────────────────────

function writeOut(destRelative, content) {
  const destPath = join(OUT, destRelative);
  mkdirSync(dirname(destPath), { recursive: true });
  writeFileSync(destPath, content);
}

function readSource(srcPath) {
  if (!existsSync(srcPath)) {
    console.warn(`  SKIP (not found): ${srcPath}`);
    return null;
  }
  return readFileSync(srcPath, 'utf-8');
}

// ── Main ──────────────────────────────────────────────────────────

// Clear stale Astro data store cache
const astroCache = join(import.meta.dirname, 'node_modules', '.astro');
if (existsSync(astroCache)) {
  rmSync(astroCache, { recursive: true });
}

// Wipe the generated directories — they are 100% generated
for (const dir of [OUT, join(PUB, 'img')]) {
  if (existsSync(dir)) rmSync(dir, { recursive: true });
}
mkdirSync(OUT, { recursive: true });

console.log('Syncing docs/ → docs-site/src/content/docs/ ...');

// 1. Copy site pages (MDX with components, already have frontmatter)
for (const [src, dest] of Object.entries(SITE_FILES)) {
  const content = readSource(join(DOCS, src));
  if (content === null) continue;
  writeOut(dest, content);
  console.log(`  site: ${src} → ${dest}`);
}

// 2. Sync docs/ markdown files (add frontmatter, rewrite links)
for (const [src, dest] of Object.entries(FILE_MAP)) {
  const content = readSource(join(DOCS, src));
  if (content === null) continue;
  writeOut(dest, addFrontmatter(content, src));
  console.log(`  sync: ${src} → ${dest}`);
}

// 3. Copy docs/img/ to public/ (served as static assets at /mp-blas/img/)
const imgSrc = join(DOCS, 'img');
if (existsSync(imgSrc)) {
  const imgDest = join(PUB, 'img');
  mkdirSync(imgDest, { recursive: true });
  cpSync(imgSrc, imgDest, { recursive: true });
  console.log('  Copied docs/img/ → public/img/');
}

console.log('Done.');
