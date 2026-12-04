import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://stillwater-sc.github.io',
  base: '/mp-blas',
  markdown: {
    // The docs carry inline $...$ math, and ```math display blocks that
    // sync-content.mjs turns into $$ blocks.
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [
    starlight({
      title: 'mp-blas -- Mixed-Precision BLAS',
      description:
        'Mixed-precision BLAS kernels under custom arithmetic, composing MTL5 and Universal',
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/stillwater-sc/mp-blas',
        },
      ],
      editLink: {
        // Turns the edit link on. Every page sets its own editUrl (from
        // sync-content.mjs, or in a docs/site/*.mdx frontmatter), because
        // this base would be joined with the generated src/content/docs/ path.
        baseUrl: 'https://github.com/stillwater-sc/mp-blas/edit/main/docs/',
      },
      customCss: ['katex/dist/katex.min.css', './src/styles/custom.css'],
      sidebar: [
        {
          label: 'Getting Started',
          autogenerate: { directory: 'getting-started' },
        },
        {
          label: 'Studies',
          items: [
            { slug: 'studies/level1-accumulator-study' },
            { slug: 'studies/dot-product-characterization' },
            { slug: 'studies/interval-blas-study' },
            { slug: 'studies/level3-accumulator-benchmark' },
          ],
        },
        {
          label: 'Background',
          items: [
            { slug: 'background/verified-computing' },
            { slug: 'background/interval-arithmetic' },
          ],
        },
        { slug: 'roadmap' },
        {
          label: 'Related',
          items: [
            {
              label: 'MTL5 documentation',
              link: 'https://stillwater-sc.github.io/mtl5/',
            },
            {
              label: 'Universal documentation',
              link: 'https://stillwater-sc.github.io/universal/',
            },
            {
              label: 'mp-numerics documentation',
              link: 'https://stillwater-sc.github.io/mp-numerics/',
            },
          ],
        },
      ],
    }),
  ],
});
