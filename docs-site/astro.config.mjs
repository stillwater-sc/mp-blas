import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://stillwater-sc.github.io',
  base: '/mp-blas',
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [
    starlight({
      title: 'Mixed-Precision BLAS',
      description: 'Mixed-precision BLAS kernels under custom arithmetic, composing MTL5 and Universal',
      customCss: [
        'katex/dist/katex.min.css',
      ],
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/stillwater-sc/mp-blas' },
      ],
      editLink: {
        baseUrl: 'https://github.com/stillwater-sc/mp-blas/edit/main/docs/',
      },
      sidebar: [
        {
          label: 'Getting Started',
          autogenerate: { directory: 'getting-started' },
        },
        {
          label: 'Studies',
          items: [
            'studies/level1-accumulator-study',
            'studies/dot-product-characterization',
            'studies/interval-blas-study',
            'studies/level3-accumulator-benchmark',
          ],
        },
        {
          label: 'Background',
          items: [
            'background/verified-computing',
            'background/interval-arithmetic',
          ],
        },
        {
          label: 'Project',
          autogenerate: { directory: 'project' },
        },
        {
          label: 'Related',
          items: [
            { label: 'MTL5', link: 'https://stillwater-sc.github.io/mtl5/' },
            { label: 'Universal', link: 'https://stillwater-sc.github.io/universal/' },
            { label: 'mp-numerics', link: 'https://stillwater-sc.github.io/mp-numerics/' },
          ],
        },
      ],
    }),
  ],
});
