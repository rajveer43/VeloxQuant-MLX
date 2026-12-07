import { themes as prismThemes } from 'prism-react-renderer';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import type { Config } from '@docusaurus/types';
import type * as Preset from '@docusaurus/preset-classic';

const config: Config = {
  title: 'VeloxQuant-MLX',
  tagline: '16× KV cache compression for Apple Silicon',
  favicon: 'img/favicon.ico',

  // Site-wide <meta name="keywords"> — real vocabulary used throughout the
  // docs (method names, concepts) rather than generic filler, so it stays
  // truthful to what each page actually covers.
  headTags: [
    {
      tagName: 'meta',
      attributes: {
        name: 'keywords',
        content:
          'KV cache compression, KV cache quantization, LLM memory optimization, Apple Silicon, MLX framework, mlx_lm, local LLM inference, on-device AI, long context inference, key-value cache, Metal kernels, token eviction, KIVI, GEAR, KVQuant, RaBitQ, VecInfer, TurboQuant RVQ, H2O, SnapKV, StreamingLLM, SpectralQuant, CommVQ, RateQuant, CacheRoute, low-bit quantization, Llama, Mistral, Qwen, Gemma, run larger LLMs on Mac, reduce LLM memory usage Mac, fit bigger model in Mac RAM, Apple Silicon LLM inference, context length extension, attention cache quantization',
      },
    },
    {
      tagName: 'meta',
      attributes: {
        name: 'description',
        content:
          'Documentation for VeloxQuant-MLX: 43 KV-cache compression methods for MLX on Apple Silicon, up to 16x smaller cache with near-lossless quality, in three lines of code.',
      },
    },
  ],

  future: {
    v4: true,
  },

  url: 'https://veloxquant.dev',
  baseUrl: '/docs/',

  onBrokenLinks: 'throw',
  markdown: {
    hooks: {
      onBrokenMarkdownLinks: 'warn',
    },
  },

  i18n: {
    defaultLocale: 'en',
    locales: ['en'],
  },

  presets: [
    [
      'classic',
      {
        docs: {
          routeBasePath: '/',
          sidebarPath: './sidebars.ts',
          editUrl:
            'https://github.com/rajveer43/veloxquant-mlx/edit/master/docs-site/',
        },
        blog: {
          showReadingTime: true,
          blogTitle: 'VeloxQuant-MLX Blog',
          blogDescription: 'Deep dives into KV cache quantization, Metal kernels, and Apple Silicon LLM inference',
          postsPerPage: 'ALL',
          blogSidebarTitle: 'All posts',
          blogSidebarCount: 'ALL',
          // LaTeX in blog posts: $inline$ and $$display$$. Blog only, so
          // dollar signs in the docs pages keep their literal meaning.
          remarkPlugins: [remarkMath],
          rehypePlugins: [rehypeKatex],
        },
        theme: {
          customCss: ['./src/css/custom.css', require.resolve('katex/dist/katex.min.css')],
        },
        sitemap: {
          lastmod: 'date',
          changefreq: null,
          priority: null,
        },
      } satisfies Preset.Options,
    ],
  ],

  themeConfig: {
    colorMode: {
      defaultMode: 'dark',
      disableSwitch: false,
      respectPrefersColorScheme: true,
    },
    image: 'img/favicon.ico',
    navbar: {
      title: 'VeloxQuant-MLX',
      logo: {
        alt: 'VeloxQuant-MLX Logo',
        src: 'img/logo.svg',
      },
      items: [
        {
          type: 'docSidebar',
          sidebarId: 'gettingStartedSidebar',
          position: 'left',
          label: 'Getting Started',
        },
        {
          type: 'docSidebar',
          sidebarId: 'algorithmsSidebar',
          position: 'left',
          label: 'Algorithms',
        },
        {
          type: 'docSidebar',
          sidebarId: 'guidesSidebar',
          position: 'left',
          label: 'Guides',
        },
        {
          type: 'docSidebar',
          sidebarId: 'apiSidebar',
          position: 'left',
          label: 'API Reference',
        },
        {
          to: '/changelog',
          label: 'Changelog',
          position: 'left',
        },
        {
          to: '/blog',
          label: 'Blog',
          position: 'left',
        },
        {
          href: 'https://github.com/rajveer43/veloxquant-mlx',
          label: 'GitHub',
          position: 'right',
        },
      ],
    },
    footer: {
      style: 'dark',
      links: [
        {
          title: 'Docs',
          items: [
            { label: 'Getting Started', to: '/getting-started/intro' },
            { label: 'Algorithms', to: '/algorithms/overview' },
            { label: 'Guides', to: '/guides/mlx-lm-integration' },
            { label: 'API Reference', to: '/api/cache' },
          ],
        },
        {
          title: 'Community',
          items: [
            {
              label: 'GitHub',
              href: 'https://github.com/rajveer43/veloxquant-mlx',
            },
            {
              label: 'X (Twitter)',
              href: 'https://x.com/Rajveer13Rathod',
            },
            {
              label: 'LinkedIn',
              href: 'https://www.linkedin.com/company/veloxquant',
            },
            {
              label: 'Discord',
              href: 'https://discord.gg/KDGQ9j6C7',
            },
            {
              label: 'Issues',
              href: 'https://github.com/rajveer43/veloxquant-mlx/issues',
            },
            {
              label: '☕ Buy me a coffee',
              href: 'https://buymeacoffee.com/rajveer43',
            },
          ],
        },
        {
          title: 'More',
          items: [
            { label: 'Blog', to: '/blog' },
            { label: 'Changelog', to: '/changelog' },
            { label: 'Home', href: '/' },
          ],
        },
      ],
      copyright: `MIT License © ${new Date().getFullYear()} VeloxQuant-MLX. Built with Docusaurus.`,
    },
    prism: {
      theme: prismThemes.github,
      darkTheme: prismThemes.dracula,
      additionalLanguages: ['python', 'bash', 'toml'],
    },
    // algolia search is configured via env vars on Netlify; disabled locally
    ...(process.env.ALGOLIA_APP_ID ? {
      algolia: {
        appId: process.env.ALGOLIA_APP_ID!,
        apiKey: process.env.ALGOLIA_SEARCH_API_KEY!,
        indexName: 'veloxquant-mlx',
        // contextualSearch requires facets (lang/docusaurus_tag) that only
        // the official DocSearch crawler writes. This index is built by our
        // own scripts/algolia-index.js, which doesn't set those facets, so
        // contextualSearch's auto-applied filter matches zero records and
        // every query silently returns no results. Leave it off until the
        // indexer writes matching facets.
        contextualSearch: false,
      },
    } : {}),
  } satisfies Preset.ThemeConfig,
};

export default config;
