# Website redesign and measurement report

## Changes

- `landing/index.html` introduces a compact hero, installation and benchmark calls to action.
- `landing/assets/styles.css` supplies the shared type scale, quieter hero, focus styles and reduced-motion rules for static pages.
- `landing/benchmarks.html` clarifies that experiments use different settings. Static pages use the updated stylesheet.
- `docs-site/src/css/custom.css` aligns documentation typography and reading width.
- Local font directories contain Geist and Geist Mono Latin variable WOFF2 files and their licenses. The font packages are recorded in the docs package metadata and lockfile.

Geist supplies headings and body text, with system sans-serif fallbacks. Geist Mono supplies technical labels and code. Both use swap loading. Headings scale with viewport width on the homepage.

## Website measurements

Measured on macOS 27.3 (26C62), Node 24.4.1, Docusaurus 3.10.1. Build times are single local `npm run build` wall-clock runs using `/usr/bin/time -p` with existing dependencies and build cache. Sizes are uncompressed filesystem byte totals. Landing includes all static files, including retained legacy font assets. Docs includes all generated pages and assets. These totals do not represent a single page download.

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Docs build time | 5.62 s | 3.02 s | -2.60 s |
| Landing bytes | 840,695 | 900,987 | +60,292 |
| Landing JS bytes | 132,513 | 132,513 | 0 |
| Landing CSS bytes | 260,414 | 261,613 | +1,199 |
| Landing PNG bytes | 103,477 | 103,477 | 0 |
| Landing SVG bytes | 3,535 | 3,535 | 0 |
| Landing font bytes | 79,772 | 130,308 | +50,536 |
| Docs bytes | 22,160,877 | 22,212,865 | +51,988 |
| Docs JS bytes | 4,673,119 | 4,673,119 | 0 |
| Docs CSS bytes | 225,410 | 226,862 | +1,452 |
| Docs PNG bytes | 964,942 | 964,942 | 0 |
| Docs SVG bytes | 364,330 | 364,330 | 0 |
| Docs font bytes | 217,100 | 267,636 | +50,536 |
| Lighthouse Performance | Unavailable | Unavailable | — |
| Lighthouse Accessibility | Unavailable | Unavailable | — |
| Lighthouse Best Practices | Unavailable | Unavailable | — |
| Lighthouse SEO | Unavailable | Unavailable | — |
| LCP | Unavailable | Unavailable | — |
| CLS | Unavailable | Unavailable | — |
| Interaction responsiveness / INP | Unavailable | Unavailable | — |

The build time difference is a single-run observation and may reflect caching. Added fonts increase total stored bytes. No browser lab or real-user metrics were collected, so device, browser and network settings do not apply. Visual checks at the requested viewport widths and font loading in a browser remain outstanding.

## Project benchmarks

Published data is unchanged. The curated Metal quantization series in `landing/assets/data/benchmarks.json` reports 3.64 ms for pure MLX and 0.53 ms for Metal at sequence length 128, and 228.56 ms and 15.57 ms at 8,192. The reported speedups are 6.91× and 14.68× respectively. These are kernel timings, not end-to-end generation throughput. The Falcon memory series reports a 5.95× cache size ratio. Cache size does not establish process memory savings.

Experiment details and raw data are referenced in the benchmark page and repository figures. `BENCHMARK_RESULTS.md` separately describes an Apple M4 16 GB Llama 3.2 3B 4-bit experiment with a 200-token generation limit. Temperature is unrecorded there. Do not combine measurements across these experiments as a controlled comparison. No new model runs were performed.

## Validation and deployment

The production docs build and TypeScript check passed. A local HTML parser checked 133 links across four landing pages for relative file and same-site page anchors and found no missing targets. External links and absolute deployment routes were not checked by that parser. Docusaurus emitted existing blog truncation warnings.

For docs preview, run `cd docs-site && npm run build && npm run serve`. For landing preview, serve `landing/` with a local static server. Netlify retains the existing build in `netlify.toml`, copying the docs build under `/docs/` and landing files to the root. No deployment was performed.
