# Release Notes

Terse, per-version summary generated from `CHANGELOG.md` Conventional Commit subjects -- see `scripts/generate_release_notes.py`. For full detail (why a change was made, all commits/PRs), follow the link to the matching `CHANGELOG.md` section.

## v0.97.0 (2026-12-06)

- **cache**: Add opt-in packed storage for KIVI
- **cache**: Save/load prompt caches that actually round-trip (#1033)
- **blog**: Use $ math delimiters in KIVI post so the docs build passes
- **cache**: Roll back byte counters on trim() for cachegen, minicache, xquant (#1032)
- **blog**: Add end-to-end KIVI walkthrough with LaTeX rendering
- **blog**: Clarify what the KIVI implementation reproduces
- **mlx-lm-integration**: State that save_prompt_cache output from VeloxQuant caches cannot be loaded (#1033)
- **landing**: Switch Plausible analytics to new site ID

[Full changelog entry](CHANGELOG.md#v0970-2026-12-06)

## v0.96.1 (2026-11-29)

- **kitty**: Charge fp16 for single-token key decode, which is stored exactly
- Add CITATION.cff
- Fix README CI claim and split the PR template for docs-only PRs
- Keep one canonical description of the release process
- Link the INITE Atlas listing from the README and landing page
- Link the Startuply profile and good first issues from the README and landing page
- Use veloxquant.dev as the only docs domain
- **citations**: Fix method count, SnapKV authors/venue, and entry years
- **citations**: Replace SpectralQuant placeholder arXiv link
- **contributing**: Add an AI-assisted contribution policy
- **notice**: Make NOTICE informational under plain MIT
- **readme**: Restructure the README around what it is, at a glance, performance and findings
- **security**: Define supported releases and hotfix delivery
- **security**: Define UI server and artifact scope
- **seo**: Add search keywords to PyPI metadata, JSON-LD and the README tagline
- **seo**: Redirect the netlify.app host, link PyPI to the site, fill in sitemap and JSON-LD

[Full changelog entry](CHANGELOG.md#v0961-2026-11-29)

## v0.96.0 (2026-11-22)

- **landing**: Link the Learn AI wiki article from the footer (#978)
- **gear**: Validate arguments and scatter outliers without flattening heads
- **palu**: Validate arguments, reject non-finite prefill KV, share the hi/lo split
- **svdq**: Validate arguments, reject non-finite prefill KV before it reaches the running Gram
- **zipcache**: Validate arguments, report NaN/Inf prefill chunks, keep byte counters honest on trim
- **svdq**: Cache latent_group_slices so decode-path validation costs nothing
- **landing**: Remove the Ollama / LM Studio audience note
- **readme**: Link the Learn AI wiki article

[Full changelog entry](CHANGELOG.md#v0960-2026-11-22)

## v0.95.4 (2026-11-16)

- **landing**: Label calculator figures as estimates and stop applying key-only ratios to the whole cache (#935)
- **landing**: Remove 98% peak-memory claim from stat card and mockups (#930)
- **landing**: State requirements next to the install CTA (#933)
- **vecinfer**: Carry the live length through memory-bound state (#967)
- **vecinfer**: Reconcile per-head smooth with H_kv so GQA keys and queries cancel (#969)
- **vecinfer**: Reject unusable smooth factors at construction (#970)
- **vecinfer**: Save and restore fp16 K/V in stash-mode state (#968)
- Clarify landing page quality claims
- **landing**: Add a plain-English takeaway under every benchmark chart and table (#947)
- **release**: Switch from per-merge releases to a weekly Sunday release (#960)
- **landing**: Break hero subhead before test figures, fix PyPI icon viewBox
- **landing**: Drop test figures from hero subhead
- **landing**: Rewrite hero copy in plain language

[Full changelog entry](CHANGELOG.md#v0954-2026-11-16)

## v0.95.3 (2026-11-12)

- **landing**: Fix mobile overflow, touch targets and contrast found by render audit (#950)
- **landing**: Make the install snippet complete and runnable (#934)
- **landing**: Trim nav and footer links, fix dead Discord invite (#945)
- **deps**: Bump github/codeql-action/analyze from 4.39.1 to 4.39.3
- **deps**: Bump github/codeql-action/init from 4.39.1 to 4.39.3

[Full changelog entry](CHANGELOG.md#v0953-2026-11-12)

## v0.95.2 (2026-11-06)

- **landing**: Make version numbers consistent and sync them on release (#941)

[Full changelog entry](CHANGELOG.md#v0952-2026-11-06)

## v0.95.1 (2026-11-04)

- **kvquant**: Fit key levels per (batch, head) instead of from batch element 0 (#889)

[Full changelog entry](CHANGELOG.md#v0951-2026-11-04)

## v0.95.0 (2026-11-03)

- **landing**: Add a "Use cases" section (#923)
- **vlm-serve**: Track patched models by weak id since MLX nn.Module is unhashable
- **changelog**: Separate the vlm-serve entry from the previous paragraph
- **deps**: Bump follow-redirects from 1.16.0 to 1.16.2 in /docs-site
- **landing**: Switch Plausible analytics to new site ID

[Full changelog entry](CHANGELOG.md#v0950-2026-11-03)

## v0.94.22 (2026-11-02)

- **skvq**: Keep channel reorder only where it helps and default to 4-bit keys/values (#906)
- Move macOS runners from macos-14 to macos-15
- **deps**: Bump joi from 17.13.8 to 17.13.9 in /docs-site
- **deps**: Bump qs from 6.15.2 to 6.15.4 in /docs-site

[Full changelog entry](CHANGELOG.md#v09422-2026-11-02)

## v0.94.21 (2026-10-30)

- **palu**: Add palu_min_fit_rows so the projection is fit on enough rows, not the first chunk (#891)

[Full changelog entry](CHANGELOG.md#v09421-2026-10-30)

## v0.94.20 (2026-10-30)

- **xkv**: Refit the shared basis on every prefill chunk, not only the first (#892)

[Full changelog entry](CHANGELOG.md#v09420-2026-10-30)

## v0.94.19 (2026-10-30)

- **kvtc**: Refit the key/value basis on every prefill chunk, not only the first (#893)

[Full changelog entry](CHANGELOG.md#v09419-2026-10-30)

## v0.94.18 (2026-10-30)

- **svdq**: Refit the key basis on every prefill chunk, not only the first (#890)
- **readme**: Lead with the problem and the measured findings

[Full changelog entry](CHANGELOG.md#v09418-2026-10-30)

## v0.94.17 (2026-10-28)

- **config**: Warn when bit_width_inlier is named for a method that ignores it (#901)
- **deps**: Bump postcss-selector-parser in /docs-site

[Full changelog entry](CHANGELOG.md#v09417-2026-10-28)

## v0.94.16 (2026-10-27)

- **svdq,palu**: Trim() to empty resets the fitted basis and accounting (#898, #899)
- **xkv**: Trim() to empty resets the shared SVD basis and accounting (#897)
- **deps**: Bump actions/setup-python from 7.0.0 to 7.1.0
- **deps**: Bump body-parser from 1.20.6 to 1.20.9 in /docs-site
- **deps**: Bump fast-uri from 3.1.8 to 3.1.9 in /docs-site
- **deps**: Bump filelock from 3.29.0 to 4.2.1 in /scripts
- **deps**: Bump github/codeql-action/analyze from 4.39.0 to 4.39.1
- **deps**: Bump github/codeql-action/init from 4.39.0 to 4.39.1
- **deps-dev**: Bump undici from 7.30.0 to 7.30.1 in /docs-site

[Full changelog entry](CHANGELOG.md#v09416-2026-10-27)

## v0.94.15 (2026-10-25)

- **nestedkv**: Retained rows depended on prefill chunk size (#878)
- **kvquant**: Level fit built [BH,N,L,D] tensors, ~1 ms/token prefill (#879)
- **landing**: Update Discord invite link on the landing page

[Full changelog entry](CHANGELOG.md#v09415-2026-10-25)

## v0.94.14 (2026-10-22)

- **keyformer**: Survivors re-rotated by the wrong angle and offset stalled at the budget (#871)
- **gear**: Prefill SVD'd the whole residual block and built a full N x N U (#873)
- **svdq**: Prefill fit SVD'd the whole key block and built a full S x S U (#875)
- Pin workflow actions to commit SHAs (#848)
- **deps**: Bump actions/checkout from 4.4.0 to 7.0.1
- **deps**: Bump actions/download-artifact from 4.3.0 to 8.0.2
- **deps**: Bump actions/github-script from 7.1.0 to 9.0.0
- **deps**: Bump actions/setup-python from 5.6.0 to 7.0.0
- **deps**: Bump actions/upload-artifact from 4.6.2 to 7.0.2

[Full changelog entry](CHANGELOG.md#v09414-2026-10-22)

## v0.94.13 (2026-10-21)

- **cache**: Kvtc re-encoded the whole history on every decode step (#841)
- **rocketkv**: Retained rows depended on how prefill was chunked (#845)
- **svdq**: Batch size > 1 raised an opaque broadcast error (#847)
- **a2ats**: Decode ran a per-head selection and host sync for a one-token retrieval set (#846)
- **age_tiered**: Decode re-quantized the whole history every step (#846)
- **chunkkv**: Prefill ran full chunk-eviction machinery on every token (#846)
- **curdkv**: Leverage scores used a per-token SVD that dominated prefill (#842)
- **palu**: Prefill fit SVD'd the whole token block for a D x D result (#846)
- **pyramidkv**: Reference eviction synced to the host per evicted token (#846)
- **snapkv**: Budget caps the prompt, not total length (#844)
- **deps**: Bump certifi from 2026.5.20 to 2026.10.19 in /scripts
- **deps**: Bump pillow from 12.3.0 to 13.0.0 in /scripts

[Full changelog entry](CHANGELOG.md#v09413-2026-10-21)

## v0.94.12 (2026-10-21)

- **cache**: Pyramidkv/squeeze evicted the token they had just received (#839)
- **cache**: Pyramidkv/squeeze reported the retained row count as offset (#389)
- **cache**: Snapkv/nestedkv accepted a budget that left nothing evictable (#843)
- **cache**: Svdq/palu/kvtc/xkv froze a basis fit on a single row (#840)

[Full changelog entry](CHANGELOG.md#v09412-2026-10-21)

## v0.94.11 (2026-10-20)

- **benchmarks**: Cacheroute benchmark compared planned load to realized load and over-counted hits
- **benchmarks**: Rabitq benchmark overstated compression (16x vs ~9x measured)
- **benchmarks**: Workload replay crashed by default and merged separate requests
- **cache**: Snapkv dropped earlier rows when an S==1 call preceded an S>1 call
- **cache**: Streaming_llm window_size<=0 silently disabled eviction
- **cache**: TurboQuantKVCache quantized un-normalised keys and crashed on bf16
- **ci**: Copyright-watch showed no reason when the Resend alert failed
- **docs**: Maturity badge markers were HTML comments, breaking the Docusaurus (MDX) build
- **math**: Polar_angle_pdf crashed on NumPy 1.x (np.trapezoid is 2.0+)
- **profiling**: Profile multimodal configs via text_config
- **tests**: Skip rabitq benchmark test when matplotlib is missing
- **deps**: Bump aiohttp from 3.14.3 to 3.14.4 in /scripts
- **landing**: Remove the LinkedIn badge from the site footer

[Full changelog entry](CHANGELOG.md#v09411-2026-10-20)

## v0.94.10 (2026-10-16)

- **cache**: AnchorKV crashed when the first call was a single token
- **cache**: ChunkKV returned float32 for bfloat16 input after the first call
- **cache**: PALU silently dropped batch rows beyond the first
- **codebooks**: Adaptive codebook observe() crashed on bfloat16 input
- **integration**: Don't install the Mistral template on tokenizers with no chat template
- **math**: Lloyd-Max under-converged and mis-integrated cells at high bit widths
- **memory**: Failed allocate left a phantom active owner in the block pool
- **memory**: Odd n_blocks silently dropped a block when separate_kv is on
- **memory**: PoolBackedKVCache crashed on deepcopy (mlx_lm LRUPromptCache)
- **metal**: Qjl_encode segfaulted on an empty batch
- **rabitq**: Fit/encode/search crashed on bfloat16 input
- **spectral**: All-zero vectors decoded to non-zero output
- **spectral**: Participation ratio and water-fill broke on small-scale data
- **transfer**: Transfer_cache destroyed an in-memory mapper's weights
- **weight**: All-zero weight rows dequantized to non-zero output

[Full changelog entry](CHANGELOG.md#v09410-2026-10-16)

## v0.94.9 (2026-10-16)

- **handlers**: OutlierSplitHandler decode crashed on bfloat16 input

[Full changelog entry](CHANGELOG.md#v0949-2026-10-16)

## v0.94.8 (2026-10-16)

- **metal**: Reject inputs three kernel wrappers silently mishandled

[Full changelog entry](CHANGELOG.md#v0948-2026-10-16)

## v0.94.7 (2026-10-16)

- **planning**: Probe methods promoted into the ranking after a serve-tier drop
- **profiling**: Copy/deepcopy of a cache profiler raised RecursionError

[Full changelog entry](CHANGELOG.md#v0947-2026-10-16)

## v0.94.6 (2026-10-15)

- **core**: EncodedVector.memory_bytes mis-sized dtypes missing from its table
- **integration**: Mistral template rejected an empty initial system message
- **math**: Lloyd-Max left dead centroids at the support edges for narrow PDFs

[Full changelog entry](CHANGELOG.md#v0946-2026-10-15)

## v0.94.5 (2026-10-15)

- **ratequant**: Isolate calibration prompts so they don't share a KV cache

[Full changelog entry](CHANGELOG.md#v0945-2026-10-15)

## v0.94.4 (2026-10-14)

- **artifacts**: Saved .npy artifacts were created 0600 instead of honouring umask

[Full changelog entry](CHANGELOG.md#v0944-2026-10-14)

## v0.94.3 (2026-10-14)

- **recommend**: 1B advice no longer says to switch to the recommended method; validate model_class/chip

[Full changelog entry](CHANGELOG.md#v0943-2026-10-14)

## v0.94.2 (2026-10-13)

- **transfer**: Make unload_after actually free disk-backed mapper weights

[Full changelog entry](CHANGELOG.md#v0942-2026-10-13)

## v0.94.1 (2026-10-12)

- **panel**: Reject cross-site requests, answer malformed input, stop orphaning the server

[Full changelog entry](CHANGELOG.md#v0941-2026-10-12)

## v0.94.0 (2026-10-10)

- **metal**: Fused rvq_unpack_decode kernel for the packed turboquant_rvq key cache

[Full changelog entry](CHANGELOG.md#v0940-2026-10-10)

## v0.93.0 (2026-10-09)

- **registry**: Add per-method maturity labels and docs badges (#782)

[Full changelog entry](CHANGELOG.md#v0930-2026-10-09)

## v0.92.9 (2026-10-08)

- **palu**: Roll back byte accounting on trim()

[Full changelog entry](CHANGELOG.md#v0929-2026-10-08)

## v0.92.8 (2026-10-08)

- **polar,qjl**: Report bytes actually held in memory_bytes() (#773)

[Full changelog entry](CHANGELOG.md#v0928-2026-10-08)

## v0.92.7 (2026-10-07)

- **comm_vq**: Remove dead commuting projection; correct docs (#756)
- **gear**: Charge fp16 bytes for unquantized values
- **gear**: Charge fp16 bytes for unquantized values (#771)
- **gear**: Charge fp16 for single-token key decode, which is stored exactly (#770)
- **gear**: Roll back byte counters and error stats on trim() (#769)
- **qjl,polar**: Reject multi-row append_key/append_value instead of corrupting (#772)
- **qjl**: Document noisy m=d default; repr uses live length
- **gear**: Update values-off test for fp16 byte charge

[Full changelog entry](CHANGELOG.md#v0927-2026-10-07)

## v0.92.6 (2026-10-07)

- **comm_vq**: Chunk encode() over rows so it no longer needs N*K*sub_dim fp32 (#754)
- **comm_vq**: Fit() input validation, max_samples-aware warning, bf16 input
- **comm_vq**: Fit() no longer crashes with fewer calibration vectors than codebook entries
- **comm_vq**: Fit() works (with a warning) when calibration vectors < 2**b (#755)
- **rvq**: Key norms no longer overflow fp16 (#747)
- **rvq**: Store key norms as bf16 so fp16 keys with ||k|| > 65504 stay finite
- **rvq**: Trim() rolls back byte accounting; from_state() sets keys=None (#748)
- **vecinfer**: Grow fused index buffers instead of capping at 8192 tokens (#757)
- **vecinfer**: Keep fused index buffers and accounting in step with trim() (#752)
- **vecinfer**: Nbytes counts every live buffer in fused stash mode (#753)
- **vecinfer**: Reject non-power-of-2 head_dim with a clear config error (#751)
- **vecinfer**: Warn when built without codebooks (random N(0,1) fallback) (#750)
- **rvq**: Fuse fp16 norm handling with mx.compile; test all key dtypes
- **comm_vq**: Describe it as product VQ; add stored_compression_ratio (#756)
- **rvq**: Mark fused RVQ attend kernel as a prototype; reject empty KV (#749)
- **deps**: Bump compression from 1.8.1 to 1.8.2 in /docs-site
- **deps**: Bump fsspec from 2026.4.0 to 2026.6.0 in /scripts
- **deps**: Bump multidict from 6.7.1 to 6.9.1 in /scripts
- **deps**: Bump proxy-addr from 2.0.7 to 2.0.8 in /docs-site
- **deps**: Bump shell-quote from 1.10.0 to 1.12.0 in /docs-site
- **deps**: Bump source-map-js from 1.2.1 to 1.2.2 in /docs-site

[Full changelog entry](CHANGELOG.md#v0926-2026-10-07)

## v0.92.5 (2026-10-06)

- **kivi**: Reject non-finite input in KIVIQuantizer.encode (#735)
- **kvquant**: Charge key level table once per fit, not every decode step (#732)
- **kvquant**: Don't fit key NUQ levels from a single token (#731)
- **kvquant**: Keep levels, sink and accounting state in step with trim() (#733)
- **skvq**: Make skvq_max_ctx opt-in so default config doesn't crash past 8192 tokens (#734)

[Full changelog entry](CHANGELOG.md#v0925-2026-10-06)

## v0.92.4 (2026-10-05)

- **a2ats**: Support Llama 3.x scaled RoPE in key de-rotation
- **metal**: One thread per sub-vector in vecinfer value encode+decode
- **deps**: Bump datasets from 5.0.0 to 5.0.1 in /scripts

[Full changelog entry](CHANGELOG.md#v0924-2026-10-05)

## v0.92.3 (2026-10-03)

- **amc**: Quantize MID/LOW tiers per token across kept channels (#626)
- **artifacts**: Store codebooks as fp32 so cold and warm stores encode identically (#659)
- **artifacts**: Unique temp files for NpyArtifactStore saves across processes (#634)
- **benchmarks**: Keep per-chip records, distinguish unmeasured memory, skip corrupt matches (#639)
- **benchmarks**: Perplexity runs through the KV cache; latency counts streamed tokens (#660)
- **cache**: Options= no longer flips snap_batched_scoring; explicit flat kwargs always win (#662)
- **cache**: Svdq/kitty/adakv/cachegen/xkv/kvtc/nestedkv return K/V in the input dtype (#622)
- **chunkkv**: Reject chunk_size > budget when n_sink=0 at init (#654)
- **cli**: Estimate-memory --model-config no longer overridden by flag defaults (#627)
- **cli**: Make profile --set reuse serve's parse_overrides (#637)
- **config**: Include KV-head count in WorkloadSpec.fp16_kv_bytes (#631)
- **handlers**: Make OutlierSplitHandler round-trip mx and np inputs (#636)
- **kvtc_dp**: Make dp_allocate_bits invariant under uniform variance scaling (#658)
- **landing**: Escape benchmark caption, source and chart labels before innerHTML (CodeQL js/xss-through-dom #11)
- **memory**: Report real buffer bytes in resident_bytes; zero len on reset (#647)
- **metal**: Clamp snapkv gather indices to the group's rows
- **metal**: Clamp vecinfer dequant codes to the codebook
- **metal**: H2o/keyformer eviction no longer uses index -1 with no candidate (#650)
- **metal**: Round RVQ residual to fp16 in fused quant+pack kernel
- **nsnquant**: Include n_samples and iters in the codebook cache key (#653)
- **planning**: Bound the memory budget by Metal's working-set limit (#630)
- **planning**: Read the token budget from the method table for retention (#648)
- **polar**: Clip level>=2 angles to [0, pi/2] instead of folding (#657)
- **prefix-cache**: NOT_TRIMMABLE notice no longer claims exact repeats are reused (#661)
- **profiling**: Count K+V and all heads in the fp16 compression baseline (#628)
- **profiling**: Stop counting each token once per layer in total_tokens (#629)
- **qfilters**: Metal eviction breaks ties toward high indices and returns raw scores (#649)
- **quantizers**: Derive RVQ default residual scale from MSE variance (#625)
- **rabitq**: Count per-key metadata in compression_ratio (#640)
- **recommend**: Model key-only ratios and streaming window in KV estimate (#638)
- **recommend**: Only recommend registered, servable methods (#632)
- **routing**: Charge the clamped shard count at CacheRoute admission (#646)
- **routing**: Decay RateEstimator by global time so it measures arrival rate (#645)
- **spectral**: Sample every KV head during calibration (#643)
- **spectral**: Validate cached rotations against the model before reuse (#644)
- **tests**: Skip model_kv_benchmark tests without matplotlib
- **ui**: Normalise static path with os.path containment check (CodeQL py/path-injection #14)
- **ui**: Use a monotonic cursor for panel log polling (#635)
- **vecinfer**: Metal key path averages smooth rows like the MLX twin (#651)
- **zipcache**: Default zipcache_bytes group_size to the state's (#641)
- Copyright year is 2026 (first commit is 2026)
- **evict**: H2O/Keyformer Metal path matches the MLX twin to 1 fp16 ULP, not bit-for-bit (#652)
- **tests**: Ruff-format two test files
- **cache**: Don't depend on CPython's exact empty-max() wording (#598)

[Full changelog entry](CHANGELOG.md#v0923-2026-10-03)

## v0.92.2 (2026-10-02)

- **metal**: Accumulate Q.K^T in fp32 in flash/rabitq prefill kernels (#624)

[Full changelog entry](CHANGELOG.md#v0922-2026-10-02)

## v0.92.1 (2026-10-01)

- **cache**: Roll back quantization frontier and stats on trim() (#623)

[Full changelog entry](CHANGELOG.md#v0921-2026-10-01)

## v0.92.0 (2026-10-01)

- Support native system prompts in servers
- Harden system prompt server integration
- **a2ats**: De-rotate incoming keys before quantization (#613)
- **a2ats**: Override trim() to rewind _next_position and byte counters (#614)
- **cache**: Adapt to mlx_lm 0.32's state/from_state contract change
- **cache**: Preserve input dtype instead of hardcoding fp16 storage (#622)
- **cache**: Reject unwired observers/bit_width_outlier in KVCacheFactory.create (#633)
- **gear**: Swap quantize_base axis branches — keys get per-channel quant (#615)
- **metal**: Guard D>256 and fix GQA head mapping in fused RVQ attend (#619)
- **planning**: Stop crediting phantom memory savings in the estimator (#620)
- **quantizers**: Reject codebook sizes that overflow uint8 indices (#621)
- **spectral**: Rescale per-block RMS to codebook std instead of abs-max (#617)
- **transfer**: Look up CrossModelMapper layers by target_layer id (#642)
- **transfer**: Map selected source-layer positions back to layer ids (#618)
- **vecinfer**: Handle memory-bound attention masks (#612)
- **vecinfer**: Repeat smooth factors per KV group for GQA queries (#616)
- Format system prompt server changes
- Restore ruff baseline after rebase
- **cache**: Cover post-eviction RoPE positions for issue 611

[Full changelog entry](CHANGELOG.md#v0920-2026-10-01)

## v0.91.24 (2026-09-30)

- **cache**: Defer prefill eviction in eight caches (#610)

[Full changelog entry](CHANGELOG.md#v09124-2026-09-30)

## v0.91.23 (2026-09-30)

- **eviction**: Stop re-rotating H2O/CurDKV survivors on eviction (#609)
- **deps**: Bump urllib3 from 2.7.0 to 2.8.0

[Full changelog entry](CHANGELOG.md#v09123-2026-09-30)

## v0.91.22 (2026-09-30)

- **rotation**: Drop m=20/28 from Hadamard gate to prevent silent data corruption
- Correct the fused decode-attend speedup claims against a production baseline
- **deps**: Bump brace-expansion from 1.1.18 to 1.1.21 in /docs-site
- **deps**: Bump fast-uri from 3.1.7 to 3.1.8 in /docs-site
- **deps**: Bump joi from 17.13.6 to 17.13.8 in /docs-site
- **deps-dev**: Bump undici from 7.29.0 to 7.30.0 in /docs-site

[Full changelog entry](CHANGELOG.md#v09122-2026-09-30)

## v0.91.21 (2026-09-30)

- **cache**: Defer SnapKV eviction for later prefill chunks so the mask matches
- **metal**: Shrink scalar_predecoded_attend's merge buffer so autotuned nsg fits
- **roofline**: Resolve scalar-quantize headroom question at larger N

[Full changelog entry](CHANGELOG.md#v09121-2026-09-30)

## v0.91.20 (2026-09-30)

- **ci**: Pin ruff to 0.16.7 across CI, pre-commit, and pyproject; reformat repo
- **scripts**: Drop tomllib from sync_release_badges.py, breaking 3.10 collection
- **tests**: Move CLI/recommender drift test out of the no-MLX tree

[Full changelog entry](CHANGELOG.md#v09120-2026-09-30)

## v0.91.19 (2026-09-30)

- **cache**: Skip GEAR's low-rank correction when it can't pay for itself at decode
- **cache**: Skip GEAR's SVD dispatch when the low-rank correction can't be profitable
- Add Sphinx API reference for Read the Docs
- Drop comment on the docs optional-dependency group
- Link the Read the Docs API reference from README
- Simplify wording of pyproject.toml comments

[Full changelog entry](CHANGELOG.md#v09119-2026-09-30)

## v0.91.18 (2026-09-29)

- **cache**: Batch AnchorKV's per-head prefill compression across B*H (#567)
- **cache**: Batch ChunkKV's per-head eviction/reuse dispatch across B*H
- **cache**: Batch CurDKV's per-head leverage-score eviction dispatch across B*H
- **cache**: Batch CurDKV's per-head leverage-score eviction dispatch across B*H (#565)
- **cache**: Batch GEAR's Pass 3 low-rank add + sparse-outlier scatter across B*H (#570)
- **cache**: Batch MiniCache's per-head SLERP merge/reconstruct across B*H
- **cache**: Batch NestedKV's per-head prefill scoring + decode append across B*H (#568)
- **cache**: Batch SVDq's and KVTC's per-head SVD basis fit across heads (#569)

[Full changelog entry](CHANGELOG.md#v09118-2026-09-29)

## v0.91.17 (2026-09-29)

- **cache**: Batch CaM's per-head eviction/merge dispatch across B*H

[Full changelog entry](CHANGELOG.md#v09117-2026-09-29)

## v0.91.16 (2026-09-29)

- **cache**: Batch MorphKV's per-head dispatch + recent-window loop across B*H
- **cache**: Batch PALU's per-head group projection/reconstruction across heads
- **cache**: Batch SVDq's per-head project/quantize/reconstruct across heads

[Full changelog entry](CHANGELOG.md#v09116-2026-09-29)

## v0.91.15 (2026-09-28)

- **cache**: Batch AgeTiered's per-group requantization across B*H
- **cache**: Batch Keyformer's per-head eviction dispatch across B*H
- **cache**: Batch KVzip's per-head eviction dispatch across B*H
- **cache**: Batch SqueezeAttention's per-head eviction dispatch across B*H

[Full changelog entry](CHANGELOG.md#v09115-2026-09-28)

## v0.91.14 (2026-09-28)

- **cache**: Batch AMC's per-token saliency, tiering, and compression across B*H

[Full changelog entry](CHANGELOG.md#v09114-2026-09-28)

## v0.91.13 (2026-09-28)

- **cache**: Batch CacheGen's per-head quant/dequant/entropy accounting across B*H
- **cache**: Batch Kitty's per-head channel ranking + mixed-precision quant across B*H

[Full changelog entry](CHANGELOG.md#v09113-2026-09-28)

## v0.91.12 (2026-09-28)

- **cache**: Default SnapKV to batched near-tie-verified attention scoring

[Full changelog entry](CHANGELOG.md#v09112-2026-09-28)

## v0.91.11 (2026-09-28)

- **netlify**: Stop building preview on every PR regardless of path
- Clarify citation is appreciated (not license-required) + authorship policy
- Research-friendly citation clarity + contributor authorship policy
- Tighten MIT attribution wording per review, align GOVERNANCE/CONTRIBUTORS

[Full changelog entry](CHANGELOG.md#v09111-2026-09-28)

## v0.91.10 (2026-09-28)

- **cache**: Batch PyramidKV attention scoring and output stacking across B*H
- **pyramidkv**: Add bh=256..1024 benchmark points
- **pyramidkv**: Expand batched-scoring benchmark to full H sweep
- **readme**: Add Citation section with BibTeX entry
- **readme**: Fix citation year to 2026

[Full changelog entry](CHANGELOG.md#v09110-2026-09-28)

## v0.91.9 (2026-09-27)

- **cache**: #7 batch L2NormKVCache update across B*H

[Full changelog entry](CHANGELOG.md#v0919-2026-09-27)

## v0.91.8 (2026-09-26)

- **cache**: #6 batch RocketKVKVCache decode-step paged-summary updates

[Full changelog entry](CHANGELOG.md#v0918-2026-09-26)

## v0.91.7 (2026-09-26)

- **cache**: #5 batch XKVCache project/quantize/reconstruct across B*H
- **netlify**: Skip build unless landing/ or docs-site/ changed
- **deps**: Bump image-size from 2.0.2 to 2.0.4 in /docs-site

[Full changelog entry](CHANGELOG.md#v0917-2026-09-26)

## v0.91.6 (2026-09-25)

- **cache**: #1 replace ZipCache saliency_mask .tolist() sync with array scatter
- **cache**: #2 vectorize ZipCache compress row gather via fancy indexing
- **cache**: #3 vectorize ZipCache reconstruct scatter via fancy indexing
- **cache**: #4 batch ZipCache compress/reconstruct across B*H
- **cache**: Vectorize ZipCache saliency routing and batch B*H compress/reconstruct
- Untrack paper/ (keep locally, ignore going forward)

[Full changelog entry](CHANGELOG.md#v0916-2026-09-25)

## v0.91.5 (2026-09-24)

- **cache**: Batch RocketKV stage-1 SnapKV eviction across B*H
- **cache**: Coalesce NSNQuant chunk flushes into one write per tensor
- **cache**: Run NSNQuant VQ nearest-centroid search as one flat GEMM

[Full changelog entry](CHANGELOG.md#v0915-2026-09-24)

## v0.91.4 (2026-09-24)

- **cache**: Batch XQuant anchor/reuse quantization across B*H

[Full changelog entry](CHANGELOG.md#v0914-2026-09-24)

## v0.91.3 (2026-09-24)

- **cache**: Cut redundant numpy round-trip + dtype casts in CurDKV hot path
- **cache**: Reuse precomputed base dequant in GEAR's per-head reconstruct
- **cache**: Vectorize ChunkKV chunk-score pooling, cut redundant dtype casts
- Fix README badge/link issues and a broken benchmark CLI example
- **landing**: Update Plausible analytics site ID

[Full changelog entry](CHANGELOG.md#v0913-2026-09-24)

## v0.91.2 (2026-09-22)

- Bound RateEstimator memory growth via optional max_owners cap
- Eliminate self-recursive make_cache probe in KVCacheBuilder.for_model
- Eliminate serve.py cold-start recursive cache rebuild (#506)
- Untrack .bench_tmp/ scratch output and fix gitignore glob
- Batch AdaKV's B×H loop and gate per-step recomputation (#504)
- Batch GEAR's SVD and base group-quant across B×H (#504)
- Batch KVQuant's B×H loop and remove per-Lloyd-Max-iteration eval (#504)
- Correct M4 bandwidth table entry, warm up measure_bandwidth_gbps (#509)
- Fix PoolBackedKVCache default growth step + superlinear free_all (#510)
- Memoize TurboQuantRVQ's codebook construction (#508)
- Register ahead-of-time warmer for turboquant_rvq's fused Metal kernel (#507)
- Add local demo video to README
- Add terse per-version RELEASE_NOTES.md generated from CHANGELOG.md
- Backfill docstrings in cachegen_cache.py, adakv_cache.py, gear_cache.py
- Backfill docstrings in coordinator files (chunkkv, xkv, squeeze, minicache, xquant)
- Backfill docstrings in kivi_cache.py, tova_cache.py, snapkv_cache.py
- Backfill docstrings in kvquant_cache.py, a2ats_cache.py
- Backfill docstrings in kvtc_cache.py
- Backfill docstrings in minicache_cache.py, vecinfer_cache.py
- Backfill docstrings in palu_cache.py
- Backfill docstrings in registry.py, nsnquant_cache.py, svdq_cache.py
- Backfill docstrings in turboquant_rvq_cache.py, xkv_cache.py
- Backfill docstrings in xquant_cache.py, rocketkv_cache.py, kitty_cache.py
- Backfill docstrings in zipcache_cache.py, skvq_cache.py
- Backfill docstrings on benchmarks/*.py (#483)
- Backfill docstrings on cache/*.py accounting properties
- Backfill docstrings on cache/*.py accounting properties (#482)
- Backfill NpyArtifactStore docstrings (#481)
- Backfill remaining docstrings (profiling, memory, codebooks, planning, cli, quantizers, handlers) (#484)
- Label AutoOptimizer/CacheRoutePlanner as preview APIs
- Replace local demo video with YouTube embed link
- Use a clickable thumbnail for the local demo video
- Add scoped ruff D-rule check for CLI/UI/artifact-store docstrings
- Add end-to-end contract tests for Quantizer/KVCache/ArtifactStore
- Add missing Metal skip guard to test_pyramidkv_evict.py

[Full changelog entry](CHANGELOG.md#v0912-2026-09-22)

## v0.91.1 (2026-09-21)

- **deps**: Split dev extra to exclude release tooling
- Add typing status section to CONTRIBUTING.md
- **copyright-watch**: Guard against a missing RESEND_API_KEY secret

[Full changelog entry](CHANGELOG.md#v0911-2026-09-21)

## v0.91.0 (2026-09-21)

- **planning**: Implement automatic KV cache strategy selection (RFC #469)
- **test**: Make hardware detection test resilient to paravirtual CI environment
- Add comprehensive docstring documentation for automatic strategy selection
- **readme**: Add total PyPI downloads badge
- **lint**: Apply ruff formatting to documentation docstrings

[Full changelog entry](CHANGELOG.md#v0910-2026-09-21)

## v0.90.8 (2026-09-20)

- **cache**: Don't drop window_size bound at N==1 in eviction mask
- **a2ats**: Skip redundant codebook float32 re-cast in decode hot path
- **adakv**: Skip redundant mx.eval() in per-token norm accumulator update
- **age-tiered**: Stop recomputing tier assignment twice per decode step
- **amc**: Hoist per-tier (rank, bits) config lookup out of the per-token loop
- **anchorkv**: Build ResidualCodec once instead of once per head at prefill

[Full changelog entry](CHANGELOG.md#v0908-2026-09-20)

## v0.90.7 (2026-09-20)

- **block-pool**: Maintain fragmentation count incrementally instead of O(n_blocks) rescan
- **quantizers**: Cache RoPE inv_freq in CommVQ instead of rebuilding per decode

[Full changelog entry](CHANGELOG.md#v0907-2026-09-20)

## v0.90.6 (2026-09-20)

- **quantized-linear**: Cache dequantized weight instead of rebuilding every forward call

[Full changelog entry](CHANGELOG.md#v0906-2026-09-20)

## v0.90.5 (2026-09-20)

- **spectral-quant**: Keep encode/decode/estimate_inner_product on-device

[Full changelog entry](CHANGELOG.md#v0905-2026-09-20)

## v0.90.4 (2026-09-20)

- **scalar-attend**: Cache tiny param buffers, clarify qjl_encode dot loop
- **scalar-attend**: Extend nsg autotune to batched + predecoded kernels

[Full changelog entry](CHANGELOG.md#v0904-2026-09-20)

## v0.90.3 (2026-09-20)

- **codebooks**: Use mx.searchsorted in ScalarCodebook.quantize, drop per-call import
- **dsa**: Vectorize 1/2-bit pack/unpack loops, drop heap copy in top_k

[Full changelog entry](CHANGELOG.md#v0903-2026-09-20)

## v0.90.2 (2026-09-20)

- **allocators**: Vectorize DP inner loop and k-means distance; fix quadratic concat
- **artifacts**: Move mlx imports to module level, fix temp file collisions
- **outlier**: Replace per-token heap top-k with vectorized argpartition
- **preconditioners**: Float32 accumulation and cache S in QJL/Hadamard
- **routing**: Drop RateEstimator's dead per-request history tracking
- **transfer**: Batch per-head ridge solves in cross-model KV mapper fit
- **ui**: Avoid full-buffer copies on the panel's 1s poll loop

[Full changelog entry](CHANGELOG.md#v0902-2026-09-20)

## v0.90.1 (2026-09-20)

- **profiling**: Remove per-token memory reads and batch mx.eval in KV cache profilers

[Full changelog entry](CHANGELOG.md#v0901-2026-09-20)

## v0.90.0 (2026-09-19)

- **testing**: Add pytest-cov with a measured 80% floor
- **testing**: Add pytest-cov with a measured 80% floor (#437)
- Document the coverage gate in CI_AND_TESTING.md
- Gate coverage on the MLX lane's 3.12 leg only

[Full changelog entry](CHANGELOG.md#v0900-2026-09-19)

## v0.89.0 (2026-09-18)

- **typing**: Add a per-module mypy strictness ladder
- **typing**: Add a per-module mypy strictness ladder (#438)
- **benchmark_scripts**: Hoist gemma4's mid-file imports instead of ignoring E402
- **cache**: Add strict=True to svdq's per-head zip()
- **cache**: Drop unused nestedkv_score import
- **packaging**: Exclude tests from the wheel, keep them in the sdist (#434)
- Correct stale 3.11 Python-floor references left by #432
- Correct stale 3.11 Python-floor references left by #432 (#439)
- **cache**: Backfill docstrings on CLI entry point, panel UI, and artifact store (#424)
- Make ruff check blocking for the shipped package
- Make ruff check blocking for the shipped package (#436)
- **quantizers**: Dedupe eviction-quantizer scaffolding into shared helper
- Pin documented Python floor to requires-python so #439 cannot recur
- Pin the mypy ladder's two module lists together
- Lower Python floor to 3.10, matching mlx's own requirement
- **deps**: Bump anyio from 4.13.0 to 4.14.2
- **deps**: Bump anyio from 4.13.0 to 4.14.2 in /scripts

[Full changelog entry](CHANGELOG.md#v0890-2026-09-18)

## v0.88.1 (2026-09-18)

- **cache**: Stop AgeTieredKVCache from re-quantizing settled tokens every step (#397)

[Full changelog entry](CHANGELOG.md#v0881-2026-09-18)

## v0.88.0 (2026-09-18)

- **bench**: Make prompt_len/nsg CLI-configurable in scalar_attend benchmark

[Full changelog entry](CHANGELOG.md#v0880-2026-09-18)

## v0.87.0 (2026-09-18)

- **cache**: Add per-method KVCacheConfig.options dataclasses (#420)

[Full changelog entry](CHANGELOG.md#v0870-2026-09-18)

## v0.86.3 (2026-09-18)

- **ci**: Run tests/non_metal/ as a whole, not test_mac_recommender.py by name
- **lint**: Clear F821/F841 ruff violations; wire ruff-check + mypy into CI
- **cache**: Extract _resolve_head_dim helper, dedupe 8 copies

[Full changelog entry](CHANGELOG.md#v0863-2026-09-18)

## v0.86.2 (2026-09-17)

- **metal**: Align rabitq_attend/streaming_prefill kernel names with source stems
- **metal**: Move streaming-prefill architecture note into docs/
- **cache**: Dispatch KVCacheFactory.create() via a registry table
- **metal**: Extract shared kernel-source-loading + caching helpers
- **quantizers**: Route zipcache channel_quant/dequant through shared group-quant helper

[Full changelog entry](CHANGELOG.md#v0862-2026-09-17)

## v0.86.1 (2026-09-17)

- **cache**: Raise QuantizerConfigError instead of bare ValueError for config validation
- **core**: Re-export BlockPoolExhaustedError and OwnerAlreadyActiveError
- **metal**: Key crosskv_rope's kernel cache on the real dtype, not a collapsed label
- **metal**: Round comm_vq grid to threadgroup multiple; remove invalid template_names kwarg
- **quantizers**: Replace CompositeQuantizer's NumPy round-trip with on-device MLX scatter
- **cache**: Extract shared reader-counting helper for xquant/minicache

[Full changelog entry](CHANGELOG.md#v0861-2026-09-17)

## v0.86.0 (2026-09-17)

- **cache**: Warn/raise on low QFilters retention before output degrades
- **blog**: Honest KIVI Metal kernel benchmark on Qwen3-8B
- **blog**: Honest QFilters benchmark on Qwen3-8B
- **blog**: Honest TurboQuantRVQ benchmark on Qwen3-8B
- **blog**: Honest VecInfer benchmark on Qwen3-8B
- **blog**: QFilters budget sweep finds a coherence cliff on Qwen3-8B
- **blog**: QFilters real-calibration follow-up on Qwen3-8B

[Full changelog entry](CHANGELOG.md#v0860-2026-09-17)

## v0.85.0 (2026-09-17)

- Declare and test Python 3.13/3.14 support

[Full changelog entry](CHANGELOG.md#v0850-2026-09-17)

## v0.84.1 (2026-09-17)

- **ci**: Honor GitHub's actual rate-limit cooldown in copyright-watch

[Full changelog entry](CHANGELOG.md#v0841-2026-09-17)

## v0.84.0 (2026-09-17)

- **ci**: Auto-generate copyright-watch queries from all 43 cache methods
- **ci**: Copyright-watch false positives and silent query failures
- Add throwaway macos runner Metal availability probe (issue #395)
- Formalize metal pytest marker + run MLX suite on every PR (issue #395)

[Full changelog entry](CHANGELOG.md#v0840-2026-09-17)

## v0.83.23 (2026-09-16)

- **cache**: Eviction caches no longer corrupt prefill/decode attention via mask="causal" (issue #370)
- **cache**: Skvq trim() silently corrupts flush-frontier state (issue #26)
- **cli**: Sync recommend argparse choices with mac_recommender.py (issue #391)
- **cache**: Ruff-format snapkv mask fix from #392

[Full changelog entry](CHANGELOG.md#v08323-2026-09-16)

## v0.83.22 (2026-09-16)

- **cache**: SlidingWindowKVCache now actually evicts (issue #274)

[Full changelog entry](CHANGELOG.md#v08322-2026-09-16)

## v0.83.21 (2026-09-16)

- **cache**: Raise xquant_residual_bits default from 0 to 4 (issue #380)
- Drop duplicate author entry and stale GitPython pin comment

[Full changelog entry](CHANGELOG.md#v08321-2026-09-16)

## v0.83.20 (2026-09-15)

- **cache**: Guard A2ATSKVCache.merge() against silent batching substitution

[Full changelog entry](CHANGELOG.md#v08320-2026-09-15)

## v0.83.19 (2026-09-15)

- **cache**: Guard skvq against silent merge() substitution (issue #26)
- **cache**: Warn about xquant_residual_bits=0's unsafe default in field help (issue #35)

[Full changelog entry](CHANGELOG.md#v08319-2026-09-15)

## v0.83.18 (2026-09-15)

- **cache**: Guard skvq against silent merge() substitution (issue #26)

[Full changelog entry](CHANGELOG.md#v08318-2026-09-15)

## v0.83.17 (2026-09-15)

- **cache**: Zipcache merge() guard silently substituted plain fp16 cache (issue #36)

[Full changelog entry](CHANGELOG.md#v08317-2026-09-15)

## v0.83.16 (2026-09-15)

- **cache**: Xquant merge() guard silently severed cross-layer basis sharing (issue #35)

[Full changelog entry](CHANGELOG.md#v08316-2026-09-15)

## v0.83.15 (2026-09-15)

- **cache**: Turboquant_rvq merge() guard silently disabled compression on every request (issue #32)
- **cache**: Vecinfer merge() guard silently disabled VQ compression (issue #33)
- **cache**: Xkv merge() guard silently severed cross-layer basis sharing (issue #34)

[Full changelog entry](CHANGELOG.md#v08315-2026-09-15)

## v0.83.14 (2026-09-15)

- **cache**: Tova merge() batching guard (issue #31)

[Full changelog entry](CHANGELOG.md#v08314-2026-09-15)

## v0.83.13 (2026-09-15)

- **cache**: Svdq per-head SVD basis, merge() guard, --set array parsing (issue #30)

[Full changelog entry](CHANGELOG.md#v08313-2026-09-15)

## v0.83.12 (2026-09-15)

- **cache**: Streaming_llm merge() batching guard and tokens_kept telemetry gap (issue #29)

[Full changelog entry](CHANGELOG.md#v08312-2026-09-15)

## v0.83.11 (2026-09-15)

- **cache**: Squeeze silent merge() substitution + squeeze_resolved_budget field leak (issue #28)

[Full changelog entry](CHANGELOG.md#v08311-2026-09-15)

## v0.83.10 (2026-09-15)

- **cache**: Snapkv silent merge() substitution + trim() corruption (issue #27)

[Full changelog entry](CHANGELOG.md#v08310-2026-09-15)

## v0.83.9 (2026-09-14)

- **cache**: Guard palu against silent merge() substitution; fix field_schema (issue #23)
- **cache**: Guard pyramidkv against silent merge() substitution; curate field_schema (issue #24)
- **cache**: Guard qfilters against silent merge() substitution (issue #25)
- **cache**: Pyramidkv silent merge() substitution + field_schema leak (issue #24)
- **cache**: Qfilters silent merge() substitution (issue #25)

[Full changelog entry](CHANGELOG.md#v0839-2026-09-14)

## v0.83.8 (2026-09-14)

- **cache**: Guard palu against silent merge() substitution; fix field_schema (issue #23)
- **cache**: Nestedkv's zero-padded ragged heads corrupt attention; also fix batching (issue #21)
- **cache**: NSNQuantKVCache is silently unbatchable-unsafe (issue #22)

[Full changelog entry](CHANGELOG.md#v0838-2026-09-14)

## v0.83.7 (2026-09-14)

- **cache**: Kvtc is invisible to /v1/kv/stats and loses compression under batched serving (issue #17)
- **cache**: Kvzip loses all eviction under batched serving (issue #18)
- **cache**: Minicache loses cross-layer merging under batched serving (issue #19)
- **cache**: Morphkv loses all eviction under batched serving (issue #20)

[Full changelog entry](CHANGELOG.md#v0837-2026-09-14)

## v0.83.6 (2026-09-14)

- **cache**: Kvquant loses n_sink config and its quantization under batched serving

[Full changelog entry](CHANGELOG.md#v0836-2026-09-14)

## v0.83.5 (2026-09-14)

- **cache**: Stop knorm from silently losing eviction under batched serving

[Full changelog entry](CHANGELOG.md#v0835-2026-09-14)

## v0.83.4 (2026-09-14)

- **registry**: Add missing n_sink_tokens to kivi_sink's config fields

[Full changelog entry](CHANGELOG.md#v0834-2026-09-14)

## v0.83.3 (2026-09-13)

- **registry**: Expose real config fields for methods missing from _CONFIG_FIELDS

[Full changelog entry](CHANGELOG.md#v0833-2026-09-13)

## v0.83.2 (2026-09-13)

- **landing**: Scope playground footer-hide rule to the playground page only
- **readme**: Use real Loom thumbnail URL from oEmbed
- **registry**: Update stale adakv paper-deviation caveat
- Note PEP 561 py.typed support in intro overview
- Sync getting-started pages and changelog with current source
- **algorithms**: Fix leftover KVCacheBuilder.build() call in spectral.md
- **algorithms**: Fix standalone-method examples and stale API calls
- **api**: Fix exceptions-api.md and memory-api.md against source
- **api**: Rewrite fabricated allocators/cache/core/spectral/metal API pages
- **control-panel**: Correct Optional-field count from 25 to 20
- **control-panel**: Document --set overrides and optional-field blanking
- **metal-kernels**: Add missing PyramidKV and TOVA fused-evict kernels
- **mlx-lm-integration**: Fix nonexistent bits/value_bits fields and API calls
- **readme**: Add demo video thumbnail linking to Loom recording
- **readme**: Add Star History chart
- **deps**: Move requirements.txt out of repo root

[Full changelog entry](CHANGELOG.md#v0832-2026-09-13)

## v0.83.1 (2026-09-12)

- **landing**: Use kivi 2-bit in quickstart example, not turboquant_rvq 1-bit
- **deps**: Bump urllib3 from 2.6.3 to 2.7.0

[Full changelog entry](CHANGELOG.md#v0831-2026-09-12)

## v0.83.0 (2026-09-12)

- **packaging**: Add PEP 561 py.typed marker
- Resolve remaining ruff violations flagged under current select
- **allocators**: Narrow Optional next/prev choice in ratequant rebalance
- **cache**: Fix chunkkv/composite/sliding-window type errors
- **cache**: Recognize PEP 604 `X | None` as Optional in describe_field
- **cache**: Type KVCacheFactory.create()'s dual cache hierarchy
- **dsa**: Make MaxHeap generic over its value type
- **metal**: Reword comment mypy misparses as a type comment
- **quantizers**: Fix rabitq.py encode() override and dead-code errors
- **quantizers**: Type CodebookFactory/PreconditionerFactory call sites
- **spectral**: Type CodebookFactory.create() calls and EncodedVector guards
- **tools**: Annotate mac_recommender's knobs dict as dict[str, Any]
- Add module docstrings for artifacts/cache/codebooks/core (PEP 257)
- Add module docstrings for core/dsa/handlers (PEP 257)
- Add module docstrings for math/memory/observers/outlier/preconditioners (PEP 257)
- Add module docstrings for quantizers/spectral/transforms/weight (PEP 257)
- **lint**: Record the rejected-rule-group and E501 audit trail
- Apply ruff format and autofix repo-wide baseline
- Enable ruff C4 (flake8-comprehensions) and fix its 66 violations
- Enable ruff PTH (flake8-use-pathlib) and fix its 13 violations
- Enable ruff RET (flake8-return) and fix its 14 violations
- Enable ruff SIM (flake8-simplify) and fix its 27 violations
- Standardize `from __future__ import annotations` across the package
- **deps**: Replace requirements.local.txt with a full venv freeze
- **deps**: Bump aiohttp from 3.14.1 to 3.14.3
- **deps**: Bump pillow from 12.2.0 to 12.3.0

[Full changelog entry](CHANGELOG.md#v0830-2026-09-12)

## v0.82.2 (2026-09-12)

- **cache**: Wire VecInfer fused_sdpa to actually reduce live memory

[Full changelog entry](CHANGELOG.md#v0822-2026-09-12)

## v0.82.1 (2026-09-11)

- **cache**: Warn instead of silently swallowing make_cache() failures

[Full changelog entry](CHANGELOG.md#v0821-2026-09-11)

## v0.82.0 (2026-09-11)

- **playground**: Add M5 to Apple Silicon chip selector
- **cli**: Add missing Dict import in serve.py type hints
- **cli**: Warn when --set targets a field irrelevant to the chosen method
- **landing**: Correct algorithm count from 33 to 43
- **landing**: Improve light-mode text contrast in several sections
- **playground**: Fix Compression Lab light theme leaking dark surfaces
- **playground**: Fix light theme leaking dark surfaces on recommendation card
- **playground**: Fix Metal Benchmarks loading errors and light theme
- **playground**: Fix remaining light-mode contrast issues
- **h2o**: Vectorize per-eviction row drop instead of Python index list
- **readme**: Replace Netlify domain with veloxquant.dev
- **landing**: Bump cache-busting query strings for styles.css/playground.js

[Full changelog entry](CHANGELOG.md#v0820-2026-09-11)

## v0.81.2 (2026-09-10)

- **snapkv**: Store storage dtype as name to fix deepcopy crash
- Add Node.js SDK developer blog
- **blog**: Polish Node.js SDK blog title and copy

[Full changelog entry](CHANGELOG.md#v0812-2026-09-10)

## v0.81.1 (2026-09-09)

- **landing**: Remove internal repo paths from visitor-facing copy
- Link npm package for Node.js users
- Make architecture guide reader friendly
- **deps**: Bump @swc/html from 1.15.40 to 1.16.2 in /docs-site
- **deps**: Bump colord from 2.9.3 to 2.10.0 in /docs-site
- **deps**: Bump js-yaml from 3.15.1 to 3.15.2 in /docs-site
- **deps**: Bump svgo from 3.3.4 to 3.3.5 in /docs-site

[Full changelog entry](CHANGELOG.md#v0811-2026-09-09)

## v0.81.0 (2026-09-09)

- Add MLX Metal worker protocol
- Add veloxquant_mlx/cli/worker.py
- Add veloxquant_mlx/tests/metal/test_worker_kernel_parity.py
- Expose worker command
- Add end-to-end architecture guide
- Fix architecture preview links
- Link architecture guide in sidebar

[Full changelog entry](CHANGELOG.md#v0810-2026-09-09)

## v0.80.1 (2026-09-08)

- **cache**: Add fused Metal kernels for TOVA eviction
- **cache**: Batch H2O eviction across heads, fix TOVA offset test, correct KIVI memory docs
- **cache**: Deferred-lineage and virtual-V routes for TOVA multi-token eviction
- **kernels**: Correct stale GQA head-packing finding, add eviction/quant benchmarks
- **kernels**: Correct stale GQA head-packing finding, add eviction/quant benchmarks to landing
- Fix ruff format on kv_kernel_gqa_packing_recheck.py
- Remove cache bookkeeping audit report from repo

[Full changelog entry](CHANGELOG.md#v0801-2026-09-08)

## v0.80.0 (2026-09-08)

- **landing**: Add VeloxQuant Studio waitlist modal
- **panel**: Add Hugging Face Hub search to model picker

[Full changelog entry](CHANGELOG.md#v0800-2026-09-08)

## v0.79.1 (2026-09-08)

- **panel**: Surface method-discovery failures and validate serve options

[Full changelog entry](CHANGELOG.md#v0791-2026-09-08)

## v0.79.0 (2026-09-07)

- **landing**: Add X, LinkedIn, and Discord social links to footer
- **landing**: Bump styles.css cache-busting version for social-link styles

[Full changelog entry](CHANGELOG.md#v0790-2026-09-07)

## v0.78.0 (2026-09-07)

- **landing**: Add Product Hunt badge to the hero
- **landing**: Add Swift SDK ecosystem card, fix nav CSS scoping
- **landing**: Promote Kotlin package to a live JitPack link, redesign ecosystem banner
- **landing**: Promote macOS app to a full-width featured banner
- **playground**: Search real Hugging Face models for the memory calculator
- **landing**: Bump asset cache-busting versions for the model search release
- **readme**: Add Ecosystem section linking the sibling SDKs
- **readme**: Drop VeloxQuant Studio from the Ecosystem section
- **readme**: Simplify — 557 -> 364 lines
- **readme**: Surface the website with a badge and a named link row
- Apply ruff format to base.py and test_scalar_attend.py
- **landing**: Add intent-search keywords and WebSite schema, additive only
- **seo**: Add PyPI keywords/classifiers and docs-site page metadata, additive only

[Full changelog entry](CHANGELOG.md#v0780-2026-09-07)

## v0.77.1 (2026-09-06)

- **cache**: Preserve native cache types on hybrid-attention models
- **readme**: Add visitor counter badge

[Full changelog entry](CHANGELOG.md#v0771-2026-09-06)

## v0.77.0 (2026-09-05)

- **landing**: Add interactive Studio showcase and kernel roofline benchmarks
- **landing**: Improve hero text contrast against background
- **landing**: Unify footer across pages, fix privacy.html SEO gaps, correct method count
- **metal**: Autotune nsg in scalar_fused_decode_attend (1.2-4.2x)
- **landing**: Refresh hero, nav, and add methods/why-it-matters sections
- **landing**: Unify pill nav across all pages, restyle playground/benchmarks

[Full changelog entry](CHANGELOG.md#v0770-2026-09-05)

## v0.76.0 (2026-09-05)

- **metal**: Cross-layer batched decode-attend kernel + real-model validation (#307 pt.1)
- **blog**: Add linked results-focused companion post for cross-layer batching
- Fix lint (E741, B023, UP045, F401) and apply ruff format

[Full changelog entry](CHANGELOG.md#v0760-2026-09-05)

## v0.75.1 (2026-09-04)

- **landing**: Fix CLS from announcement banner, lazy-load Zendesk, minify at build

[Full changelog entry](CHANGELOG.md#v0751-2026-09-04)

## v0.75.0 (2026-09-03)

- **cache**: Verify, tune, and extend MLX prefix-cache reuse
- Apply ruff format

[Full changelog entry](CHANGELOG.md#v0750-2026-09-03)

## v0.74.0 (2026-09-03)

- **landing**: Add Zendesk web widget for support chat
- **metal**: Add GQA head-packing to scalar_fused_decode_attend
- **metal**: GQA head-packing + SIMD-shuffle spike for scalar_fused_decode_attend (#307, #308)
- **metal**: Investigate SIMD-shuffle sharing for GQA decode (issue #308)
- **kernels**: Explain why no real-model benchmark was run for #307/#308
- **ci**: Stop landing/docs-only pushes from bumping the package version

[Full changelog entry](CHANGELOG.md#v0740-2026-09-03)

## v0.73.0 (2026-09-03)

- **landing**: Add privacy policy page, update Studio link to v0.1.1
- **landing**: Add privacy policy, update Studio download to v0.1.1
- **landing**: Don't name third-party vendors in privacy policy
- **landing**: Unlink privacy.html from site navigation
- **deps**: Bump fast-uri from 3.1.5 to 3.1.7 in /docs-site

[Full changelog entry](CHANGELOG.md#v0730-2026-09-03)

## v0.72.0 (2026-09-02)

- **landing**: Add npm/Go/Rust SDK links to install, footer, and nav
- **landing**: Add SDK keywords to meta/JSON-LD for search visibility
- **landing**: Bump styles.css cache-busting version

[Full changelog entry](CHANGELOG.md#v0720-2026-09-02)

## v0.71.1 (2026-09-02)

- **landing**: Bump styles.css cache-busting version
- **landing**: Cache-bust main.js/calc.js/playground.js

[Full changelog entry](CHANGELOG.md#v0711-2026-09-02)

## v0.71.0 (2026-09-02)

- **landing**: Add dismissible Studio release announcement banner
- **landing**: Replace Studio waitlist with direct download link
- Document `veloxquant auto-config` CLI (issue #253, PR #295)

[Full changelog entry](CHANGELOG.md#v0710-2026-09-02)

## v0.70.0 (2026-09-02)

- Add `veloxquant auto-config` CLI for select_kv_cache_config()
- **kernels**: Roofline analysis of KV-cache quantize/dequantize kernels (issue #259)
- Fix ruff-format drift on master

[Full changelog entry](CHANGELOG.md#v0700-2026-09-02)

## v0.69.1 (2026-09-02)

- **cache**: Investigate zero-copy KV-cache access (issue #255)
- **deps**: Bump browserslist from 4.28.2 to 4.28.8 in /docs-site
- **deps**: Bump postcss-selector-parser in /docs-site
- **deps**: Bump transformers from 5.7.0 to 5.10.1

[Full changelog entry](CHANGELOG.md#v0691-2026-09-02)

## v0.69.0 (2026-09-01)

- **cache**: Add AgeTieredKV (issue #256) — investigates position/age-gated multi-tier KV precision

[Full changelog entry](CHANGELOG.md#v0690-2026-09-01)

## v0.68.0 (2026-09-01)

- **profiling**: Add MLXCacheProfiler + `veloxquant profile` CLI

[Full changelog entry](CHANGELOG.md#v0680-2026-09-01)

## v0.67.3 (2026-09-01)

- **landing**: Cache-bust styles.css to unstick stale immutable cache
- Fix stale algorithm counts on intro/overview, add robots.txt

[Full changelog entry](CHANGELOG.md#v0673-2026-09-01)

## v0.67.2 (2026-09-01)

- **panel**: Make Copy buttons work reliably in control panel

[Full changelog entry](CHANGELOG.md#v0672-2026-09-01)

## v0.67.1 (2026-08-31)

- **docs-site**: Disable Algolia contextualSearch, index has no facets
- Add manual Algolia indexing script
- Document 8 missing Metal kernel modules
- Rename Algolia env vars to clearer ALGOLIA_* names
- Apply ruff format to metal-kernels.md code blocks

[Full changelog entry](CHANGELOG.md#v0671-2026-08-31)

## v0.67.0 (2026-08-30)

- Causal prefill attention + from-scratch flash kernel investigation
- Use MDX-safe truncate marker in prefill-roofline blog post
- Measurement-driven tuning pass on flash_prefill_attend
- Apply ruff format to CacheRoute files (pre-existing, unrelated to #277)
- Fix ruff-format violation in test_flash_prefill.py

[Full changelog entry](CHANGELOG.md#v0670-2026-08-30)

## v0.66.0 (2026-08-30)

- CacheRoute rate-aware session admission and shard placement (#278)

[Full changelog entry](CHANGELOG.md#v0660-2026-08-30)

## v0.65.0 (2026-08-28)

- Add KV-cache workload replay benchmark
- Add KV-cache workload replay benchmark (#258)
- Correct sliding-window test assumption after finding real eviction bug

[Full changelog entry](CHANGELOG.md#v0650-2026-08-28)

## v0.64.0 (2026-08-28)

- Add hardware-aware automatic KV-cache configuration
- Hardware-aware automatic KV quantization configuration
- Satisfy ruff-format on embedded code blocks in auto-config guide

[Full changelog entry](CHANGELOG.md#v0640-2026-08-28)

## v0.63.0 (2026-08-28)

- Add KV-cache kernel and memory profiler
- Satisfy ruff-format check on embedded code block
- Satisfy ruff-format on pre-existing blog post
- Add blog post documenting the fused RVQ quantize+pack kernel
- Add docs-site pages for KVCacheProfiler
- Make profiling guide lead with payoff and quickstart
- Publish KIVI multi-model benchmark results and validation scripts

[Full changelog entry](CHANGELOG.md#v0630-2026-08-28)

## v0.62.2 (2026-08-28)

- Fuse RVQ quantize and bit-pack into a single Metal kernel

[Full changelog entry](CHANGELOG.md#v0622-2026-08-28)

## v0.62.1 (2026-08-28)

- Warm KIVI Metal kernels at cache-build time (#250)

[Full changelog entry](CHANGELOG.md#v0621-2026-08-28)

## v0.62.0 (2026-08-27)

- Harden block pool allocator (exhaustion, concurrency, defrag)

[Full changelog entry](CHANGELOG.md#v0620-2026-08-27)

## v0.61.0 (2026-08-27)

- Add sitemap/robots.txt and fix missing meta tags for SEO

[Full changelog entry](CHANGELOG.md#v0610-2026-08-27)

## v0.60.0 (2026-08-27)

- Drive real mlx_lm.generate() traffic through the block pool allocator

[Full changelog entry](CHANGELOG.md#v0600-2026-08-27)

## v0.59.0 (2026-08-27)

- Add KV-cache-aware block pool allocator
- Satisfy ruff format on embedded code snippets in memory-api.md
- Add docs-site + changelog entries for the block pool allocator
- Email direct alert on copyright-watch hits via Resend

[Full changelog entry](CHANGELOG.md#v0590-2026-08-27)

## v0.58.0 (2026-08-26)

- **weight**: Mmap-backed reservoir for pre-quantized model weights
- **ci**: Pin GitPython <3.1.60 to unbreak semantic-release
- **metal**: Skip redundant fp32 cast in turboquant_scalar_quantize for fp16 input
- Fix stale method count in package/citation metadata (41 -> 43)
- Fix pre-existing ruff-format drift on master
- Fix ruff format violations in embedded code fences
- Fix ruff format/lint failures on weight-reservoir files

[Full changelog entry](CHANGELOG.md#v0580-2026-08-26)

## v0.57.1 (2026-08-25)

- **ui**: Harden static-file path containment check in control panel
- **landing**: Calmer, human-centric hero and dedicated benchmarks page
- **landing**: Add Plausible analytics

[Full changelog entry](CHANGELOG.md#v0571-2026-08-25)

## v0.57.0 (2026-08-22)

- **landing**: Link to VS Code extension
- **docs-site**: Patch npm vulnerabilities via dependency overrides
- Remove dangling links to deleted OPTIMIZATION_FINDINGS.md
- **readme**: Rewrite for human voice, no content changes
- **landing**: Remove Benchmarks section from landing page
- **landing**: Remove Comparison section from landing page
- **landing**: Remove confusing Quality Cost section from landing page
- **landing**: Remove How It Works explainer section from landing page
- **landing**: Remove llama.cpp-vs-VeloxQuant-MLX card comparison from landing page
- **landing**: Remove method picker section from landing page
- **landing**: Rewrite landing page copy for a non-technical audience
- **landing**: Tighten hero copy on landing page
- **readme**: Swap banner for app-icon-matching logo, trim stale copy

[Full changelog entry](CHANGELOG.md#v0570-2026-08-22)

## v0.56.0 (2026-08-21)

- **rocketkv**: Add RocketKV two-stage KV cache compression
- **readme**: Add RocketKV, fix stale method counts and AnchorKV link
- Fix ruff-format violation in mac_recommender.py

[Full changelog entry](CHANGELOG.md#v0560-2026-08-21)

## v0.55.0 (2026-08-21)

- **mac_recommender**: Extend model classes and RAM tiers to real-world scale

[Full changelog entry](CHANGELOG.md#v0550-2026-08-21)

## v0.54.1 (2026-08-21)

- **docs-site**: Bump joi and http-proxy-middleware to patched versions

[Full changelog entry](CHANGELOG.md#v0541-2026-08-21)

## v0.54.0 (2026-08-21)

- **landing**: Add VeloxQuant Studio waitlist section and fix calc URL leak

[Full changelog entry](CHANGELOG.md#v0540-2026-08-21)

## v0.53.0 (2026-08-20)

- **anchorkv**: Add AnchorKV anchor-residual KV cache compression
- **anchorkv**: Resolve ruff-format and link-check CI failures

[Full changelog entry](CHANGELOG.md#v0530-2026-08-20)

## v0.52.1 (2026-08-19)

- **svdq**: Implement paper's real 8-group bit schedule, guard against small-rank truncation
- Fix ruff formatting in test_svdq_cache.py

[Full changelog entry](CHANGELOG.md#v0521-2026-08-19)

## v0.52.0 (2026-08-19)

- **bench**: Add H2O and TOVA as Q-Filters comparison arms
- **qfilters**: Pin fallback chunk-dependence and budget safety

[Full changelog entry](CHANGELOG.md#v0520-2026-08-19)

## v0.51.1 (2026-08-19)

- **ci**: Stop the link checker failing on network flakiness
- **docs**: Correct two README links that 404ed, and check links in CI
- **site**: Redirect docs paths missing the /docs prefix instead of 404ing
- Drop oMLX from the comparison, keep llama.cpp and plain mlx_lm
- **deps**: Bump body-parser from 1.20.5 to 1.20.6 in /docs-site
- **deps**: Bump shell-quote from 1.8.4 to 1.10.0 in /docs-site
- **deps**: Bump svgo from 3.3.3 to 3.3.4 in /docs-site
- **deps**: Bump webpack-dev-server from 5.2.4 to 5.2.6 in /docs-site
- **deps**: Bump websocket-driver from 0.7.4 to 0.7.5 in /docs-site

[Full changelog entry](CHANGELOG.md#v0511-2026-08-19)

## v0.51.0 (2026-08-18)

- **bench**: RULER task categories beyond NIAH for Q-Filters
- **bench**: RULER task categories beyond NIAH for Q-Filters (#177)
- **blog**: The needle was the easy part -- RULER beyond NIAH
- **qfilters**: Report the non-NIAH RULER results and correct the gap claim
- **ruler**: Probe whether chunked prefill rescues Q-Filters on VT
- **ruler**: Raw results for the four non-NIAH RULER categories on Qwen2.5-7B
- **ruler**: Record actual prefilled token counts per task and context
- **ruler**: Verify the arms compress equally before reading the CWE spread
- **deps**: Bump brace-expansion from 1.1.15 to 1.1.18 in /docs-site
- **deps**: Bump postcss from 8.5.15 to 8.5.26 in /docs-site

[Full changelog entry](CHANGELOG.md#v0510-2026-08-18)

## v0.50.2 (2026-08-18)

- **qfilters**: Derive head_dim for Qwen and validate at 7B (#176)
- Rewrite README prose in a first-person engineering voice
- **release**: Collapse merge bursts into one release run
- **rotation**: Pin bare-m Hadamard behaviour to the installed MLX
- **deps**: Bump authlib from 1.7.0 to 1.7.1
- **deps**: Bump fast-uri from 3.1.2 to 3.1.5 in /docs-site
- **deps**: Bump gradio from 6.13.0 to 6.15.1
- **deps**: Bump idna from 3.13 to 3.15
- **deps**: Bump joserfc from 1.6.4 to 1.6.8
- **deps**: Bump js-yaml from 3.14.2 to 3.15.1 in /docs-site
- **deps**: Bump mcp from 1.27.0 to 1.28.1
- **deps**: Bump nanoid from 3.3.12 to 3.3.18 in /docs-site
- **deps**: Bump pydantic-settings from 2.14.0 to 2.14.2
- **deps**: Bump python-multipart from 0.0.26 to 0.0.31
- **deps**: Bump starlette from 1.0.0 to 1.3.1
- **deps**: Bump urllib3 from 2.6.3 to 2.7.0

[Full changelog entry](CHANGELOG.md#v0502-2026-08-18)

## v0.50.1 (2026-08-18)

- **landing**: Match the test-count format the release sync rewrites
- **readme**: Surface security and governance policies, trim badge wall

[Full changelog entry](CHANGELOG.md#v0501-2026-08-18)

## v0.50.0 (2026-08-17)

- **landing**: Lead with unqualified metrics, resequence hero caveats
- **cache**: Review SnapKV RoPE position semantics vs. paper (#188)
- **cache**: Review StreamingLLM RoPE position semantics vs. paper (#189)
- **knorm**: Measure real-model perplexity for L2Norm after RoPE fix (#190)
- **deps**: Bump cryptography from 47.0.0 to 50.0.0
- **deps**: Bump pillow from 12.2.0 to 12.3.0
- **deps**: Bump pyjwt from 2.12.1 to 2.13.0

[Full changelog entry](CHANGELOG.md#v0500-2026-08-17)

## v0.49.4 (2026-08-15)

- **qfilters**: Wire fused Metal eviction kernels into the cache hot path

[Full changelog entry](CHANGELOG.md#v0494-2026-08-15)

## v0.49.3 (2026-08-15)

- **cache**: Generalize RoPE offset fix to TOVA cache; audit H2O (#175)

[Full changelog entry](CHANGELOG.md#v0493-2026-08-15)

## v0.49.2 (2026-08-15)

- **cache**: Generalize RoPE offset fix to L2Norm cache (#174)

[Full changelog entry](CHANGELOG.md#v0492-2026-08-15)

## v0.49.1 (2026-08-14)

- **qfilters**: Vectorize the per-(B, H) eviction loop

[Full changelog entry](CHANGELOG.md#v0491-2026-08-14)

## v0.49.0 (2026-08-14)

- **qfilters**: Paper-faithful query-SVD calibration + fused Metal kernels
- **cache**: Correct RoPE offset after eviction in SnapKV and StreamingLLM
- **docs**: Use MDX comment syntax for the blog truncation marker
- **qfilters**: Correct RoPE offset after eviction, measure real perplexity
- **blog**: Add Q-Filters real-model investigation write-up
- **changelog**: Record the SnapKV/StreamingLLM RoPE offset fix
- Apply ruff format to Q-Filters markdown code blocks
- **qfilters**: Add TTFT, throughput and NIAH harness vs SnapKV/StreamingLLM
- **qfilters**: Validate query-SVD calibration on real trained models

[Full changelog entry](CHANGELOG.md#v0490-2026-08-14)

## v0.48.5 (2026-08-13)

- Apply ruff 0.16.3 formatting to CAM docs and tests
- Fix two release-workflow failures on master

[Full changelog entry](CHANGELOG.md#v0485-2026-08-13)

## v0.48.4 (2026-08-13)

- Apply ruff 0.16.3 formatting to cache/base.py

[Full changelog entry](CHANGELOG.md#v0484-2026-08-13)

## v0.48.3 (2026-08-13)


[Full changelog entry](CHANGELOG.md#v0483-2026-08-13)

## v0.48.2 (2026-08-13)

- Satisfy ruff 0.16.3 format across the AdaKV changes

[Full changelog entry](CHANGELOG.md#v0482-2026-08-13)

## v0.48.1 (2026-08-13)

- **kvquant**: Correct outlier selection, decode protection, and add sink-aware quantization

[Full changelog entry](CHANGELOG.md#v0481-2026-08-13)

## v0.48.0 (2026-08-12)

- **kivi**: Fused Metal kernel for asymmetric group quantization
- **kivi**: Split into layout-specific kernels, drop the transpose
- **kivi**: Correct stale register-caching note in channel kernel

[Full changelog entry](CHANGELOG.md#v0480-2026-08-12)

## v0.47.1 (2026-08-12)

- **kivi**: Buffer residual to group_size-aligned flushes
- **landing**: Rewrite the method picker for a non-expert audience
- **kivi**: Cover the documented model geometries; fill in the docs table

[Full changelog entry](CHANGELOG.md#v0471-2026-08-12)

## v0.47.0 (2026-08-11)

- **landing**: Add GoatCounter privacy-friendly analytics
- **landing**: Rewrite the playground for a non-expert audience

[Full changelog entry](CHANGELOG.md#v0470-2026-08-11)

## v0.46.0 (2026-08-11)

- **landing**: Add FAQ section, drop SmolLM2-135M from benchmark table
- **transfer**: Cross-model KV cache transfer via closed-form ridge mapper
- **pyproject**: Point Documentation URL at the Netlify docs site
- **registry**: Distinguish not-trimmable from crash-tier, unblocking releases
- **release**: Sync the landing hero badge to the real markup, not a dead main.js pattern
- **readme**: Condense method library, tighten caveats, add project context
- **readme**: Drop SmolLM2-135M from benchmark tables
- **readme**: Loosen research-paper-dense prose into plain developer language
- **transfer**: Correct the Metal kernel speedup, 12.9x was not reproducible
- Satisfy ruff format on the new docs page and a pre-existing test

[Full changelog entry](CHANGELOG.md#v0460-2026-08-11)

## v0.45.0 (2026-08-10)

- **keyformer**: Annealing, RoPE remap, fused Metal kernel, real-model validation

[Full changelog entry](CHANGELOG.md#v0450-2026-08-10)

## v0.44.4 (2026-08-10)

- **h2o**: Correct RoPE position desync after eviction
- **h2o**: Grace period fixes the early-token permanent-freeze bug
- **h2o**: Score decay fixes stale-token dominance after grace fixed the freeze
- **h2o**: Fused Metal kernel for the over-budget eviction step
- **h2o**: Vectorize below-budget prefill path, fixing a real crash

[Full changelog entry](CHANGELOG.md#v0444-2026-08-10)

## v0.44.3 (2026-08-10)

- **gear**: Wire KCVT base quantizer (per-channel keys, per-token values)
- **amc**: Make AMC-adapted algorithm page consumer-focused
- Apply ruff format to gear PR files
- Fix ruff format drift in RVQ docs and cache
- **amc**: Fix ruff format alignment in doc code blocks

[Full changelog entry](CHANGELOG.md#v0443-2026-08-10)

## v0.44.2 (2026-08-09)

- **cache**: Store turboquant_rvq keys genuinely packed, not dequantized fp16
- Correct turboquant_rvq API examples and update benchmark numbers
- Make TurboQuant RVQ page read as a normal feature page
- Record turboquant_rvq packed-storage investigation and update roadmap

[Full changelog entry](CHANGELOG.md#v0442-2026-08-09)

## v0.44.1 (2026-08-09)

- **cache**: Default KVCacheConfig method to turboquant_rvq, not turboquant_prod

[Full changelog entry](CHANGELOG.md#v0441-2026-08-09)

## v0.44.0 (2026-08-09)

- **release**: Publish to TestPyPI then PyPI via Trusted Publishing (OIDC)

[Full changelog entry](CHANGELOG.md#v0440-2026-08-09)

## v0.43.7 (2026-08-09)

- **ci**: Release.yml re-ran full release steps when nothing actually changed
- **readme**: Replace static status claims with live CI/PyPI badges

[Full changelog entry](CHANGELOG.md#v0437-2026-08-09)

## v0.43.6 (2026-08-09)

- **ci**: Release-notes extraction didn't match semantic-release's real heading format

[Full changelog entry](CHANGELOG.md#v0436-2026-08-09)

## v0.43.5 (2026-08-09)

- **release**: CHANGELOG.md was never auto-updated; add mode=update + backfill

[Full changelog entry](CHANGELOG.md#v0435-2026-08-09)
