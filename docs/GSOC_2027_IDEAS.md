# GSoC 2027 — draft project ideas

VeloxQuant-MLX is exploring participation in Google Summer of Code. This page
is a planning draft. The project has one active maintainer and has not
confirmed additional mentors or acceptance into GSoC.

Interested contributors can discuss ideas in
[GitHub Discussions](https://github.com/rajveer43/VeloxQuant-MLX/discussions)
or open an issue for a concrete proposal. See [CONTRIBUTING.md](../CONTRIBUTING.md)
for the first-contribution process.

## Candidate projects

Scopes and difficulty are estimates to revisit with available mentors before
any application. Potential mentor for each idea is the current maintainer,
rajveer43, subject to availability. No backup mentor is confirmed.

### Benchmark reporting and reproducibility

- **Scope** — Medium, approximately 175 hours.
- **Difficulty** — Intermediate.
- **Prerequisites** — Python, pytest, basic statistics, and familiarity with
  structured data formats. Apple Silicon is useful for validating real runs.
- **Goal** — Improve reporting for existing benchmark results so readers can
  compare key accounting, full KV accounting, peak memory, and throughput
  without mixing metrics.
- **Deliverables** — A report generator or improvements to an existing one,
  tests using fixed sample data, and a guide showing how to reproduce a report.
  Preserve existing benchmark values and schemas unless a change is agreed.

### Contributor learning guides

- **Scope** — Small, approximately 90 hours.
- **Difficulty** — Beginner to intermediate.
- **Prerequisites** — Python, Markdown, and basic familiarity with language
  model inference.
- **Goal** — Create a guided introduction to KV caches and the project's
  compression methods for new contributors.
- **Deliverables** — A practical walkthrough, checked examples, a glossary,
  and instructions for contributors with and without Apple Silicon.

### Cache integration examples

- **Scope** — Medium, approximately 175 hours.
- **Difficulty** — Intermediate.
- **Prerequisites** — Python, pytest, and experience with model inference.
  Access to Apple Silicon is needed for MLX integration validation.
- **Goal** — Improve examples of creating fresh caches for repeated
  `mlx_lm` generation and explain supported integration patterns.
- **Deliverables** — Tested examples, regression tests for cache lifecycle
  behavior, and documentation of limitations and validation steps.

## Proposals and communication

Introduce yourself, explain your interest and relevant experience, and discuss
the idea with the maintainer. A proposal should describe your approach,
milestones, testing plan, and risks. Read the
[AI-assisted contribution guidance](../CONTRIBUTING.md#ai-assisted-contributions)
and follow the official GSoC rules for the program year.

Write your proposal in your own words. If you use AI tools for research,
editing, or code assistance, disclose substantial use and verify the results.
Be ready to explain your decisions and demonstrate your work in discussion.
Do not submit an AI-generated proposal as your own work. See
[Google's AI guidance](https://developers.google.com/open-source/gsoc/resources/ai_guidance).

## Hardware and testing

The [contribution guide](../CONTRIBUTING.md#without-apple-silicon) explains
the Linux-compatible checks. MLX integration and performance validation
require Apple Silicon. Before starting a hardware-dependent project, agree
with the mentor on access or on who will run the necessary checks.

See the [GSoC mentor guide](https://google.github.io/gsocguides/mentor/making-your-ideas-page.html)
and [official timeline](https://developers.google.com/open-source/gsoc/timeline)
for current program information.
