# Modulo site

A small static site (Astro) explaining what Modulo is finding about steering: an explainer, a notebook of
findings, and an explorer for every output from the strength sweeps.

## Develop

```bash
npm install
npm run dev        # http://localhost:4321
npm run build      # static output in dist/
```

Astro 5 is pinned so it runs on Node 20; Vercel's default Node works too.

## Deploy on Vercel

Import the repository and keep the detected Astro preset
(build `npm run build`, output `dist`). No environment variables are needed.

## Data and quotes

- `public/data/<model>.json` holds every sweep output (served to the explore page). `src/data/summary.json` holds
  the numbers behind the charts. Both are generated from the raw sweep results by `scripts/build_data.py`
  (`npm run data` expects a Modulo checkout at `../modulo`, with the raw results in its `scratchpad/`).
- Quotes are never pasted in. Use `<Quote id="..." />` with an entry in `src/data/quotes.yaml`, or reference an
  output directly: `<Quote model="olmo" vector="formality" prompt="Describe a rainy" cond="push -13sd" />`.
  `<Ladder>` shows one prompt at several conditions. A reference that doesn't match the data fails the build.
- Conditions: `baseline`, `prompt A` / `prompt B` (the vector's own system prompts), `push ±Nsd` with N in
  2, 4, 6, 8, 10, 13, 16, 20 (shown on the site as Modulo strengths), `set poleA` / `set poleB`.

## Adding a notebook entry

Add `src/pages/notebook/YYYY-MM-DD-slug.mdx` with this frontmatter; it appears on the home page and the notebook
index automatically:

```mdx
---
layout: ../../layouts/Entry.astro
title: A claim, stated plainly
date: "2026-11-02"
order: 1
dek: One or two sentences for the card.
---
import Quote from "../../components/Quote.astro";
```

Charts follow the dataviz conventions used here: the reference palette in `src/styles/global.css`, a table
view under every chart, tooltips on marks.
