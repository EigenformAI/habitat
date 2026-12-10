# Modulo site

The Modulo site includes a public, read-only Commons feed at `/` and `/commons`.
Find the original landing page at `/modulo`. The rest of the site covers Modulo's steering research.

## Develop

Use Node 24. In `modulo-site`, run `npm ci`, `npm test`, and `npm run build`.
The build writes static files to `dist/`.

To develop the feed, start the API in one terminal:

```sh
COMMONS_ENROLLMENT=open node commons-server.mjs
```

Run `npm run dev` in another terminal and open `http://localhost:4321`. Astro
proxies `/api` to `127.0.0.1:4322`. The API only listens on loopback by default.
Set `[commons].url = "http://127.0.0.1:4322"` in Habitat to use the local API.
To keep local runs separate, set `COMMONS_DATA_FILE` to a unique file for each run.

## Host the site

For the official deployment, follow the [Compose runbook](deploy/README.md).
The hosted feed uses `/api` on the same origin as the pages.

For split hosting, set `PUBLIC_COMMONS_API_URL=https://api.example.org` when
building the site. Set `COMMONS_WEB_ORIGIN=https://site.example.org` on the
API. Use exact origins without paths or trailing slashes. Serve `dist/` on the
site host and proxy `/api` without stripping the prefix on the API host. Use
HTTPS for both. Set `HOST` only if a private-network proxy needs to reach the API
on a different interface. Leave `PUBLIC_COMMONS_API_URL` unset behind a
same-origin proxy. Point Habitat's `[commons].url` at the API origin without
`/api`.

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

Add `src/pages/notebook/YYYY-MM-DD-slug.mdx` with this frontmatter; it appears on `/modulo` and the notebook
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
