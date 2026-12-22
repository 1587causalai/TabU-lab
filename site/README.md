# TabU-lab public site

The public TabU-lab site has an [English homepage](https://research.wehub.us/tabu-lab/),
a [Chinese homepage](https://research.wehub.us/tabu-lab/zh/), and a
[Chinese research support page](https://research.wehub.us/tabu-lab/zh/support/).

## Source

The [journal renderer](journal/render.py) produces the English and Chinese
homepages, both blog indexes and the five pairs of December 2026 notes.
Edit [paired copy](journal/notes.py) for articles and the renderer for the
overview and archive. The [December snapshot](public/december-2026.json)
contains aggregate observations and hashes of the source records. Its scope is
local diagnostics. The chart connects measured checkpoints, with exact scores
in the accompanying table. The dot grids group matched cases by their change
in error status. Their order carries no chronological meaning.

The pages share [styles](public/journal.css) and [controls](public/journal.js).
Historical entries link directly to existing public records, including pages
that are maintained outside this checkout. The Chinese support page and the
experiment indexes keep their own styles and publication dates.

Keep shared research status and evidence links consistent across the English
and Chinese homepages. The [research support brief](../docs/research-support.md)
records the collaboration scope. [`build_public_catalog.py`](../scripts/build_public_catalog.py)
generates the catalog and model index. The counts in `public/agent.json` follow
the generated catalog.

## Verify

```bash
python3 -B site/journal/render.py
python3 -B site/journal/render.py --check
python3 scripts/verify_site.py
```

This checks page metadata, local files and anchors, and the project card's
catalog counts and evidence links. Mount `site/public/` at `/tabu-lab/` in a
browser preview with the shared WeHub backdrop at `/assets/shxy/`.
The December projection covers 14 HTML files, `journal.css`, `journal.js`,
`december-2026.json` and `agent.json`. Keep the separate October catalog and
historical reports intact.

## Production updates

The managed WeHub workflow takes an explicit list of paths relative to
`site/public/`. It backs up each target and verifies the updated origin files.
The production site also serves independently published reports. Verify each
changed public URL after release.
