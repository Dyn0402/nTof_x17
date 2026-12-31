# How the results page is put together

`make_page.py` builds one self-contained HTML file from small parts. Every subject has a slug and up to three files.

## sections/NN_slug.html
First line: `<!--{"title":"...","short":"...","group":"...","summary":"one sentence"}-->` (valid JSON, one comment). Then body HTML:
`<h1>` (a claim or a clear subject), `<p class="lead">` (the answer in 2-3 sentences), `{{ONPAGE}}` (links to the h2), `{{RESULTS}}` (table of this section's results), then `<h2 id="slug-topic">`, `<h3 id=...>`, `<p>`, `<ul>`,
`<div class="scroll"><table>`, `<div class="remark">` (for one important remark), `<details class="more"><summary>` (method, errors, what was superseded). All ids start with `slug-`. Links to other sections: `href="#slug"`; to notes on the site: `href="name.html"`.
A figure:
`<figure><h4>Claim</h4><p class="sub">What is plotted, for which sample, with units.</p><div class="chart" data-chart="slug/name"></div><figcaption>What it shows, then what it means.</figcaption></figure>`
Two panels: `<div class="two"><div><p class="pt">Chamber A</p><div class="chart" ...></div></div><div>...</div></div>`. Pictures: `<img src="img/slug_name.png" alt="...">` (only if a chart is not possible; at most 200 kB, no photographs, no internal n_TOF documents).

## results/slug.json
List of `{"id","quantity","value","compare","status","kind","refereed","source","anchor"}`, all plain text with real characters (¹²B, ±, γ).
- `status`: `agrees` (compared with an expectation or reference and compatible), `limit` (does not agree, cause unknown, kept as a stated limit), `open` (not finished or not refereed enough to say), `info` (a measured value with nothing to compare).
- `kind`: measured / simulated / inferred. `refereed`: true / false, or leave it out if it does not apply. `source`: repo path. `anchor`: id of the h2/h3 that explains it.
- `ratio`: `[value, low, high]` = data / expectation, only for the main comparisons (they appear in the scoreboard of the overview); add `quantity_short` (at most 36 characters) then.

## data/slug.json
`{"name": spec}`. Colours are names: `A C D B` (chambers), `b12 cap cross unrel cosm` (¹²B, captures, crossing electrons, unrelated tracks, cosmic muons), `ink ink2 ink3`, `good open limit`.
- plot: `{"type":"plot","h":330,"aria":"...","x":{"min","max","log":true,"ticks":[],"labels":[],"unit":"","label":"time since the γ flash [ms]"},"y":{same},"series":[...]}`. Ticks are automatic if left out. The y label is printed above the axis.
  series: `{"type":"points","name","color","x","y","e" or "lo"+"hi","xe","open":true,"tips":[...],"dx":pixels}`, `{"type":"line","name","color","dash":true,"x","y","table":true}`, `{"type":"steps"|"bars","edges","y","e"}`,
  `{"type":"band","x" or "edges","lo","hi","name"}`, `{"type":"hline","y","label","dash"}`, `{"type":"vline","x","label","dy"}`, `{"type":"vband","x0","x1","label"}`, `{"type":"text","x","y","text","anchor"}`.
  The legend is made from the names when there are two or more; `"legend":true` forces it, `"nolegend":true` hides one. The table of numbers is made automatically (`"table":false` switches it off).
- rows (intervals on one axis): `{"type":"rows","x":{...},"ref":1,"lab":230,"rows":[{"name","v","lo","hi","label","color","open","tip"}]}`.
- heat: `{"type":"heat","x","y","cells":[[x0,x1,y0,y1,value],...],"min","max","label":"...","map":"seq"|"div","series":[lines, texts]}`.
At most ~300 points per series; round numbers to 4 digits.

## Check
`python3 make_page.py /tmp-place/out.html` prints PROBLEM lines (missing charts, dead links, double ids). Then look at it:
`google-chrome --headless=new --disable-gpu --hide-scrollbars --virtual-time-budget=4000 --window-size=1300,6000 --screenshot=x.png "file:///path/out.html#slug"`, also with 390 px width (chrome may enforce 500).
