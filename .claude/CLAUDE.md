
## Writing LaTeX so it renders in the VS Code panel

I read your replies in the Claude Code VS Code side panel, where math is rendered by the
ClaudeTex extension: it runs KaTeX over the **already-rendered markdown HTML**. So the
markdown parser mangles the LaTeX before KaTeX ever sees it. Two rules follow. They cost
nothing in a plain terminal, so apply them always.

### 1. Display math goes on its own lines

Blank line before and after; `$$` alone on its own line at each end; nothing else on those
lines.

Never write `$$…$$` in the middle of a sentence. Markdown splits that paragraph into
`<em>`/`<span>` nodes, and KaTeX only matches `$$…$$` **within a single text node**, so the
whole formula falls out as raw source.

Inline `$…$` is handled by a separate, more tolerant pass and is fine mid-sentence — but
keep it short (under ~240 chars), on one line, with no `$` inside. Use it for symbols and
fragments ($P^{DA}$, $\zeta$), not for equations.

Math inside backticks or a code fence is never rendered — that is the way to show LaTeX
*source*.

### 2. Never put a backslash directly before punctuation

Markdown eats it (`\;` → `;`, `\,` → `,`). This corrupts formulas **even when they render
correctly otherwise**, leaving stray punctuation in the output. Use the letter-only KaTeX
equivalents:

| Don't write | Write instead |
|---|---|
| `\,` `\:` `\;` | `\thinspace` `\medspace` `\thickspace` (or `\quad`, `\qquad`) |
| `\{` `\}` | `\lbrace` `\rbrace` (`\left\{` … `\right\}` is fine — the extension repairs it) |
| `\|` | `\mid` or `\vert` (`\Vert` for the double bar) |
| `\\` row break | `\newline` |
| `\%` `\#` `\&` `\_` | restructure to avoid them |

`\\` row breaks survive only inside `matrix`/`pmatrix`/`bmatrix`/`vmatrix`/`smallmatrix`/
`cases`/`array`, which the extension repairs explicitly. Everywhere else — notably
`aligned` and `align` — write `\newline`, or split into separate `$$` blocks.

### 3. Keep every `_` preceded by a letter or digit

A `_` that follows `}` can **open** markdown emphasis; a later one closes it, wrapping part
of the formula in `<em>`. That splits the text node and kills the entire `$$` block, even
when it is correctly on its own lines. A `_` preceded by a letter or digit can only ever
*close* emphasis, so it is inert and safe.

In practice: write the subscript before the superscript.

| Don't write | Write instead |
|---|---|
| `\Delta^{\uparrow}_\omega` | `\Delta_\omega^{\uparrow}` |
| `\mathrm{CVaR}_\alpha` | `\mathrm{CVaR_\alpha}` |

Symptom to recognise: part of the raw formula shows up in *italics*, with backslashes
leaning over so they read like `|`. That is markdown emphasis, not a typo.