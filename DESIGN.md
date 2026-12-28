# ReviewLens AI design system

The tokens and rules behind `ui/styles.css`.

## Idea

A magnifying lens over somebody's words. Feedback starts out of focus and the lens
brings it into focus, marked by sentiment. The hero shows this once, the waiting state
repeats it with the visitor's own text, and the result is the marked text itself.
Everything else on the page stays quiet.

## Colour

| Token | Hex | Use | Contrast |
|---|---|---|---|
| Amber | `#ffc629` | Hero, primary button label, links on ink | 10.5 with ink |
| Ink | `#2b1736` | Text, primary button, About section | 14.9 on page |
| Page | `#f5f3f7` | Background, tinted toward the ink | |
| Sheet | `#ffffff` | Writing area and result panels | |
| Note | `#ffedb8` | Summary panel and warnings | 14.1 with ink |
| Muted | `#665a70` | Secondary text | 6.4 on sheet, 5.8 on page |
| Positive | `#00846f` | Marks and bar, always with a plus sign or label | |
| Neutral | `#756d80` | Marks and bar, dotted underline | |
| Negative | `#c8453b` | Marks and bar, always with a minus sign or label | |

Sentiment colours are used only for sentiment and input errors, and never alone.

## Type

- **Bricolage Grotesque** is the interface voice. Headlines are weight 800, slightly
  condensed, at `clamp(2.6rem, 1.3rem + 5.4vw, 5.6rem)`.
- **Literata** is reserved for the reviewer's own words, so quoted text is always
  recognisable. The summary uses the interface font because the AI wrote it.

## Layout

1. Amber hero, edge to edge, with the headline beside the lens.
2. White writing sheet that overlaps the hero, with examples in a side rail.
3. Results: sentiment across the full width, then summary and topic at 7 to 5.
4. Ink section with models, licences and limits, edge to edge.

Styles are mobile first, with steps at 40rem and 60rem. Touch targets are at least 44px.

## Motion

One page-load movement (the lens glides in), one waiting state, and one reveal of the
results. All of it is switched off by `prefers-reduced-motion`.

## Rules

- Keep one memorable object per view: the lens, or the marked text.
- No all-caps labels, gradient text or shadowed card grids.
- Check every new text colour for a contrast of at least 4.5 to 1.
- Do not pass the stylesheet through Gradio's `css` option. It rewrites selectors, so
  the file is embedded in the page head by `ui/layout.py`.
