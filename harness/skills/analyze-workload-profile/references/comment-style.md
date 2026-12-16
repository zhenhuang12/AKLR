# The style of a comment

What the analysis shows on an issue is read by a person in a minute. `hotspot_summary.py` draws the figure and
prints the table by these rules, and what you write yourself on the issue follows the same ones.

The rules are taken from three sources and cut down to what a GitHub comment can hold: the table rules of
[karthik-table-style](https://github.com/skthewimp/karthik-data-visualization-skill) (MIT) and of the
Markdown style guide in
[markdown-mermaid-writing](https://github.com/K-Dense-AI/scientific-agent-skills/tree/main/skills/markdown-mermaid-writing)
(Apache-2.0, Clayton Young / Superior Byte Works), and the form and mark rules of the `dataviz` skill of
Claude Code.

## One figure, one question

- A figure answers one question. The analysis's is where one step's time goes. A second question is a second
  comment's, or `report.html`'s.
- The form follows what the reader does with the numbers. Parts that are compared with each other are bars on
  one baseline, largest first. A pie, a ring or a diagram of boxes is not used for that.
- One hue for one measure. The bars of the hotspots are one blue, since they are one quantity. What is not a
  hotspot is grey. A colour is never the only thing that tells two marks apart.
- A few figures a reader wants first (the baseline, a step's time) are large numbers above the bars, each with
  a label above and one line under it, not a chart.
- Every bar carries its value beside it. Text is black or grey, never the colour of a mark.
- A name is shown whole or not at all in a figure. What does not fit (a path, the variants of a kernel) goes
  to the table or to `report.html`.
- Nothing is drawn by hand and no number is typed: a figure comes from a script that reads the files.

## A table

- At most five rows and five columns. More is `report.html`'s.
- Rows are in the order of the value compared, largest first.
- A unit is written once, in the header. A cell holds the number alone.
- Numbers are right-aligned, with the same number of decimals down a column. Text is left-aligned.
- A cell holds a few words. A second fact of the same row (a path under a function) is a second line in small
  type, not a column of its own and not a sentence.
- Nothing is cut with dots. A name too long for a cell is shortened by a rule the reader can undo (the file
  without its folders in the figure, the whole path in the table).
- A state is a mark with its word: ✅ confirmed, ⚠️ seen once, ❌ overturned. Bold is for the row's key and
  for a total, nowhere else.

## The lines around them

- One sentence before the figure says what it shows and on which measurement it rests.
- The four lines under the table (point, gates, runs, next) each begin with their name in bold and hold one
  fact each. They are not a log.
- A link names what it leads to. A path of the node is in backticks.
