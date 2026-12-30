# Changelog

No version has been run against a real model yet. Every table in the README comes from a scripted stand-in.

## Tests, 2026-12-29
- New test: the README's sentence about the evallint CI job matches `.github/workflows/evallint.yml`: the workflow is named, evallint is installed from a pinned commit, and the job runs `evallint .` with `--strict`. Checked by removing `--strict` from the workflow and, separately, unpinning the install; each made it fail.

## Docs, 2026-12-28
- README overview diagram: it showed `ctxsqueeze report` producing "a plot of the sweep", but report writes markdown, JSON or CSV, and the plot comes from `examples/plot_sweep.py` reading that CSV. The diagram now shows that step. Checked: a report CSV from a stand-in first run plotted with `examples/plot_sweep.py` (exit 0). The report-sections and version-history diagrams were rendered and still match the code.

## Docs, 2026-12-28
- README: a caption under the compression-modes picture saying when it was last checked against the code. Redrawn from b0d478b it is byte-identical to the committed image, its six modes match `MODES` in `compress.py`, and its note that the last line is never cut by default matches `protect_tail=1`. No code or image changed.

## Tests, 2026-12-26
- New test: the call counts the README quotes for the first run (180 with the defaults, 90 more with `--scattered`, 180 more at 12 per category) must equal what `first_run.py` computes. All three already matched; a stand-in run printed 180 and 270. No code changed.

## CI, 2026-12-25
- New workflow `evallint.yml`: runs evallint 0.8.8 (pinned to commit eb3a5cf) with `--strict` on every push and pull request. Run the same way here first: 0 errors, 0 warnings, 0 notes. README Develop section says so.

## Docs, 2026-12-24
- README: under the `report` options, says `report` only reads logs and works with no key and no network. Checked from a fresh clone of 150e286 with the network blocked and an empty tokenizer cache: markdown, json and csv all exited 0 on the needle and two_hop logs from a stand-in first run. No code changed.

## Docs, 2026-12-23
- README: one paragraph under the report-sections diagram saying when a cell counts as decided by compression and which tests check the three cases. No code changed.

## Docs, 2026-12-21
- docs/img/make_figures.py said it needed matplotlib only and used compress() 'when the package is importable', but it imports ctxsqueeze unconditionally. The docstring now says it needs both and how to run it; the README gives the redraw command. Rerun from main, the picture came out byte-identical.

## Docs, 2026-12-20
- README: a diagram of the report's five sections in the order the report prints them, checked against a fresh offline run of examples/first_run.py. The sample table's columns and cell format already matched the real report.

## Docs, 2026-12-18 (package code unchanged, version stays 0.12.3)
- README checked against `ctxsqueeze report --help`, `examples/first_run.py --help` and `examples/plot_sweep.py --help`. The report table gains the `LOG_DIR` argument and the `--out` spelling of `-o`. A new table lists every first-run flag with its default. The plot script's `-o` default (`sweep.png`) is stated.
- Help text: `first_run.py --mode` and `--keeps`, and `plot_sweep.py -o` and `--title`, now say what they do and their defaults.
- New test: every option printed by those three `--help` outputs appears in the README.
- README: a "Fixed recently" row and a node in its diagram.

## 0.12.3 (2026-12-17)
- `ctxsqueeze --version` prints the version and exits 0, so a user can tell which copy is installed (the package is installed from GitHub, not PyPI). One new test.
- `ctxsqueeze report --help` now states the `--min-n` default (30), which the README already gave but the help text left out.

## Docs, 2026-12-14
- The README was followed again from a fresh clone against a scripted stand-in: `pip install git+https://...` (installs 0.12.2), `pip install -e . matplotlib`, the first-run script (it prints 180 model calls and writes a report, CSV and figure for both examples), and `ctxsqueeze report` in markdown, JSON and CSV. All matched. The Install section now says Python 3.11 or newer is needed and that the package is not on PyPI.
- README: a "Fixed recently" section with a diagram and a table copied from this changelog (0.11.0 to 0.12.2).

## 0.12.2 (2026-12-13)
- Requires Python 3.11 or newer. On the repository's first test run on GitHub, Python 3.10 failed at import inside Inspect (`No module named 'acp.helpers'`: the newest Inspect release that pip picks for 3.10 does not work with the version of its own dependency that pip installs beside it). 3.11, 3.12 and 3.13 pass. Nothing in ctxsqueeze changed; the tests on GitHub now run on those three.
- README: a diagram of the pipeline and a picture of what each mode keeps, drawn by `docs/img/make_figures.py` from the package's own code.

## 0.12.1 (2026-12-12)
- Every command, flag and code snippet in the README was run from a clean copy against a scripted stand-in: the first-run script three ways (180, 270 and 360 calls, as stated), the two `inspect eval-set` commands, `ctxsqueeze report` in all three formats, the "use on your own eval" and `sweep` snippets, and the plot script. Tables, column names and the kept-line counts quoted for the scattered example all matched. Two things were wrong in the tool and are fixed.
- Fix: `ctxsqueeze report` on a directory with no ctxsqueeze logs exited 0. In CSV it printed a bare header and in JSON an empty report. It now prints the reason to stderr and exits 1 in every format.
- Fix: `--scorer` with a name no sample has printed an empty table under "Drops outside the noise: None", which reads like a result. It now exits 1 and lists the scorer names found in the logs. The JSON report gains a `scorers` key with those names.
- README: a table of the report's options (`--scorer`, `--min-n` and `-o` were undocumented), the first-run script's `--mode`, `--keeps` and `--display`, the plot script's `--mode` and `--title`, and the exit status. The sentence about the test on the scattered example now says it covers the default seed.

## 0.12.0 (2026-12-10)
- The report's "correct when kept" column now carries its 95% Wilson interval, like every other rate in the report. It was a bare count, and it is the column the README says to read as a number about the model.
- JSON and CSV gain `kept_ci_low` and `kept_ci_high` (empty when no sample kept its text). They are appended as the last two CSV columns, so a reader written for the older columns keeps working.
- Under the table, one line counts the rows where fewer samples than the small-sample threshold kept the text.

## 0.11.0 (2026-12-10)
- `examples/scattered.py` takes `per_category` (default 6, at most 60). The default dataset is unchanged byte for byte, which a test pins with a hash. Larger sizes draw from a longer list of places and codes; a test checks that no code is contained in another, that each needed line appears once, and that with 12, 30 and 60 per category every category keeps the line in some samples and loses it in others under `head`, `tail` and `ends` when a quarter, a half or three quarters is kept.
- `examples/first_run.py --scattered-per-category N` runs it at that size and prints the true call count (3 x N per run for that example).
- Seen in an offline run at 12 per category with a scripted stand-in, `head` mode: 9 or 10 samples per category kept the line with three quarters kept, 6 or 7 at a half, 3 or 4 at a quarter, 1 or 2 at a tenth. Nothing here has run on a real model.

## 0.10.1 (2026-12-10)
- Correction to 0.10.0. The README said no cell of the scattered example is decided by compression. That was tested only for keep fractions from a quarter to three quarters. The first-run script also sweeps down to a tenth, and running it end to end showed that with `--mode tail` or `--mode ends` some categories lose the needed line in every sample at that level. The README and the script's notes now say where the claim holds.
- Two new tests run `first_run.py --scattered` end to end with a scripted stand-in: one pins the default run (three report folders, the kept-or-cut section, no cell decided by compression), the other pins the `tail` case that the report must flag.

## 0.10.0 (2026-12-10)
- New example, `examples/scattered.py`: the needed line is placed at a seeded random position in each sample and the category is the number of look-alike lines, so position and category are separate. A test checks that under `head`, `tail` and `ends` every category has samples that keep the line and samples that lose it, when a quarter, a half or three quarters of the context is kept.
- `examples/first_run.py --scattered` runs it as a third example (off by default; 90 more model calls with the default fractions).
- README points to it where it says the first two examples cannot measure a model.

## 0.9.0 (2026-12-08)
- Every sample now records whether the text it needs survived compression (`needed_in_original`, `needed_survived`). The needed text is the target, or the strings in the sample's `ctxsqueeze_needs` metadata.
- The report has a new section, "Was the needed text still in the prompt?", that splits each cell into text kept and text cut with the correct count for each, and lists cells decided by compression and not by the model. JSON and CSV carry the same counts (`kept_k`, `kept_n`, `cut_k`, `cut_n`, `decided_by_compression`).
- `examples/two_hop.py` marks both facts as needed.
- README says plainly that both examples place the facts at fixed positions, so their `head`, `tail` and `ends` results are decided by construction and a first run on a real model checks the setup, not the model. This came from finding the same kind of flaw in another project's harness.

## 0.8.2 (2026-12-06)
- README: a Try it section near the top with the one-command first run; a status line saying no table comes from a real model; the introduction no longer asserts that some task types collapse under compression, which nothing here has measured.

## 0.8.1 (2026-12-05)
- Added this changelog.

## 0.8.0 (2026-12-05)
- `examples/first_run.py` runs both example evals on a real model in one command and writes a report, a CSV and a figure for each.

## 0.7.0 (2026-12-05)
- `examples/plot_sweep.py` draws a degradation curve from the CSV report.

## 0.6.0 (2026-12-05)
- `ctxsqueeze report --format csv`, with the condition split into mode and keep.

## 0.5.0 (2026-12-04)
- `sweep()` returns the baseline plus one task per keep fraction. Report columns run from most kept to least.

## 0.4.0 (2026-12-04)
- `examples/two_hop.py`, an eval whose answer needs two facts.

## 0.3.0 (2026-12-03)
- `ctxsqueeze report --format json` and `build_report_data()`.

## 0.2.0 (2026-12-03)
- Prompts with few lines are compressed by words. The last line or sentence is protected.

## 0.1.0 (2026-12-02)
- First version: `squeeze` solver, five compression modes, per-category report with Wilson intervals.
