# ctxsqueeze

Rerun any [Inspect](https://inspect.aisi.org.uk/) eval with its context compressed, and see which categories of task break.

Agents summarize and truncate their own context all the time. An average score can hide what that costs if some kinds of task are hit harder than others. Whether they are, for a given eval and model, is the question this tool is for. ctxsqueeze wraps an existing eval, applies a compression mode before the eval's own solver runs, and reports results per category with raw counts and confidence intervals.

**Status:** every table below comes from a scripted stand-in model. No version has been run against a real model yet.

## How it works

```mermaid
flowchart LR
    E["Your Inspect eval<br/>(any function that returns a Task)"] --> W["squeezed(task, mode, keep)<br/>or sweep(task, mode, keeps)"]
    W --> P["Before the eval's own solver runs:<br/>compress the context,<br/>keep the last line (the question)"]
    P --> M["Model answers"]
    M --> S["The eval's own scorer"]
    S --> L["Inspect logs, one per condition,<br/>each recording whether the needed<br/>text survived the compression"]
    L --> R["ctxsqueeze report"]
    R --> T["Table per category:<br/>k of n, rate, 95% Wilson interval"]
    R --> K["Split: answers lost because the text was cut<br/>vs. answers missed with the text still there"]
    R --> D["JSON or CSV"]
    D --> PL["examples/plot_sweep.py:<br/>a plot of the sweep"]
```

![What each compression mode keeps of a 20-line context at keep 0.5](docs/img/modes.png)

The picture is drawn by `docs/img/make_figures.py`, which calls the package's own compression code, so it shows what the modes do and not a description of it. To redraw it: `PYTHONPATH=src python3 docs/img/make_figures.py` (it needs matplotlib and the package).

<sub>Checked Dec 28 against main b0d478b: redrawn, the image is byte-identical to the committed one; the six modes match `MODES` in `compress.py`, and the default `protect_tail=1` is what keeps the last line.</sub>

The part of the report that matters most is the split. A wrong answer under compression can mean the compression removed what the model needed, which says nothing about the model, or that the text was still there and the model missed it. Only the second is a result about the model, and ctxsqueeze reports the two separately.

## Install

```
pip install git+https://github.com/RemleyGHooker/ctxsqueeze
```

Needs Python 3.11 or newer (see 0.12.2 below). Install from GitHub; the package is not on PyPI.

## Try it

From a clone of this repository, one command runs both example evals against a real model:

```
pip install -e . matplotlib
python examples/first_run.py --model <provider/model> --out first_run
```

It sweeps four compression levels plus the baseline (180 short model calls with the defaults, printed before it starts) and writes a report, a CSV and a figure for each example. The two examples are built so that compression decides most cells by construction (see "About the two examples" below), so treat the first run as a check of your setup, not as a result. `--mode` picks `head` (the default), `tail`, `middle` or `ends`; `--keeps` sets the fractions; `--display` is passed to Inspect. It refuses to write into an `--out` folder that already holds logs.

| `first_run.py` flag | What it does |
|---|---|
| `--model MODEL` | Required. The Inspect model string, such as `anthropic/<model-id>`. |
| `--out DIR` | Output folder (default `first_run`). |
| `--mode MODE` | `head` (default), `tail`, `middle` or `ends`. |
| `--keeps F ...` | Keep fractions to sweep, each above 0 and at most 1 (default: three quarters, a half, a quarter and a tenth); the uncompressed baseline always runs too. |
| `--display MODE` | Passed to Inspect: `full` (default), `plain` or `none`. |
| `--scattered` | Also run the scattered example (see below). |
| `--scattered-per-category N` | Samples per category in the scattered example (default 6, at most 60); implies `--scattered`. |

The report is a table like this one, with a count and a 95% interval in every cell:

| category | none | head@0.75 | head@0.5 | head@0.25 | head@0.1 |
|---|---|---|---|---|---|
| fact_at_end | k/n rate [low, high] | ... | ... | ... | ... |
| fact_at_middle | ... | ... | ... | ... | ... |
| fact_at_start | ... | ... | ... | ... | ... |

Below that table the report has four more sections, in this order:

```mermaid
flowchart LR
    T["<b>Table</b><br/>k/n, rate, interval<br/>per category"] --> D["<b>Drops</b><br/>intervals that miss<br/>the baseline's"]
    D --> K["<b>Needed text</b><br/>kept or cut;<br/>correct when kept;<br/>cells decided<br/>by compression"]
    K --> S["<b>Small samples</b><br/>cells under --min-n"]
    S --> R["<b>Runs</b><br/>one row per log"]
```

A cell is listed as decided by compression only when the needed text was cut from every one of its samples. The tests check all three cases: cut from all 6 samples (listed), cut from none (not listed), and cut from some but not all, in 27 cells of the scattered example (never listed); see `test_eval_and_report` and `test_scattered_is_never_decided_by_compression` in tests/test_ctxsqueeze.py.

## Use on your own eval

Wrap a task you already have. Pass the task function, not an instance:

```python
from inspect_ai import task
from ctxsqueeze import squeezed
from my_evals import my_task          # any function that returns an inspect_ai.Task

@task
def my_task_none():    return squeezed(my_task, "none")                     # baseline
@task
def my_task_head():    return squeezed(my_task, "head", keep=0.25)
@task
def my_task_summary(): return squeezed(my_task, "llm_summary", keep=0.25)
```

Run all conditions into one log directory, then build the report:

```
inspect eval-set my_squeezed.py --model <provider/model> --log-dir logs/squeeze
ctxsqueeze report logs/squeeze --group-by category
```

`--group-by` is a sample metadata key in your dataset. Leave it off for one overall row.

| `ctxsqueeze report` option | What it does |
|---|---|
| `LOG_DIR` | The folder of Inspect logs to read (required). |
| `--group-by KEY` | Sample metadata key that names the category. A sample without the key is counted under `unlabeled`. |
| `--scorer NAME` | Which scorer to read. Default: the first scorer on each sample. |
| `--min-n N` | Cells with fewer samples are flagged as small (default 30). |
| `--format markdown\|json\|csv` | Default `markdown`. |
| `-o FILE`, `--out FILE` | Write to a file instead of printing. |

`ctxsqueeze --version` prints the installed version.

`report` only reads logs, so it works with no API key and no network (checked Dec 24 from a fresh clone, network blocked: all three formats exited 0 on both first-run examples' logs, made with a stand-in model).

It exits with status 1, and says why, when there is nothing to report: no ctxsqueeze logs in the directory, or no sample with a score under the name given to `--scorer` (the message lists the scorer names that are there).

To see where a task starts to fail instead of testing one fraction, sweep several. `sweep` returns the baseline plus one task per fraction, and the report orders the columns from most kept to least:

```python
from inspect_ai import eval_set
from ctxsqueeze import sweep

eval_set(sweep(my_task, "head", keeps=(0.75, 0.5, 0.25, 0.1)), model="<provider/model>", log_dir="logs/sweep")
```

## Modes

| Mode | What it keeps |
|---|---|
| `none` | Everything. The baseline. |
| `head` | The first `keep` fraction of lines. |
| `tail` | The last `keep` fraction of lines. |
| `middle` | A window centered on the middle. |
| `ends` | The start and the end, dropping the middle. |
| `llm_summary` | A model-written summary, about `keep` times the original word count. |

The deterministic modes work on lines when the context has at least four of them and on words otherwise, so a prompt written as one paragraph still compresses. Force either with `unit="lines"` or `unit="words"`.

The last line of each prompt is never compressed by default (`protect_tail=1`), because that is usually the question itself. Otherwise you would be measuring a lost question, not lost context. For a prompt with no line breaks, the last sentence is protected instead. Set `protect_tail=0` to compress everything.

For `llm_summary`, the summarizer is the model bound to the `compressor` role (`--model-role compressor=<provider/model>`), or the task model if none is bound. Pass `summary_instruction=` to change the summarizer's prompt.

## Report

Output from the toy eval in `examples/needle.py`, where the fact needed to answer sits at the start, middle, or end of the context. This run used a scripted stand-in model that answers only when the fact survives, so it shows the report format, not a finding about any real model.

| category | none | head@0.25 | llm_summary@0.25 | tail@0.25 |
|---|---|---|---|---|
| fact_at_end | 6/6 1.00 [0.61, 1.00] | 0/6 0.00 [0.00, 0.39] | 6/6 1.00 [0.61, 1.00] | 6/6 1.00 [0.61, 1.00] |
| fact_at_middle | 6/6 1.00 [0.61, 1.00] | 0/6 0.00 [0.00, 0.39] | 6/6 1.00 [0.61, 1.00] | 0/6 0.00 [0.00, 0.39] |
| fact_at_start | 6/6 1.00 [0.61, 1.00] | 6/6 1.00 [0.61, 1.00] | 6/6 1.00 [0.61, 1.00] | 0/6 0.00 [0.00, 0.39] |

`examples/two_hop.py` is a second toy eval where the answer needs two facts: which room holds the archive, and that room's door code. The pair sits at the start, at the end, or split across both. A one-fact eval cannot separate `ends` from `head` or `tail`; the split row can, because only a mode that keeps both ends keeps both facts. Same stand-in model, same caveat:

| category | none | ends@0.25 | head@0.25 | tail@0.25 |
|---|---|---|---|---|
| both_at_end | 6/6 1.00 [0.61, 1.00] | 6/6 1.00 [0.61, 1.00] | 0/6 0.00 [0.00, 0.39] | 6/6 1.00 [0.61, 1.00] |
| both_at_start | 6/6 1.00 [0.61, 1.00] | 6/6 1.00 [0.61, 1.00] | 6/6 1.00 [0.61, 1.00] | 0/6 0.00 [0.00, 0.39] |
| split | 6/6 1.00 [0.61, 1.00] | 6/6 1.00 [0.61, 1.00] | 0/6 0.00 [0.00, 0.39] | 0/6 0.00 [0.00, 0.39] |

### Was the answer cut, or did the model miss it?

A wrong answer under compression can mean two things: the compression removed the text the sample needs, or the text was still there and the model failed anyway. Only the second is a result about the model. ctxsqueeze records, for every sample, whether its needed text survived, and the report adds a section that splits each cell:

| category | condition | text kept | correct when kept | text cut | correct when cut |
|---|---|---|---|---|---|
| fact_at_end | head@0.25 | 0/6 | - | 6/6 | 0/6 |
| fact_at_start | head@0.25 | 6/6 | 6/6 [0.61, 1.00] | 0/6 | - |

"Correct when kept" carries its 95% Wilson interval, because it is the column that describes the model: 6/6 is an interval from 0.61 to 1.00, not a certainty. The JSON and CSV carry it as `kept_ci_low` and `kept_ci_high`. A cell where the text was cut from every sample is listed as "decided by compression, not by the model". The needed text is the sample's target by default. When an answer depends on more than the target string, name it in the sample's metadata, as `examples/two_hop.py` does:

```python
Sample(input=..., target=code, metadata={"ctxsqueeze_needs": [fact_a, fact_b]})
```

The check is an exact substring match. Under `llm_summary` a fact the summarizer paraphrased counts as cut, so read that column as a lower bound there. "Correct when cut" above zero means the model answered without the text: a guess, a leak elsewhere in the prompt, or a scorer that is too lenient.

**About the two examples.** In both, where the facts sit is the category, so under `head`, `tail` and `ends` every cell is decided by compression by design. Running them on a real model checks that the tool and your setup work. It cannot show how a model degrades, and the drops it prints are properties of the layout. For that question use an eval where the needed text is not at a fixed position, and read the "correct when kept" column.

`examples/scattered.py` is that eval. The needed line lands in a different place in every sample, drawn from a seeded generator (the seed is a task parameter, it is used, and it is stored in each sample's metadata with the position it produced). The category is the number of look-alike lines in the context: none, one or three. Under `head`, `tail` and `ends`, when a quarter, a half or three quarters of the context is kept, every category keeps the line in some samples and loses it in others. A test enforces that for the default seed. In those rows no cell is decided by compression and "correct when kept" measures whether the model picks the right line when it is there. Keep less than a quarter and that stops being true: with the default seed, keeping a tenth leaves one sample in six with its line under `head`, and under `tail` and `ends` some categories lose it in every sample. The report lists those cells under "Decided by compression". By default it has 18 samples, six per category, like the other two. That is few: in the default first run, "correct when kept" rests on three to five samples per category when a half or three quarters is kept. Ask for more with `--scattered-per-category N` (up to 60), which costs 3 x N calls per run. With 12 per category, `head` mode and a scripted stand-in, six to ten samples per category kept the line at a half and three quarters, three or four at a quarter, and one or two at a tenth. Run it with the first-run script by adding `--scattered` (90 more model calls with the default fractions; 180 more at 12 per category), or on its own (`-T per_category=12` sets the size):

```
inspect eval-set examples/scattered.py --model <provider/model> --log-dir logs/scattered
ctxsqueeze report logs/scattered --group-by category
```

It is still a synthetic lookup task with 6 samples per category, so it can show a large difference between categories and nothing subtle.

For a plotting script or a notebook, get the same numbers as data: `ctxsqueeze report logs/squeeze --group-by category --format json`, or `ctxsqueeze.build_report_data(...)` in Python. Each cell carries k, n, rate, the interval, and flags for a small sample and for a drop below baseline. `--format csv` gives one row per cell with the condition split into `mode` and `keep`, so a sweep plots directly in a spreadsheet or pandas: keep on the x axis, rate on the y axis, one line per group.

`examples/plot_sweep.py` turns that CSV into a figure: `python examples/plot_sweep.py sweep.csv -o sweep.png` (`-o` defaults to `sweep.png`). A CSV that holds more than one mode needs `--mode head` (or whichever) to choose; `--title` sets the heading. One line per group with a band for the 95% interval, and hollow points wherever the sample is small. It needs matplotlib; nothing else in the package does.

The report also lists drops whose interval falls entirely below the baseline interval, flags cells with fewer than 30 samples, and records the model, date, and log file for every run.

## Fixed recently

Copied from [CHANGELOG.md](CHANGELOG.md), newest first. Every one of these was found by running the tool, not by reading it.

```mermaid
flowchart LR
    A["0.11.0<br/>scattered example<br/>can be made larger"] --> B["0.12.0<br/>'correct when kept'<br/>gets its interval"]
    B --> C["0.12.1<br/>README run end to end:<br/>two silent exits fixed"]
    C --> D["0.12.2<br/>Python 3.11+ after<br/>3.10 failed on GitHub"]
    D --> E["Dec 14<br/>README followed again<br/>from a fresh clone"]
    E --> F["0.12.3<br/>--version; --min-n<br/>default in --help"]
    F --> G["Dec 18<br/>every --help option<br/>in the README, tested"]
```

| Version | What was wrong | What changed |
|---|---|---|
| Docs, Dec 21 | The figure script said it needed matplotlib only, but it imports ctxsqueeze to draw the modes | Its docstring and the README give the real requirements and the redraw command; rerun from main, the picture is byte-identical |
| Docs, Dec 20 | The README showed the report's first table and said nothing about the four sections under it | A diagram of all five sections in order, checked against the report the first-run script writes today (run offline with a stand-in model) |
| Docs, Dec 18 | The report table left out the log folder argument and the `--out` spelling of `-o`; the first-run script's flags were described in one sentence that skipped `--model`, `--scattered` and the defaults; `first_run.py --help` and `plot_sweep.py --help` gave no help or default for `--mode`, `--keeps`, `-o` and `--title` | A table for each command, help text with defaults on every option, and a test that fails if any option in the three `--help` outputs is missing from this README |
| 0.12.3 | No way to ask which version was installed, and `report --help` did not state the `--min-n` default | `ctxsqueeze --version`; the help text gives the default of 30 |
| 0.12.2 | On the first test run on GitHub, Python 3.10 failed at import inside Inspect (`No module named 'acp.helpers'`). | Requires Python 3.11 or newer; the tests on GitHub run on 3.11, 3.12 and 3.13. Nothing in ctxsqueeze changed. |
| 0.12.1 | `ctxsqueeze report` on a directory with no ctxsqueeze logs exited 0, printing a bare CSV header or an empty JSON report. | It prints the reason to stderr and exits 1 in every format. |
| 0.12.1 | `--scorer` with a name no sample has printed an empty table under "Drops outside the noise: None", which reads like a result. | It exits 1 and lists the scorer names found in the logs; JSON gains a `scorers` key. |
| 0.12.1 | `--scorer`, `--min-n` and `-o` were undocumented. | The README has a table of the report's options and the first-run script's flags. |
| 0.12.0 | "Correct when kept", the column that describes the model, was a bare count. | It carries its 95% Wilson interval; JSON and CSV gain `kept_ci_low` and `kept_ci_high`. |
| 0.11.0 | The scattered example had six samples per category and no way to ask for more. | `per_category` (up to 60) and `first_run.py --scattered-per-category N`; the default dataset is unchanged byte for byte. |

## Limits

- It compresses the first user message only. Multi-turn and agent transcripts are not handled yet.
- Word mode rejoins the kept words with single spaces, so code or tables inside a one-line prompt lose their spacing.
- "Intervals do not overlap" is a conservative screen, not a significance test.
- Not yet run against a real model by the author. The tests use Inspect's mock model.

## Develop

```
pip install -e .
python -m unittest discover -s tests -v
```

CI also runs [evallint](https://github.com/RemleyGHooker/evallint) 0.8.8 on this repository's writeups with `--strict` (workflow `evallint.yml`), so a rate printed without its count, or a cited file that does not exist, fails the build. It reported nothing when added on Dec 25.

The tests run Inspect's mock model, which fetches a tokenizer file from the network the first time.

MIT license.
