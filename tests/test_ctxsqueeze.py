import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from ctxsqueeze import build_report, build_report_data, compress_text, split_context, squeezed, sweep, wilson_interval
from ctxsqueeze.report import collect

TEXT = "\n".join(f"line {i}" for i in range(20))


def reading_model():
    """A fake model that answers only if the access code is still in its context."""

    def respond(input, tools, tool_choice, config):
        text = "\n".join(m.text for m in input)
        if "Summarize the following" in text:
            found = re.search(r"Note: the access code is [\w-]+\.", text)
            return ModelOutput.from_content("mockllm/model", found.group(0) if found else "Routine logs.")
        found = re.search(r"access code is ([\w-]+)\.", text)
        return ModelOutput.from_content("mockllm/model", found.group(1) if found else "I cannot find it.")

    return get_model("mockllm/model", custom_outputs=respond)


class CompressTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(compress_text(TEXT, "none"), TEXT)
        head = compress_text(TEXT, "head", 0.25).splitlines()
        self.assertEqual(head[:5], [f"line {i}" for i in range(5)])
        self.assertEqual(head[-1], "[... 15 lines omitted ...]")
        tail = compress_text(TEXT, "tail", 0.25).splitlines()
        self.assertEqual(tail[1:], [f"line {i}" for i in range(15, 20)])
        mid = compress_text(TEXT, "middle", 0.2).splitlines()
        self.assertEqual(mid[1:-1], [f"line {i}" for i in range(8, 12)])
        ends = compress_text(TEXT, "ends", 0.2).splitlines()
        self.assertEqual(ends, ["line 0", "line 1", "[... 16 lines omitted ...]", "line 18", "line 19"])

    def test_edges(self):
        self.assertEqual(compress_text("one line", "head", 0.1, unit="lines"), "one line")
        self.assertEqual(compress_text("", "tail", 0.5), "")
        self.assertEqual(compress_text(TEXT, "head", 1.0), TEXT)
        with self.assertRaises(ValueError):
            compress_text(TEXT, "head", 0)
        with self.assertRaises(ValueError):
            compress_text(TEXT, "bogus")
        with self.assertRaises(ValueError):
            compress_text(TEXT, "llm_summary")

    def test_word_unit(self):
        para = " ".join(f"w{i}" for i in range(20))
        self.assertEqual(compress_text(para, "head", 0.25), "w0 w1 w2 w3 w4 [... 15 words omitted ...]")
        self.assertEqual(compress_text(para, "tail", 0.25), "[... 15 words omitted ...] w15 w16 w17 w18 w19")
        self.assertEqual(compress_text(para, "ends", 0.2), "w0 w1 [... 16 words omitted ...] w18 w19")
        self.assertEqual(compress_text(para, "head", 0.25, unit="lines"), para)  # one line: nothing to drop
        self.assertIn("words omitted", compress_text(TEXT, "head", 0.25, unit="words"))
        with self.assertRaises(ValueError):
            compress_text(para, "head", 0.25, unit="tokens")

    def test_auto_unit_threshold(self):
        three = "a b c d\ne f g h\ni j k l"
        four = three + "\nm n o p"
        self.assertIn("words omitted", compress_text(three, "head", 0.5))
        self.assertIn("lines omitted", compress_text(four, "head", 0.5))

    def test_split_context(self):
        self.assertEqual(split_context("a\nb\nQ?", 1), ("a\nb", "Q?"))
        self.assertEqual(split_context("a\nb\nQ?", 0), ("a\nb\nQ?", ""))
        self.assertEqual(split_context("Fact one. Fact two. What is it?", 1), ("Fact one. Fact two.", "What is it?"))
        self.assertEqual(split_context("Just one sentence", 1), ("Just one sentence", ""))

    def test_wilson(self):
        lo, hi = wilson_interval(1, 6)
        self.assertAlmostEqual(lo, 0.0301, places=3)
        self.assertAlmostEqual(hi, 0.5635, places=3)
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))


class EndToEndTests(unittest.TestCase):
    def test_eval_and_report(self):
        from needle import needle_base

        with tempfile.TemporaryDirectory() as d:
            tasks = [
                squeezed(needle_base, "none"),
                squeezed(needle_base, "head", keep=0.25),
                squeezed(needle_base, "tail", keep=0.25),
                squeezed(needle_base, "llm_summary", keep=0.25),
            ]
            logs = inspect_eval(
                tasks, model=reading_model(), model_roles={"compressor": reading_model()}, log_dir=d, display="none"
            )
            self.assertTrue(all(log.status == "success" for log in logs))

            head_log = next(log for log in logs if log.eval.task.endswith("head@0.25"))
            sample = head_log.samples[0]
            self.assertEqual(sample.metadata["ctxsqueeze"]["mode"], "head")
            self.assertLess(sample.metadata["ctxsqueeze"]["compressed_chars"], sample.metadata["ctxsqueeze"]["original_chars"])

            self.assertTrue(sample.messages[0].text.endswith("Reply with the code only."))

            counts = collect(d, group_by="category")["counts"]
            self.assertEqual(counts["fact_at_start"]["none"], [6, 6])
            self.assertEqual(counts["fact_at_start"]["head@0.25"], [6, 6])
            self.assertEqual(counts["fact_at_end"]["head@0.25"], [0, 6])
            self.assertEqual(counts["fact_at_start"]["tail@0.25"], [0, 6])
            self.assertEqual(counts["fact_at_middle"]["llm_summary@0.25"], [6, 6])

            report = build_report(d, group_by="category")
            self.assertIn("| fact_at_end | 6/6 1.00", report)
            self.assertIn("**fact_at_end** under `head@0.25`: 0/6 vs baseline 6/6", report)
            self.assertNotIn("**fact_at_start** under `head@0.25`", report)
            self.assertIn("Small samples (n < 30)", report)

            data = build_report_data(d, group_by="category")
            json.dumps(data)  # must be serializable as is
            self.assertEqual(data["conditions"][0], "none")
            self.assertTrue(data["has_baseline"])
            self.assertEqual(len(data["cells"]), 12)
            cell = next(c for c in data["cells"] if c["group"] == "fact_at_end" and c["condition"] == "head@0.25")
            self.assertEqual((cell["k"], cell["n"], cell["baseline_k"], cell["baseline_n"]), (0, 6, 6, 6))
            self.assertTrue(cell["drop"] and cell["small_sample"])
            self.assertEqual(sorted((c["group"], c["condition"]) for c in data["drops"]), [
                ("fact_at_end", "head@0.25"), ("fact_at_middle", "head@0.25"),
                ("fact_at_middle", "tail@0.25"), ("fact_at_start", "tail@0.25"),
            ])
            self.assertEqual(len(data["runs"]), 4)

            # survival: was the needed text (here the target code) still in the prompt?
            self.assertEqual((cell["kept_n"], cell["cut_n"], cell["cut_k"]), (0, 6, 0))
            self.assertTrue(cell["decided_by_compression"])
            start = next(c for c in data["cells"] if c["group"] == "fact_at_start" and c["condition"] == "head@0.25")
            self.assertEqual((start["kept_k"], start["kept_n"], start["cut_n"]), (6, 6, 0))
            self.assertFalse(start["decided_by_compression"])
            summ = next(c for c in data["cells"] if c["group"] == "fact_at_middle" and c["condition"] == "llm_summary@0.25")
            self.assertEqual((summ["kept_k"], summ["kept_n"]), (6, 6))  # the scripted summary quotes the fact
            base_cell = next(c for c in data["cells"] if c["group"] == "fact_at_end" and c["condition"] == "none")
            self.assertEqual((base_cell["kept_n"], base_cell["cut_n"]), (6, 0))
            self.assertFalse(base_cell["decided_by_compression"])
            self.assertIn("## Was the needed text still in the prompt?", report)
            self.assertIn("| fact_at_end | head@0.25 | 0/6 | - | 6/6 | 0/6 |", report)
            self.assertIn("- fact_at_end under `head@0.25`", report)
            self.assertIn("Do not report it as a model result.", report)
            by_id = {smp.id: smp.metadata["ctxsqueeze"] for smp in head_log.samples}
            self.assertEqual((by_id["start-0"]["needed_in_original"], by_id["start-0"]["needed_survived"]), (True, True))
            self.assertEqual(by_id["end-0"]["needed_survived"], False)

            cli = subprocess.run([sys.executable, "-m", "ctxsqueeze.cli", "report", d, "--group-by", "category",
                                  "--format", "json"], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(cli.stdout)["cells"], json.loads(json.dumps(data))["cells"])

            import csv as csvmod
            import io
            from ctxsqueeze import build_report_csv
            rows = list(csvmod.DictReader(io.StringIO(build_report_csv(d, group_by="category"))))
            self.assertEqual(len(rows), 12)
            base = next(r for r in rows if r["group"] == "fact_at_end" and r["condition"] == "none")
            self.assertEqual((base["mode"], base["keep"], base["k"], base["n"], base["rate"]), ("none", "1", "6", "6", "1.0000"))
            row = next(r for r in rows if r["group"] == "fact_at_end" and r["condition"] == "head@0.25")
            self.assertEqual((row["mode"], row["keep"], row["k"], row["rate"], row["drop"], row["baseline_n"]),
                             ("head", "0.25", "0", "0.0000", "True", "6"))
            cli_csv = subprocess.run([sys.executable, "-m", "ctxsqueeze.cli", "report", d, "--group-by", "category",
                                      "--format", "csv"], capture_output=True, text=True, check=True)
            self.assertTrue(cli_csv.stdout.startswith("group,condition,mode,keep,k,n,rate,ci_low,ci_high,"))

    def test_two_hop_needs_both_facts(self):
        from two_hop import two_hop_base

        def respond(input, tools, tool_choice, config):
            """Answers only when it can follow both hops; never guesses from one visible code."""
            text = "\n".join(m.text for m in input)
            room = re.search(r"archive is kept in room (\w+)\.", text)
            code = re.search(rf"door code for room {room.group(1)} is (\d+)\.", text) if room else None
            return ModelOutput.from_content("mockllm/model", code.group(1) if code else "I cannot tell.")

        with tempfile.TemporaryDirectory() as d:
            tasks = [squeezed(two_hop_base, m, keep=0.25) for m in ("none", "head", "tail", "ends")]
            logs = inspect_eval(tasks, model=get_model("mockllm/model", custom_outputs=respond), log_dir=d, display="none")
            self.assertTrue(all(log.status == "success" for log in logs))
            counts = collect(d, group_by="category")["counts"]
            expected = {
                "both_at_start": {"none": 6, "head@0.25": 6, "tail@0.25": 0, "ends@0.25": 6},
                "both_at_end": {"none": 6, "head@0.25": 0, "tail@0.25": 6, "ends@0.25": 6},
                "split": {"none": 6, "head@0.25": 0, "tail@0.25": 0, "ends@0.25": 6},
            }
            for group, by_condition in expected.items():
                for condition, k in by_condition.items():
                    self.assertEqual(counts[group][condition], [k, 6], (group, condition))

    def test_sweep_gives_a_curve(self):
        from needle import needle_base

        with self.assertRaises(ValueError):
            sweep(needle_base, "none")
        with self.assertRaises(ValueError):
            sweep(needle_base, "head", keeps=(0.5, 1.5))
        self.assertEqual(len(sweep(needle_base, "head", keeps=(0.5, 0.5), baseline=False)), 1)

        tasks = sweep(needle_base, "head", keeps=(0.1, 0.9, 0.6, 0.25))
        self.assertEqual([t.name for t in tasks],
                         ["needle__none", "needle__head@0.9", "needle__head@0.6", "needle__head@0.25", "needle__head@0.1"])
        with tempfile.TemporaryDirectory() as d:
            logs = inspect_eval(tasks, model=reading_model(), log_dir=d, display="none")
            self.assertTrue(all(log.status == "success" for log in logs))
            data = build_report_data(d, group_by="category")
            self.assertEqual(data["conditions"], ["none", "head@0.9", "head@0.6", "head@0.25", "head@0.1"])
            by = {(c["group"], c["condition"]): c["k"] for c in data["cells"]}
            # 41 context lines: the fact sits at line 1, 20 or 39, so each position falls off at a different fraction
            self.assertEqual([by[("fact_at_start", c)] for c in data["conditions"]], [6, 6, 6, 6, 6])
            self.assertEqual([by[("fact_at_middle", c)] for c in data["conditions"]], [6, 6, 6, 0, 0])
            self.assertEqual([by[("fact_at_end", c)] for c in data["conditions"]], [6, 0, 0, 0, 0])

            from ctxsqueeze import build_report_csv
            from plot_sweep import load_curves, plot
            csv_path = Path(d) / "sweep.csv"
            csv_path.write_text(build_report_csv(d, group_by="category"), encoding="utf-8")
            mode, curves = load_curves(csv_path)
            self.assertEqual(mode, "head")
            self.assertEqual([p["keep"] for p in curves["fact_at_middle"]], [1.0, 0.9, 0.6, 0.25, 0.1])
            self.assertEqual([p["rate"] for p in curves["fact_at_middle"]], [1.0, 1.0, 1.0, 0.0, 0.0])
            self.assertTrue(all(p["small_sample"] for p in curves["fact_at_end"]))
            with self.assertRaises(ValueError):
                load_curves(csv_path, mode="tail")
            try:
                import matplotlib  # noqa: F401
            except ImportError:
                return
            png = plot(csv_path, Path(d) / "sweep.png")
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(png.stat().st_size, 5000)

    def test_first_run_script_writes_reports(self):
        from first_run import run

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "fr"
            written = run("mockllm/model", out, "head", (0.5, 0.25), display="none")
            names = {str(p.relative_to(out)) for p in written}
            self.assertTrue({"needle/report.md", "needle/report.csv", "two_hop/report.md", "two_hop/report.csv"} <= names)
            self.assertEqual(len((out / "needle" / "report.csv").read_text().splitlines()), 1 + 3 * 3)
            with self.assertRaises(SystemExit):  # refuses to mix a second run into the same logs
                run("mockllm/model", out, "head", (0.5,), display="none")

    def test_first_run_scattered_end_to_end(self):
        """The whole first-run path with --scattered, default fractions, scripted stand-in."""
        from first_run import DEFAULT_KEEPS, run

        def respond(input, tools, tool_choice, config):
            text = "\n".join(m.text for m in input)
            asked = re.search(r"access code for the ([\w ]+)\?", text)
            if asked:  # scattered: answer from the line for the place that was asked about
                found = [c for p, c in re.findall(r"access code for the ([\w ]+) is ([\w-]+)\.", text) if p == asked.group(1)]
            else:      # needle, two_hop
                found = re.findall(r"access code is ([\w-]+)\.", text)
            return ModelOutput.from_content("mockllm/model", found[0] if found else "I cannot find it.")

        self.assertEqual(DEFAULT_KEEPS, (0.75, 0.5, 0.25, 0.1))
        with tempfile.TemporaryDirectory() as d:
            # the default: head
            out = Path(d) / "head"
            model = get_model("mockllm/model", custom_outputs=respond)
            written = run(model, out, "head", DEFAULT_KEEPS, display="none", scattered=True)
            names = {str(p.relative_to(out)) for p in written}
            for ex in ("needle", "two_hop", "scattered"):
                self.assertTrue({f"{ex}/report.md", f"{ex}/report.csv"} <= names, ex)
            self.assertEqual(len((out / "scattered" / "report.csv").read_text().splitlines()), 1 + 3 * 5)
            report = (out / "scattered" / "report.md").read_text()
            self.assertIn("## Was the needed text still in the prompt?", report)
            self.assertNotIn("Decided by compression", report)
            self.assertIn("Decided by compression", (out / "needle" / "report.md").read_text())  # the fixed-position example is
            cells = [c for c in build_report_data(out / "scattered" / "logs", group_by="category")["cells"] if c["condition"] != "none"]
            self.assertEqual(len(cells), 12)
            self.assertTrue(all(c["kept_n"] >= 1 and c["kept_k"] == c["kept_n"] and c["cut_k"] == 0 for c in cells))
            self.assertTrue(all(c["kept_n"] == 1 for c in cells if c["condition"] == "head@0.1"))  # one sample: not a rate

            # the limit: at a tenth, tail removes the line from a whole category, and the report must say so
            out = Path(d) / "tail"
            model = get_model("mockllm/model", custom_outputs=respond)
            run(model, out, "tail", DEFAULT_KEEPS, display="none", scattered=True)
            report = (out / "scattered" / "report.md").read_text()
            self.assertIn("- distractors_0 under `tail@0.1`", report)
            self.assertNotIn("under `tail@0.25`", report)
            self.assertNotIn("under `tail@0.5`", report)

    def test_scattered_default_dataset_is_unchanged(self):
        """per_category defaults to 6 and the default dataset is the one 0.10.x shipped, byte for byte."""
        import hashlib
        from scattered import build_samples

        blob = "\x00".join(f"{s.input}|{s.target}|{s.id}" for s in build_samples(7))
        self.assertEqual(hashlib.sha256(blob.encode()).hexdigest(),
                         "942e6b4549d75b2e5f5ee4bd65241369460ef52780487b55506cb8e25b041c88")
        self.assertEqual([s.input for s in build_samples(7, 6)], [s.input for s in build_samples(7)])

    def test_scattered_more_samples_per_category(self):
        """With 12, 30 and the maximum per category: needed lines are unique, codes cannot be confused, and under
        head, tail and ends at 0.25, 0.5 and 0.75 every category keeps the line in some samples and loses it in others."""
        from scattered import ALL_CODES, ALL_PLACES, MAX_PER_CATEGORY, OTHER_CODES, OTHER_PLACES, build_samples

        self.assertEqual(len(set(ALL_PLACES)), len(ALL_PLACES))
        self.assertFalse(set(ALL_PLACES) & set(OTHER_PLACES))
        every_code = ALL_CODES + OTHER_CODES
        self.assertEqual(len(set(every_code)), len(every_code))
        self.assertFalse([(a, b) for a in every_code for b in every_code if a != b and a in b])  # includes() scorer
        with self.assertRaises(ValueError):
            build_samples(7, MAX_PER_CATEGORY + 1)
        with self.assertRaises(ValueError):
            build_samples(7, 0)
        for per in (12, 30, MAX_PER_CATEGORY):
            samples = build_samples(7, per)
            self.assertEqual(len(samples), 3 * per)
            self.assertEqual(len({s.id for s in samples}), 3 * per)
            for s in samples:
                needed = s.metadata["ctxsqueeze_needs"][0]
                self.assertEqual(s.input.split("\n").count(needed), 1)
                self.assertEqual(s.input.count(s.target), 1)
            for mode in ("head", "tail", "ends"):
                for keep in (0.25, 0.5, 0.75):
                    for cat in ("distractors_0", "distractors_1", "distractors_3"):
                        group = [s for s in samples if s.metadata["category"] == cat]
                        kept = 0
                        for s in group:
                            context, question = split_context(s.input)
                            kept += s.metadata["ctxsqueeze_needs"][0] in compress_text(context, mode, keep)
                        self.assertTrue(0 < kept < per, (per, mode, keep, cat, kept))

    def test_first_run_call_count(self):
        from first_run import DEFAULT_KEEPS, call_count

        self.assertEqual(call_count(DEFAULT_KEEPS), 180)
        self.assertEqual(call_count(DEFAULT_KEEPS, scattered=True), 270)
        self.assertEqual(call_count(DEFAULT_KEEPS, scattered=True, per_category=12), 360)
        self.assertEqual(call_count((0.5, 0.5)), 72)  # a repeated fraction is one run

    def test_readme_call_counts_match_first_run(self):
        """Docs, Dec 26: the call counts the README quotes are the ones first_run.py prints."""
        from first_run import DEFAULT_KEEPS, call_count

        readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
        base = call_count(DEFAULT_KEEPS)
        self.assertIn(f"({base} short model calls with the defaults", readme)
        self.assertIn(f"({call_count(DEFAULT_KEEPS, scattered=True) - base} more model calls with the default fractions", readme)
        self.assertIn(f"{call_count(DEFAULT_KEEPS, scattered=True, per_category=12) - base} more at 12 per category", readme)

    def test_single_paragraph_prompt_compresses_and_keeps_question(self):
        from inspect_ai import Task
        from inspect_ai.dataset import Sample
        from inspect_ai.scorer import includes
        from inspect_ai.solver import generate

        filler = " ".join(f"Entry {i} was routine." for i in range(30))
        prompt = f"Note: the access code is amber-41. {filler} What is the access code?"

        def base() -> Task:
            return Task(dataset=[Sample(input=prompt, target="amber-41", metadata={"category": "para"})],
                        solver=generate(), scorer=includes(), name="para")

        with tempfile.TemporaryDirectory() as d:
            logs = inspect_eval([squeezed(base, "tail", keep=0.2)], model=reading_model(), log_dir=d, display="none")
            sample = logs[0].samples[0]
            text = sample.messages[0].text
            self.assertEqual(sample.metadata["ctxsqueeze"]["unit"], "words")
            self.assertTrue(text.endswith("What is the access code?"))
            self.assertIn("words omitted", text)
            self.assertNotIn("amber-41", text)
            self.assertLess(len(text), len(prompt) / 2)

    def test_survival_helpers(self):
        from ctxsqueeze.solver import needed_text, survival

        self.assertEqual(needed_text({}, "amber-41"), ["amber-41"])
        self.assertEqual(needed_text({"ctxsqueeze_needs": "fact a"}, "x"), ["fact a"])
        self.assertEqual(needed_text({"ctxsqueeze_needs": ["a", "", "b"]}, "x"), ["a", "b"])
        self.assertEqual(needed_text({}, ""), [])
        self.assertEqual(survival([], "abc", "a"), (None, None))
        self.assertEqual(survival(["b"], "abc", "ab"), (True, True))
        self.assertEqual(survival(["b", "c"], "abc", "ab"), (True, False))  # all must survive
        self.assertEqual(survival(["z"], "abc", "ab"), (False, None))  # never there: not compression's doing

    def test_guessing_model_shows_up_as_correct_when_cut(self):
        """A model that answers without the fact is visible: correct although the text was cut."""
        from needle import needle_base

        def respond(input, tools, tool_choice, config):
            return ModelOutput.from_content("mockllm/model", "amber-41")  # always the first code

        with tempfile.TemporaryDirectory() as d:
            inspect_eval([squeezed(needle_base, "none"), squeezed(needle_base, "head", keep=0.25)],
                         model=get_model("mockllm/model", custom_outputs=respond), log_dir=d, display="none")
            data = build_report_data(d, group_by="category")
            cell = next(c for c in data["cells"] if c["group"] == "fact_at_end" and c["condition"] == "head@0.25")
            self.assertEqual((cell["cut_n"], cell["cut_k"]), (6, 1))
            report = build_report(d, group_by="category")
            self.assertIn("| fact_at_end | head@0.25 | 0/6 | - | 6/6 | 1/6 |", report)
            # "correct when kept" carries its interval; a cell with nothing kept has none
            self.assertIn("| fact_at_start | head@0.25 | 6/6 | 1/6 [0.03, 0.56] | 0/6 | - |", report)
            self.assertIn("In 1 of 1 rows with any text kept, fewer than 30 samples kept it.", report)
            self.assertNotIn("fewer than 2 samples kept it", build_report(d, group_by="category", min_n=2))
            self.assertIsNone(cell["kept_ci_low"])
            start = next(c for c in data["cells"] if c["group"] == "fact_at_start" and c["condition"] == "head@0.25")
            self.assertEqual((start["kept_ci_low"], start["kept_ci_high"]), wilson_interval(1, 6))
            import csv, io
            from ctxsqueeze import build_report_csv
            rows = list(csv.DictReader(io.StringIO(build_report_csv(d, group_by="category"))))
            by = {(r["group"], r["condition"]): r for r in rows}
            self.assertEqual(by[("fact_at_end", "head@0.25")]["kept_ci_low"], "")
            self.assertEqual((by[("fact_at_start", "head@0.25")]["kept_ci_low"], by[("fact_at_start", "head@0.25")]["kept_ci_high"]),
                             ("0.0301", "0.5635"))
            self.assertEqual(list(rows[0])[-2:], ["kept_ci_low", "kept_ci_high"])  # appended, so older readers keep working

    def test_two_hop_marks_both_facts_as_needed(self):
        from two_hop import two_hop_base

        sample = next(s for s in two_hop_base().dataset if s.id == "split-0")
        needs = sample.metadata["ctxsqueeze_needs"]
        self.assertEqual(len(needs), 2)
        self.assertTrue(all(n in sample.input for n in needs))

    def test_scattered_seed_is_used_recorded_and_repeatable(self):
        from scattered import DEFAULT_SEED, build_samples

        a, again, other = build_samples(7), build_samples(7), build_samples(8)
        self.assertEqual(DEFAULT_SEED, 7)
        self.assertEqual(len(a), 18)  # first_run.py counts on 18 samples per example
        self.assertEqual([s.input for s in a], [s.input for s in again])           # one seed repeats exactly
        self.assertNotEqual([s.metadata["needed_position"] for s in a],
                            [s.metadata["needed_position"] for s in other])        # another seed moves the lines
        for s in a:
            self.assertEqual(s.metadata["seed"], 7)
            needed = s.metadata["ctxsqueeze_needs"][0]
            lines = s.input.split("\n")
            self.assertEqual(lines.count(needed), 1)
            self.assertAlmostEqual(lines.index(needed) / (len(lines) - 2), s.metadata["needed_position"], places=3)
            self.assertIn(s.target, needed)
            n = int(s.metadata["category"].split("_")[1])
            self.assertEqual(sum(l.startswith("Note: the access code for") for l in lines), n + 1)
        # position is spread inside every category, so position and category are not the same variable
        for cat in ("distractors_0", "distractors_1", "distractors_3"):
            pos = sorted(s.metadata["needed_position"] for s in a if s.metadata["category"] == cat)
            self.assertLess(pos[0], 0.2)
            self.assertGreater(pos[-1], 0.8)

    def test_scattered_is_never_decided_by_compression(self):
        """Under head, tail and ends, every category keeps the needed line in some samples and loses it in others."""
        from scattered import build_samples, scattered_base

        def place_reader(careful: bool):
            def respond(input, tools, tool_choice, config):
                text = "\n".join(m.text for m in input)
                asked = re.search(r"access code for the ([\w ]+)\?", text).group(1)
                notes = re.findall(r"access code for the ([\w ]+) is ([\w-]+)\.", text)
                if careful:
                    found = [code for place, code in notes if place == asked]
                else:
                    found = [code for _, code in notes]  # grabs the first note it sees, whichever place it is for
                return ModelOutput.from_content("mockllm/model", found[0] if found else "I cannot find it.")
            return get_model("mockllm/model", custom_outputs=respond)

        for seed in (7, 8, 9):
            self.assertEqual(len(build_samples(seed)), 18)
        results = {}
        for careful in (True, False):
            with tempfile.TemporaryDirectory() as d:
                tasks = [squeezed(scattered_base, "none")] + [squeezed(scattered_base, m, keep=k)
                                                              for m in ("head", "tail", "ends") for k in (0.25, 0.5, 0.75)]
                logs = inspect_eval(tasks, model=place_reader(careful), log_dir=d, display="none")
                self.assertTrue(all(log.status == "success" for log in logs))
                data = build_report_data(d, group_by="category")
                compressed = [c for c in data["cells"] if c["condition"] != "none"]
                self.assertEqual(len(compressed), 27)  # 3 categories x 9 conditions
                for c in compressed:
                    self.assertGreater(c["kept_n"], 0, c)
                    self.assertGreater(c["cut_n"], 0, c)
                    self.assertEqual(c["kept_n"] + c["cut_n"], 6)
                    self.assertFalse(c["decided_by_compression"])
                    self.assertEqual(c["cut_k"], 0 if careful else c["cut_k"])
                results[careful] = {(c["group"], c["condition"]): (c["kept_k"], c["kept_n"]) for c in compressed}
                self.assertNotIn("Decided by compression", build_report(d, group_by="category"))
        # a careful reader is right whenever the line is there; a careless one is not, once look-alikes are present
        self.assertTrue(all(k == n for k, n in results[True].values()))
        self.assertTrue(all(k == n for (group, _), (k, n) in results[False].items() if group == "distractors_0"))
        self.assertTrue(any(k < n for (group, _), (k, n) in results[False].items() if group == "distractors_3"))

    def test_empty_dir(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("No ctxsqueeze logs found", build_report(d))
            self.assertEqual(build_report_data(d)["cells"], [])


    def test_cli_fails_with_a_reason_when_there_is_nothing_to_report(self):
        """0.12.1: an empty report used to exit 0 (and, for a mistyped --scorer, print an empty table saying 'no drops')."""
        def cli(*args):
            return subprocess.run([sys.executable, "-m", "ctxsqueeze.cli", "report", *args], capture_output=True, text=True)
        with tempfile.TemporaryDirectory() as empty:
            for fmt in ("markdown", "json", "csv"):
                r = cli(empty, "--format", fmt)
                self.assertEqual(r.returncode, 1, fmt)
                self.assertEqual(r.stdout, "")
                self.assertIn("No ctxsqueeze logs found", r.stderr)
        from needle import needle_base
        with tempfile.TemporaryDirectory() as d:
            inspect_eval([squeezed(needle_base, "none"), squeezed(needle_base, "head", keep=0.25)],
                         model=reading_model(), log_dir=d, display="none")
            for fmt in ("markdown", "json", "csv"):
                r = cli(d, "--scorer", "nope", "--format", fmt)
                self.assertEqual(r.returncode, 1, fmt)
                self.assertEqual(r.stdout, "")
                self.assertIn("No sample has a score named `nope`", r.stderr)
                self.assertIn("includes", r.stderr)  # names the scorer that is there
            self.assertIn("No sample has a score named `nope`", build_report(d, scorer="nope"))
            self.assertEqual(build_report_data(d)["scorers"], ["includes"])
            ok = cli(d, "--scorer", "includes", "--group-by", "category", "--min-n", "3")
            self.assertEqual(ok.returncode, 0)
            self.assertIn("| fact_at_start |", ok.stdout)
            self.assertNotIn("Small samples", ok.stdout)  # 6 per cell is not small when --min-n is 3
            out = Path(d) / "r.md"
            wrote = cli(d, "--group-by", "category", "-o", str(out))
            self.assertEqual(wrote.returncode, 0)
            self.assertIn("Wrote", wrote.stdout)
            self.assertIn("| fact_at_start |", out.read_text())


class VersionFlagTest(unittest.TestCase):
    def test_version_flag(self):
        from ctxsqueeze import __version__
        r = subprocess.run([sys.executable, "-m", "ctxsqueeze.cli", "--version"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), f"ctxsqueeze {__version__}")


if __name__ == "__main__":
    unittest.main()


class ReadmeOptionsTest(unittest.TestCase):
    """Docs, Dec 18: every option the three commands print in --help is in the README."""

    REPO = Path(__file__).resolve().parent.parent

    def _help(self, *cmd):
        import os, re, subprocess, sys
        env = {**os.environ, "PYTHONPATH": str(self.REPO / "src")}
        r = subprocess.run([sys.executable, *cmd, "--help"], capture_output=True, text=True, env=env, cwd=self.REPO)
        self.assertEqual(r.returncode, 0, r.stderr)
        return set(re.findall(r"(?<![\w-])(--[a-z][a-z-]+|-[a-z])\b", r.stdout)) - {"--help", "-h"}

    def test_every_help_option_is_in_the_readme(self):
        import re
        readme = (self.REPO / "README.md").read_text(encoding="utf-8")
        in_code = set(re.findall(r"`(-{1,2}[a-z][a-z-]*)", readme))
        for cmd in (["-m", "ctxsqueeze.cli", "report"], ["examples/first_run.py"], ["examples/plot_sweep.py"]):
            opts = self._help(*cmd)
            self.assertTrue(opts, cmd)
            self.assertEqual(opts - in_code, set(), cmd)
