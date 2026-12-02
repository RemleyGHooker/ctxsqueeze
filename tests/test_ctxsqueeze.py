import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from ctxsqueeze import build_report, compress_text, squeezed, wilson_interval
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
        self.assertEqual(compress_text("one line", "head", 0.1), "one line")
        self.assertEqual(compress_text("", "tail", 0.5), "")
        self.assertEqual(compress_text(TEXT, "head", 1.0), TEXT)
        with self.assertRaises(ValueError):
            compress_text(TEXT, "head", 0)
        with self.assertRaises(ValueError):
            compress_text(TEXT, "bogus")
        with self.assertRaises(ValueError):
            compress_text(TEXT, "llm_summary")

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

    def test_empty_dir(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("No ctxsqueeze logs found", build_report(d))


if __name__ == "__main__":
    unittest.main()
