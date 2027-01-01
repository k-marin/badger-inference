import tempfile
import unittest
from pathlib import Path

from tools.agent_suite import score, verify


class AgentSuite(unittest.TestCase):
    def test_portable_workspace(self):
        with tempfile.TemporaryDirectory(prefix="benchmark path ") as tmp:
            for case in score.CASES:
                with self.subTest(case=case):
                    work = verify.prepare(case, Path(tmp))
                    if case == "subscription":
                        self.assertEqual(work.name, "pricing-page")
                        self.assertEqual(list(work.iterdir()), [])
                        path = verify.PROMPTS.parent / "benchmark-pricing-page.txt"
                        self.assertEqual(path.read_bytes(), path.with_suffix(".md").read_bytes())
                        verifier = "pricing/verify.cjs"
                    else:
                        path = verify.PROMPTS / (case + ".txt")
                        verifier = "agent_suite/verify.py"
                        self.assertEqual({p.name for p in work.iterdir()}, set(verify.casespec(case)[0]))
                    relative = "../tools/" + verifier
                    self.assertIn('"' + relative + '"', path.read_text())
                    self.assertTrue((work / relative).samefile(verify.HERE.parent / verifier))

    def test_case_contract(self):
        self.assertEqual(set(score.CASES) - {"subscription"}, set(verify.CASES))
        for case in verify.CASES:
            prompt = (verify.PROMPTS / (case + ".txt")).read_text()
            self.assertEqual(prompt.count("tools/agent_suite/verify.py"), 1)
            self.assertIn("--retry", prompt)
            fixture, spec = verify.casespec(case)
            self.assertEqual(len(spec["prompt_sha256"]), 64)
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                for name, data in fixture.items():
                    (p / name).write_bytes(data)
                (p / "extra").write_text("unexpected")
                with self.assertRaisesRegex(ValueError, "expected only"):
                    verify.check(case, p)

    def test_sql_negative_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "schema.sql").write_bytes(verify.casespec("sql-retention")[0]["schema.sql"])
            (p / "retention.sql").write_text("SELECT 1 cohort,2 signups,3 retained,4 retention_pct")
            with self.assertRaisesRegex(ValueError, "cohort mismatch"):
                verify.check("sql-retention", p)
            (p / "schema.sql").write_text("")
            with self.assertRaisesRegex(ValueError, "protected"):
                verify.check("sql-retention", p)

    def test_scoring(self):
        rows = [dict(row, seconds=10 if row["engine"] == "badger" else 20,
                     approval_seconds=1, result="PASS", evidence="fixture")
                for row in score.template(2)]
        self.assertEqual(len(rows), 20)
        for case in score.CASES:
            engines = [r["engine"] for r in rows if r["case"] == case]
            self.assertEqual(engines, engines[::-1])
            self.assertNotEqual(engines[0], engines[2])
        self.assertIn("2.000×", score.summarize(rows))
        rows[0]["result"] = "INCOMPLETE"
        report = score.summarize(rows)
        self.assertIn("withheld", report)
        self.assertIn("INCOMPLETE 1", report)
        for bad in [rows[:-1], rows + rows[:1], [dict(rows[0], seconds="nan")] + rows[1:]]:
            with self.assertRaises(ValueError):
                score.summarize(bad)
