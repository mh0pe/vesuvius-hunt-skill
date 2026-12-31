"""Offline smoke test. Generate and discard unrelated synthetic letter sequences."""
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from rowsearch import AB


class LocalTest(unittest.TestCase):
    def test_synthetic(self):
        rng = random.Random(3)
        seq = "".join(rng.choices(AB, k=1600))
        script = Path(__file__).resolve().parent

        def run(name, *args):
            subprocess.run([sys.executable, "-B", str(script / name), *args], check=True)

        def slots(start):
            return [dict(x=i * 3, p={c: 1.0}) for i, c in enumerate(seq[start:start + 8])]

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            docs, index, rows, out = d / "docs", d / "index", d / "rows", d / "out"
            docs.write_text("\n".join(json.dumps(dict(source=s, text=t)) for s, t in (
                ("general", seq[1000:]), ("papyrus", seq[:1000]))))
            rows.write_text(json.dumps(dict(rows=[
                dict(slots=slots(20), mirrored=slots(250)),
                dict(slots=slots(40))])))
            run("prepare.py", "--jsonl", docs, index)
            run("context.py", rows, out, "--index", index, "--all")
            for name, offset in (("r0", 20), ("r0-mirror", 250), ("r1", 40), ("joint", 20)):
                result = json.loads((out / (name + ".json")).read_text())
                self.assertEqual(result["best_all"][0], [0.0, offset, 0, offset])
                self.assertEqual(result["shuffles"][0], 200)


if __name__ == "__main__":
    unittest.main()
