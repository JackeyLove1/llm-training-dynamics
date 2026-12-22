"""Run the actual examples in a temporary directory without modifying chart data."""
from pathlib import Path
import csv
import io
import json
import os
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
examples = root / "examples"
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
sources = "\n".join(p.read_text() for p in [*root.glob("chapters/*/*.md"), root/"lab.md"])
count = 0

with tempfile.TemporaryDirectory() as tmp:
    def run(src, *args):
        script = Path(tmp) / src.name
        script.write_bytes(src.read_bytes())
        result = subprocess.run([sys.executable, str(script), *args], cwd=tmp,
                                env=env, text=True, stdout=subprocess.PIPE, check=True)
        print("✓", src.name, *args, flush=True)
        return result.stdout

    for src in sorted(examples.glob("*.py")):
        assert "<<< @/examples/" + src.name in sources, src
        count += 1
        if src.name == "grokking.py":
            for seed in (42, 7, 123):
                for control in (False, True):
                    stem = "control" if control else "grokking"
                    filename = stem + ("" if seed == 42 else "-" + str(seed)) + ".json"
                    expected = json.loads((examples/filename).read_text())
                    assert [row[0] for row in expected] == list(range(0, 12001, 20))
                    first = lambda c: next((row[0] for row in expected if row[c] >= .95), None)
                    assert first(2) == 40
                    assert first(4) == (None if control else {42:9580, 7:8460, 123:7260}[seed])
                    output = run(src, "--seed", str(seed), *(["--control"] if control else []))
                    if control:
                        both = int(output.split("both seen: ")[-1].split()[0])
                        assert both >= 430, "unexpected behavior on wrong predictions"
                        baseline = float(output.split("uniform wrong baseline: ")[-1])
                        assert .24 < baseline < .26
                    got = json.loads((Path(tmp)/filename).read_text())
                    assert got[0][0] == 0 and got[-1][0] == 12000
                    assert got[25][2] > .95 and got[25][4] < .25
                    assert (got[-1][4] < .25 if control else got[-1][4] > .90)
                    if os.getenv("STRICT_REPLAY") == "1":
                        assert got == expected, filename
                        if control:
                            assert both == {42: 462, 7: 466, 123: 469}[seed]
                    print("  matches baseline exactly:", got == expected)
        elif src.name == "tiny_lm.py":
            results = []
            for warmup in (20, 0):
                output = run(src, "--warmup", str(warmup))
                rows = list(csv.DictReader(io.StringIO(output.split("\n", 1)[1])))
                assert int(rows[-1]["tokens"]) == 70400
                assert float(rows[-1]["probe_after"]) < .15
                results.append(rows)
            assert results[0][0]["train_before"] == results[1][0]["train_before"]
            ratio = float(results[1][0]["relative_update"]) / float(results[0][0]["relative_update"])
            assert 19 < ratio < 21
        else:
            run(src)
print(f"{count} example files checked.")
