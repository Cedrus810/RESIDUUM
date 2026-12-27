import json
import tempfile
import unittest

import app_table as a


def run(seconds, energy=-1.0, cycles=11, rc=0):
    return a.Run(f"first: SCF E = 5 Ha, 3 cycles, 99 s\nsecond: SCF E = {energy!r} Ha, {cycles} cycles, "
                 f"{seconds} s\nstatus rc={rc} peak_mib=2048\n")


def row(text, method):
    return next(l for l in text.splitlines() if f"| {method} |" in l)


class AppTable(unittest.TestCase):
    def test_real_lines(self):
        r = a.Run("second: SCF E = -1216.869949766121 Ha, 11 cycles, 6.42 s\n"
                  "second: MP2 correlation = -4.546974053683 Ha, 10.87 s\nstatus rc=0 peak_mib=5\n")
        self.assertEqual(r.values, {"SCF E": (-1216.869949766121, 11, 6.42),
                                    "MP2 correlation": (-4.546974053683, None, 10.87)})

    def test_speed_against_the_faster_native(self):
        t = a.table({"native@cutensor": [run(6), run(6.2)], "native@cupy": [run(8), run(8.1)],
                     "residuum@cutensor": [run(3), run(3.1)], "emulated-eager@cutensor": [run(6.1), run(7)]})
        self.assertIn("2.00×", row(t, "residuum@cutensor"))
        self.assertIn("未分出胜负", row(t, "emulated-eager@cutensor"))
        self.assertIn("0.76×", row(t, "native@cupy"))

    def test_equal_times_are_undecided(self):
        t = a.table({"native@cutensor": [run(6)], "residuum@cutensor": [run(6)]})
        self.assertIn("未分出胜负", row(t, "residuum@cutensor"))

    def test_worse_energy_and_cycles(self):
        t = a.table({"native@cutensor": [run(6)], "gemmul8-15@cutensor": [run(3, -1 + 1e-9, 14)],
                     "gemmul8-20@cutensor": [run(3, -1 + 2e-11)]})
        self.assertIn("变差", row(t, "gemmul8-15@cutensor"))
        self.assertIn("与原生不同", row(t, "gemmul8-15@cutensor"))
        self.assertNotIn("变差", row(t, "gemmul8-20@cutensor"))

    def test_failures_stay_visible(self):
        t = a.table({"native@cutensor": [run(6)], "native@cupy": [a.Run("status rc=1 peak_mib=0")],
                     "residuum@cutensor": [run(3), a.Run("status rc=124 peak_mib=0")]})
        self.assertIn("0/1，rc=[1]", row(t, "native@cupy"))
        self.assertIn("| 1/2 |", row(t, "residuum@cutensor"))

    def test_time_by_reason(self):
        def call(path, why, total, **stages):
            return json.dumps({"path": path, "why": why, "moduli": 20, "repaired": 0,
                               "ms": {**stages, "total": total}})
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
            print(call("emulated", "", 6000, multiply=4500, scan=1500),
                  call("native", "not provable", 3000, native=3000),
                  call("native", "small problem", 1000, native=1000),
                  json.dumps({"path": "cublas", "why": "graph capture"}), sep="\n", file=f, flush=True)
            text = a.calls(f.name)
        self.assertIn("模拟 6.00 秒（60%），not provable 3.00 秒（30%），small problem 1.00 秒（10%）", text)
        self.assertIn("multiply 4.50 秒（75%），scan 1.50 秒（25%）", text)


if __name__ == "__main__":
    unittest.main()
