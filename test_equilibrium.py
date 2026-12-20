import json
import math
import unittest

from benchmark import run_cases
from equilibrium import find_equilibrium


class TestEquilibrium(unittest.TestCase):
    def test_find_equilibrium_valid(self):
        sol = find_equilibrium(
            (-1, -1, 1, 1), (1, 1, 0, 0), 0.0, math.log(4.0), lambda y: [1.0] * len(y)
        )
        self.assertAlmostEqual(sol.extent, 2 / 3, places=7)
        self.assertLess(abs(sol.log_residual), 1e-8)

    def test_find_equilibrium_invalid_feed(self):
        with self.assertRaises(ValueError):
            find_equilibrium(
                (-1, -1, 1, 1),
                (-1, 1, 0, 0),
                0.0,
                math.log(4.0),
                lambda y: [1.0] * len(y),
            )

    def test_run_cases(self):
        for source in ("thermo", "nist"):
            rows = run_cases(source)
            self.assertEqual(len(rows), 21)
            self.assertEqual(sum(row["case"] == "ammonia" for row in rows), 12)
            for row in rows:
                self.assertLess(abs(row["log_residual"]), 1e-8)
                self.assertAlmostEqual(
                    sum(json.loads(row["mole_fractions"])), 1.0, places=7
                )
                feed = json.loads(row["feed_moles"])
                stoich = json.loads(row["stoichiometry"])
                outlet = json.loads(row["outlet_moles"])
                for n0, nu, n_out in zip(feed, stoich, outlet):
                    self.assertAlmostEqual(n_out, n0 + nu * row["extent"], places=7)


if __name__ == "__main__":
    unittest.main()
