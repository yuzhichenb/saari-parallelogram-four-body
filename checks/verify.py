"""Replay the certificates accompanying the manuscript, using files in this directory tree."""
import argparse
import gzip
import json
import math
from fractions import Fraction
from pathlib import Path

from cubic_norm import cubic_specialization
from elimination import exact_eliminant
from jet_certificates import Interval, old_roots, ordinary_jets, shear_root
from newton_norm import exact_fiber
from oblique_box import split_box_certificate
from physical_tests import dynamics, stress_test
from power_branches import one_exponent
from weighted_shape import symbolic_checks

DATA = Path(__file__).resolve().parent.parent / "data"


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def verify_witness(row):
    frame, sign = row["frame"], row["quadratic_sign"]
    left, right = map(Fraction, row["t_bracket"])
    assert right - left == Fraction(1, 10**18)
    endpoint_signs = []
    for x, enclosure in zip((left, right), row["endpoint_I6_enclosures"], strict=True):
        point = Interval.enclose(x)
        z = shear_root(point, frame, sign)
        values, _ = ordinary_jets(point, z, frame, 6)
        assert values[6].bounds(30) == enclosure
        endpoint_signs.append(values[6].sign())
    assert endpoint_signs == row["endpoint_I6_signs"] and math.prod(endpoint_signs) == -1
    box = Interval.enclose(left, right)
    z = shear_root(box, frame, sign)
    values, omega = ordinary_jets(box, z, frame, 8)
    assert z.bounds(14) == row["z_enclosure"]
    assert values[8].bounds(6) == row["I8_enclosure"] and values[8].sign()
    assert (omega * z).bounds(14) == row["signed_shape_speed_enclosure"] and (omega * z).sign()
    other, _ = ordinary_jets(box, shear_root(box, frame, -sign), frame, 6)
    assert other[6].bounds(6) == row["opposite_spin_branch_I6"] and other[6].sign()


def check_cover_structure(leaves, summary):
    paths = sorted(leaf["path"] for leaf in leaves)
    assert paths and all(path and set(path) <= {"0", "1"} for path in paths)
    assert all(not b.startswith(a) for a, b in zip(paths, paths[1:]))
    assert sum(Fraction(1, 2**len(path)) for path in paths) == 1
    assert (len(paths), max(map(len, paths))) == (summary["leaf_count"], summary["max_depth"])
    for i, enclosure in enumerate(summary["I5_enclosures_in_minus_plus_order"]):
        low = min(Fraction(leaf["I5"][i][0]) for leaf in leaves)
        high = max(Fraction(leaf["I5"][i][1]) for leaf in leaves)
        assert [low, high] == list(map(Fraction, enclosure)) and high < -100


def verify_numerical_controls():
    expected = read_json("numerical-checks.json")
    trajectories = dynamics()["exponent_controls"]
    for current, archived in zip(trajectories, expected["trajectories"], strict=True):
        assert current["alpha"] == archived["alpha"]
        delta = current["reference"]["I"] - current["initial"]["I"]
        assert abs(delta - archived["I_change"]) < 1e-11
        assert abs(current["endpoint_change_d13"] - archived["d13_change"]) < 1e-10
    assert stress_test()["max_scaled_direct_Uddot"] < 1e-8
    for case in expected["continuation"]:
        current = one_exponent(case["mu"], case["alpha"], case["alpha"] == "sqrt(2)")
        for row, archived in zip(current["samples"], case["samples"], strict=True):
            assert row["b_power"] == archived["b_power"]
            assert math.isclose(row["relative_K_error"], archived["relative_K_error"],
                                rel_tol=1e-6, abs_tol=1e-50)
    print("Five continued level curves, four physical trajectories and 700 force comparisons passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="regenerate both resultants, every box enclosure and the numerical controls")
    options = parser.parse_args()
    if not __debug__:
        raise SystemExit("Use Python with its assertions enabled.")
    jets = read_json("jet-certificates.json")
    norms = read_json("norm-checks.json")
    with gzip.open(DATA / "oblique-cover.json.gz", mode="rt", encoding="ascii") as file:
        leaves = json.load(file)

    symbolic_checks()
    assert [row["I6"] for row in old_roots()] == [["128.148450", "128.148451"],
                                                   ["16871.323942", "16871.323943"]]
    for archived in norms["newton"]:
        current = exact_fiber(archived["mu"])
        assert all(current[key] == value for key, value in archived.items())
    assert cubic_specialization() == norms["cubic"]
    for row in jets["witnesses"]:
        verify_witness(row)
    check_cover_structure(leaves, jets["box"])
    print("Symbolic identities, three Newtonian norms, the cubic specialization and four jet witnesses passed.")
    print(f'{len(leaves)} stored boxes form a complete prefix-free cover.')

    if options.full:
        for archived in jets["elimination"]:
            assert exact_eliminant(archived["frame"]) == archived
        fresh = split_box_certificate()
        assert fresh["leaves"] == leaves
        assert all(fresh[key] == val for key, val in jets["box"].items())
        print("Both degree-114 resultants and all 5,948 box enclosures regenerated.")
        verify_numerical_controls()


if __name__ == "__main__":
    main()
