import argparse
import csv
import json
import math

from equilibrium import find_equilibrium
from thermodynamics import fugacity_function, log_k


def run_cases(source="thermo"):
    cases = []
    models = ["ideal", "PR", "SRK"]

    # Define the 7 feed/pressure cases
    # Ammonia: 4 pressure cases
    species_nh3 = ["N2", "H2", "NH3", "Ar"]
    nu_nh3 = (-1, -3, 2, 0)
    feed_nh3 = (0.235, 0.762, 0.0, 0.003)
    T_nh3 = 673.15
    atm_to_pa = 101325.0
    p_atms = [10, 30, 50, 100]
    exp_nh3 = [3.85, 10.09, 15.11, 24.91]

    # WGS forward: 2 pressure cases
    species_wgs = ["CO", "H2O", "CO2", "H2"]
    nu_wgs = (-1, -1, 1, 1)
    feed_wgs = (1.0, 1.0, 0.0, 0.0)
    T_wgs = 750.0
    P1 = 1000.0
    P2 = 100000.0

    # WGS reverse: 1 pressure case
    species_wgs_r = ["CO", "H2O", "CO2", "H2", "Ar"]
    nu_wgs_r = (-1, -1, 1, 1, 0)
    feed_wgs_r = (0.0, 0.0, 1.0, 1.0, 0.0)
    P_r = 100000.0

    # Build list of case definitions
    case_defs = []
    for i, p_atm in enumerate(p_atms):
        P = p_atm * atm_to_pa
        case_defs.append(
            {
                "case": "ammonia",
                "species": species_nh3,
                "nu": nu_nh3,
                "feed": feed_nh3,
                "T": T_nh3,
                "P": P,
                "measured_nh3_percent": exp_nh3[i],
                "nh3_index": 2,
            }
        )
    for P in [P1, P2]:
        case_defs.append(
            {
                "case": "water_gas_shift",
                "species": species_wgs,
                "nu": nu_wgs,
                "feed": feed_wgs,
                "T": T_wgs,
                "P": P,
                "measured_nh3_percent": None,
                "nh3_index": None,
            }
        )
    case_defs.append(
        {
            "case": "water_gas_shift_reverse",
            "species": species_wgs_r,
            "nu": nu_wgs_r,
            "feed": feed_wgs_r,
            "T": T_wgs,
            "P": P_r,
            "measured_nh3_percent": None,
            "nh3_index": None,
        }
    )

    # Loop over models and cases
    for model in models:
        for cd in case_defs:
            species = cd["species"]
            nu = cd["nu"]
            feed = cd["feed"]
            T = cd["T"]
            P = cd["P"]
            lk = log_k(species, nu, T, source=source)
            fug = fugacity_function(species, model, T, P)
            res = find_equilibrium(nu, feed, math.log(P / 100000), lk, fug)
            nh3_idx = cd["nh3_index"]
            if nh3_idx is not None:
                y_nh3 = res.outlet_mole_fractions[nh3_idx]
                calc_pct = y_nh3 * 100.0
                err = calc_pct - cd["measured_nh3_percent"]
            else:
                calc_pct = None
                err = None
            cases.append(
                {
                    "case": cd["case"],
                    "model": model,
                    "temperature_k": T,
                    "pressure_pa": P,
                    "species": json.dumps(species),
                    "stoichiometry": json.dumps(nu),
                    "feed_moles": json.dumps(feed),
                    "log_k": lk,
                    "extent": res.extent,
                    "outlet_moles": json.dumps(res.outlet_moles),
                    "mole_fractions": json.dumps(res.outlet_mole_fractions),
                    "log_residual": res.log_residual,
                    "iterations": res.iterations,
                    "measured_nh3_percent": cd["measured_nh3_percent"],
                    "calculated_nh3_percent": calc_pct,
                    "signed_error_pp": err,
                    "thermo_source": source,
                }
            )

    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results.csv")
    parser.add_argument("--thermo-source", choices=["thermo", "nist"], default="thermo")
    args = parser.parse_args()
    source = args.thermo_source
    cases = run_cases(source=source)
    cols = [
        "case",
        "model",
        "temperature_k",
        "pressure_pa",
        "species",
        "stoichiometry",
        "feed_moles",
        "log_k",
        "extent",
        "outlet_moles",
        "mole_fractions",
        "log_residual",
        "iterations",
        "measured_nh3_percent",
        "calculated_nh3_percent",
        "signed_error_pp",
        "thermo_source",
    ]
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in cases:
            w.writerow(c)
    # MAE per model for ammonia
    maes = {}
    for m in ["ideal", "PR", "SRK"]:
        errs = [
            abs(c["signed_error_pp"])
            for c in cases
            if c["model"] == m and c["case"] == "ammonia"
        ]
        maes[m] = sum(errs) / len(errs) if errs else 0.0
    max_res = max(abs(c["log_residual"]) for c in cases)
    print(f"MAE pp ideal: {maes['ideal']:.4f}")
    print(f"MAE pp PR: {maes['PR']:.4f}")
    print(f"MAE pp SRK: {maes['SRK']:.4f}")
    print(f"Max abs residual: {max_res:.6e}")
    print(f"Row count: {len(cases)}")
    print(f"Thermo source: {source}")


if __name__ == "__main__":
    main()
