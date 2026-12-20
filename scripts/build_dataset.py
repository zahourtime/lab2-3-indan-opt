"""
Build reproducible dataset for Lab 2-3 (InDan scoring weight calibration).

Extracts the 8 REAL institutional crypto custody/wallet vendors verbatim from
`../../Industrial Data and AI Task Setting/indan-portal/src/data/portal-data.json`
and appends 112 clearly labeled SCENARIO rows (`source_type='scenario'`) representing
realistic banking custody profiles and incident/boundary cases so ML training,
cross-validation, calibration, and optimizer benchmarking are statistically meaningful.

Outputs (under ../data/):
- indan_vendors_dataset.csv   (120 rows: 8 real + 112 scenario)
- train.csv                   (96 rows, stratified 80%)
- test.csv                    (24 rows, stratified 20%)
- real_vendors.json           (exact 8 real vendors + manual InDan metadata)
- dataset_summary.json        (provenance counts, split stats, baseline stats)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PORTAL_DATA_PATH = (
    ROOT_DIR.parent.parent
    / "Industrial Data and AI Task Setting"
    / "indan-portal"
    / "src"
    / "data"
    / "portal-data.json"
)

FEATURES = [
    "license",     # Банковская лицензия / надзор регулятора (Exec 30%)
    "audit",       # Аудит SOC 2 Type II / ISO 27001 от Big-4 (Exec 25%)
    "sla",         # SLA доступности и страховое покрытие кастоди (Exec 25%)
    "api",         # Зрелость API / SDK и интеграции с Core Banking (Exec 20%)
    "mpc",         # Поддержка MPC-CMP и Passkey / ERC-4337 (Vision 35%)
    "multichain",  # Мультичейн и трансграничные расчёты (Vision 25%)
    "policy",      # Гранулярность политик кворума Rule Engine (Vision 20%)
    "pqc",         # Постквантовая криптография NIST PQC (Vision 20%)
]

# Latent committee preference used ONLY to generate realistic `scenario` labels
# (banking Investment Committee weighs regulatory & operational resilience above hype).
LATENT_COMMITTEE_W = np.array([0.34, 0.22, 0.18, 0.08, 0.07, 0.04, 0.05, 0.02])
LATENT_THRESHOLD = 3.55
LATENT_SCALE = 3.2
LABEL_NOISE_STD = 0.22
SEED = 42


def sigmoid(z: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def clip_score(arr: np.ndarray) -> np.ndarray:
    return np.round(np.clip(arr, 1.0, 5.0), 2)


def load_real_vendors() -> tuple[list[dict], dict]:
    with open(PORTAL_DATA_PATH, "r", encoding="utf-8") as f:
        portal = json.load(f)

    quad_by_id = {v["id"]: v for v in portal["quadrant"]["vendors"]}
    dec_by_id = {d["id"]: d for d in portal["decisions"] if d["type"] == "vendor"}
    scoring_vendors = portal["scoring"]["vendors"]

    exec_criteria = portal["scoring"]["execution"]["criteria"]
    vis_criteria = portal["scoring"]["vision"]["criteria"]

    rows = []
    for dos in portal["vendorDossiers"]:
        vid = dos["id"]
        sc = scoring_vendors[vid]
        qv = quad_by_id[vid]
        dec = dec_by_id[vid]

        row = {
            "id": vid,
            "name": dos["name"],
            "source_type": "real",
            "archetype": "indan_real_vendor",
            "category": dos["category"],
            "license": float(sc["execution"]["license"]["score"]),
            "audit": float(sc["execution"]["audit"]["score"]),
            "sla": float(sc["execution"]["sla"]["score"]),
            "api": float(sc["execution"]["api"]["score"]),
            "mpc": float(sc["vision"]["mpc"]["score"]),
            "multichain": float(sc["vision"]["multichain"]["score"]),
            "policy": float(sc["vision"]["policy"]["score"]),
            "pqc": float(sc["vision"]["pqc"]["score"]),
            "indan_exec": float(qv["execution"]),
            "indan_vision": float(qv["vision"]),
            "indan_zone": qv["zone"],
            "has_incident": int(len(dos.get("incidents", [])) > 0),
            "verdict": dos["verdict"],
            "y_buy": int(dos["verdict"] == "buy"),
            "source_url": dec.get("sourceUrl", ""),
        }
        rows.append(row)

    meta = {
        "source_file": "Industrial Data and AI Task Setting/indan-portal/src/data/portal-data.json",
        "portal_last_updated": portal["meta"]["lastUpdated"],
        "quadrant_threshold": portal["quadrant"]["threshold"],
        "evidence_docs_count": len(portal["evidenceCatalog"]["documents"]),
        "execution_weights": {c["id"]: c["weight"] for c in exec_criteria},
        "vision_weights": {c["id"]: c["weight"] for c in vis_criteria},
        "combined_50_50_weights": {
            **{c["id"]: round(0.5 * c["weight"], 4) for c in exec_criteria},
            **{c["id"]: round(0.5 * c["weight"], 4) for c in vis_criteria},
        },
        "vendors": rows,
    }
    return rows, meta


def generate_scenario_rows(rng: np.random.Generator) -> list[dict]:
    """Generate 112 realistic banking crypto-custody evaluation scenarios."""
    archetypes = [
        # (name, count, mean vector over FEATURES, std vector, category, incident_prob)
        (
            "licensed_custodian",
            26,
            np.array([4.55, 4.60, 4.45, 3.85, 3.60, 3.90, 4.05, 3.55]),
            np.array([0.40, 0.35, 0.42, 0.45, 0.50, 0.50, 0.45, 0.40]),
            "Кастодиальный",
            0.20,
        ),
        (
            "mpc_waas_no_license",
            24,
            np.array([2.25, 4.05, 3.70, 4.55, 4.65, 4.45, 4.50, 3.95]),
            np.array([0.45, 0.40, 0.40, 0.35, 0.35, 0.40, 0.40, 0.40]),
            "MPC",
            0.15,
        ),
        (
            "incident_degraded",
            22,
            np.array([3.30, 3.15, 2.35, 3.45, 3.70, 3.65, 3.30, 3.10]),
            np.array([0.55, 0.50, 0.45, 0.50, 0.55, 0.50, 0.50, 0.45]),
            "Кастодиальный",
            0.85,
        ),
        (
            "immature_experimental",
            20,
            np.array([1.75, 2.40, 2.30, 2.95, 4.10, 3.45, 2.90, 4.35]),
            np.array([0.45, 0.55, 0.50, 0.55, 0.55, 0.55, 0.50, 0.45]),
            "Экспериментальный",
            0.35,
        ),
        (
            "boundary_mixed",
            20,
            np.array([3.35, 3.70, 3.50, 3.75, 3.85, 3.90, 3.75, 3.55]),
            np.array([0.45, 0.40, 0.45, 0.45, 0.45, 0.45, 0.45, 0.40]),
            "Аппаратный",
            0.30,
        ),
    ]

    exec_w = np.array([0.30, 0.25, 0.25, 0.20])
    vis_w = np.array([0.35, 0.25, 0.20, 0.20])

    rows = []
    idx = 1
    for arch_name, count, mean_v, std_v, category, inc_p in archetypes:
        for _ in range(count):
            scores = clip_score(rng.normal(mean_v, std_v))
            has_inc = int(rng.random() < inc_p)
            # Reflect InDan live SLA penalty on degraded profiles when incident hits
            # (already reflected in scores of `incident_degraded`; apply modest bump elsewhere)
            eff_scores = scores.copy()
            if has_inc and arch_name != "incident_degraded":
                eff_scores[2] = float(clip_score(np.array([eff_scores[2] - 0.35]))[0])

            exec_val = round(float(eff_scores[:4] @ exec_w), 2)
            vis_val = round(float(eff_scores[4:] @ vis_w), 2)

            if exec_val >= 3.5 and vis_val >= 3.5:
                zone = "leaders"
            elif exec_val >= 3.5 and vis_val < 3.5:
                zone = "challengers"
            elif exec_val < 3.5 and vis_val >= 3.5:
                zone = "visionaries"
            else:
                zone = "niche"

            # Latent committee utility with realistic expert uncertainty
            utility = float(eff_scores @ LATENT_COMMITTEE_W) + float(rng.normal(0.0, LABEL_NOISE_STD))
            p_buy = float(sigmoid(LATENT_SCALE * (utility - LATENT_THRESHOLD)))
            y_buy = int(rng.random() < p_buy)

            if y_buy == 1:
                verdict = "buy"
            elif utility >= 2.95 and eff_scores[0] >= 1.9 and eff_scores[2] >= 2.2:
                verdict = "hold"
            else:
                verdict = "avoid"

            row = {
                "id": f"scn-{idx:03d}",
                "name": f"Scenario Profile #{idx:03d} ({arch_name})",
                "source_type": "scenario",
                "archetype": arch_name,
                "category": category,
                "license": float(eff_scores[0]),
                "audit": float(eff_scores[1]),
                "sla": float(eff_scores[2]),
                "api": float(eff_scores[3]),
                "mpc": float(eff_scores[4]),
                "multichain": float(eff_scores[5]),
                "policy": float(eff_scores[6]),
                "pqc": float(eff_scores[7]),
                "indan_exec": exec_val,
                "indan_vision": vis_val,
                "indan_zone": zone,
                "has_incident": has_inc,
                "verdict": verdict,
                "y_buy": y_buy,
                "source_url": "synthetic://indan-scenario-stress-test",
            }
            rows.append(row)
            idx += 1

    return rows


def stratified_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = SEED) -> pd.DataFrame:
    """Deterministic stratified split preserving (source_type, y_buy) proportions."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["split"] = "train"

    # For real vendors: ensure 2 buy + 1 hold go to test? Wait: 6 buy, 2 hold -> 1 buy + 1 hold in test
    # keeps 5 buy + 1 hold in train (75/25 on real, exact 20% overall after scenario allocation).
    real_buy = df[(df["source_type"] == "real") & (df["y_buy"] == 1)].index.to_numpy()
    real_hold = df[(df["source_type"] == "real") & (df["y_buy"] == 0)].index.to_numpy()
    test_real_buy = rng.choice(real_buy, size=1, replace=False)
    test_real_hold = rng.choice(real_hold, size=1, replace=False)
    df.loc[np.concatenate([test_real_buy, test_real_hold]), "split"] = "test"

    # Remaining test slots from scenario rows stratified by y_buy
    target_total_test = int(round(len(df) * test_frac))
    remaining_test = target_total_test - 2

    scn_df = df[df["source_type"] == "scenario"]
    scn_buy = scn_df[scn_df["y_buy"] == 1].index.to_numpy()
    scn_not = scn_df[scn_df["y_buy"] == 0].index.to_numpy()

    n_scn_buy_test = int(round(remaining_test * (len(scn_buy) / len(scn_df))))
    n_scn_not_test = remaining_test - n_scn_buy_test

    df.loc[rng.choice(scn_buy, size=n_scn_buy_test, replace=False), "split"] = "test"
    df.loc[rng.choice(scn_not, size=n_scn_not_test, replace=False), "split"] = "test"

    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    real_rows, meta = load_real_vendors()
    scenario_rows = generate_scenario_rows(rng)

    df = pd.DataFrame(real_rows + scenario_rows)
    df = stratified_split(df, test_frac=0.20, seed=SEED)

    # Sanity checks
    assert len(df) == 120, f"Expected 120 rows, got {len(df)}"
    assert int(df.isna().sum().sum()) == 0, "Unexpected missing values!"
    for col in FEATURES:
        assert df[col].between(1.0, 5.0).all(), f"Out-of-range values in {col}"

    full_path = DATA_DIR / "indan_vendors_dataset.csv"
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    real_json_path = DATA_DIR / "real_vendors.json"
    summary_path = DATA_DIR / "dataset_summary.json"

    df.to_csv(full_path, index=False, encoding="utf-8")
    df[df["split"] == "train"].to_csv(train_path, index=False, encoding="utf-8")
    df[df["split"] == "test"].to_csv(test_path, index=False, encoding="utf-8")

    with open(real_json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    summary = {
        "total_rows": int(len(df)),
        "real_rows": int((df["source_type"] == "real").sum()),
        "scenario_rows": int((df["source_type"] == "scenario").sum()),
        "missing_values_total": int(df.isna().sum().sum()),
        "seed": SEED,
        "features": FEATURES,
        "target": "y_buy (1=buy, 0=hold/avoid)",
        "verdict_counts_total": df["verdict"].value_counts().to_dict(),
        "y_buy_counts_total": {str(k): int(v) for k, v in df["y_buy"].value_counts().sort_index().items()},
        "split_counts": {
            split: {
                "total": int((df["split"] == split).sum()),
                "real": int(((df["split"] == split) & (df["source_type"] == "real")).sum()),
                "y_buy_1": int(((df["split"] == split) & (df["y_buy"] == 1)).sum()),
                "y_buy_0": int(((df["split"] == split) & (df["y_buy"] == 0)).sum()),
            }
            for split in ["train", "test"]
        },
        "archetype_counts": df["archetype"].value_counts().to_dict(),
        "latent_generator_note": (
            "Scenario labels are sampled probabilistically around a banking-resilience "
            "preference with Gaussian utility noise (sigma=0.22) so optimization and "
            "regularization remain non-trivial; parameters are NOT leaked to models."
        ),
        "portal_source_metadata": {
            "portal_last_updated": meta["portal_last_updated"],
            "quadrant_threshold": meta["quadrant_threshold"],
            "evidence_docs_count": meta["evidence_docs_count"],
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Built dataset successfully:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
