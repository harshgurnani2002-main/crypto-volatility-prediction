import os
import shutil
import subprocess
import sys
import time

PYTHON = ".venv/bin/python" if os.path.exists(".venv/bin/python") else sys.executable
SRC_FILE = "src/feature_engineering.py"
LOG_DIR = "logs"

features_23 = [
    "rv_7",
    "rv_14",
    "rv_30",
    "parkinson_14",
    "garman_klass_14",
    "atr_14",
    "natr_14",
    "bb_width_20",
    "bb_pct_20",
    "semi_vol_14",
    "vol_zscore_20",
    "log_return_lag1",
    "log_return_lag3",
    "log_return_lag7",
    "log_return_lag14",
    "garman_klass_14_lag1",
    "garman_klass_14_lag3",
    "garman_klass_14_lag7",
    "garman_klass_14_lag14",
    "turnover_lag1",
    "turnover_lag3",
    "turnover_lag7",
    "turnover_lag14",
]

def apply_mutation(content: str, feat: str) -> str:
    if feat in ("rv_7", "rv_14", "rv_30"):
        return content.replace(
            "df[col] = lr.apply(lambda s: _rv(s, w))",
            f'df[col] = lr.apply(lambda s: _rv(s, w)).shift(-1) if col == "{feat}" else lr.apply(lambda s: _rv(s, w))'
        )
    elif feat == "parkinson_14":
        return content.replace(
            'df["parkinson_14"] = _seg_groupby(df).apply(\n        lambda g: _parkinson_seg(g, RANGE_WINDOW, mp)\n    )',
            'df["parkinson_14"] = _seg_groupby(df).apply(\n        lambda g: _parkinson_seg(g, RANGE_WINDOW, mp).shift(-1)\n    )'
        )
    elif feat == "garman_klass_14":
        return content.replace(
            'df["garman_klass_14"] = _seg_groupby(df).apply(\n        lambda g: _gk_seg(g, RANGE_WINDOW, mp)\n    )',
            'df["garman_klass_14"] = _seg_groupby(df).apply(\n        lambda g: _gk_seg(g, RANGE_WINDOW, mp).shift(-1)\n    )'
        )
    elif feat == "atr_14":
        return content.replace(
            'df["atr_14"] = _seg_groupby(df).apply(\n        lambda g: _atr_seg(g, ATR_WINDOW)\n    )',
            'df["atr_14"] = _seg_groupby(df).apply(\n        lambda g: _atr_seg(g, ATR_WINDOW).shift(-1)\n    )'
        )
    elif feat == "natr_14":
        return content.replace(
            'df["natr_14"] = df["atr_14"] / cl_safe * 100.0',
            'df["natr_14"] = (df["atr_14"] / cl_safe * 100.0).shift(-1)'
        )
    elif feat == "bb_width_20":
        return content.replace(
            'df["bb_width_20"] = bb["bb_width_20"]',
            'df["bb_width_20"] = bb["bb_width_20"].shift(-1)'
        )
    elif feat == "bb_pct_20":
        return content.replace(
            'df["bb_pct_20"]   = bb["bb_pct_20"]',
            'df["bb_pct_20"]   = bb["bb_pct_20"].shift(-1)'
        )
    elif feat == "semi_vol_14":
        return content.replace(
            'df["semi_vol_14"] = _seg_groupby(df)["log_return"].apply(\n        lambda s: _semivol_seg(s, SEMI_VOL_WINDOW)\n    )',
            'df["semi_vol_14"] = _seg_groupby(df)["log_return"].apply(\n        lambda s: _semivol_seg(s, SEMI_VOL_WINDOW).shift(-1)\n    )'
        )
    elif feat == "vol_zscore_20":
        return content.replace(
            'df["vol_zscore_20"] = _seg_groupby(df)["volume_obs"].apply(\n        lambda s: _vol_zscore_seg(s, VOL_ZSCORE_WINDOW, mp)\n    )',
            'df["vol_zscore_20"] = _seg_groupby(df)["volume_obs"].apply(\n        lambda s: _vol_zscore_seg(s, VOL_ZSCORE_WINDOW, mp).shift(-1)\n    )'
        )
    else:
        return content.replace(
            'df[new_col] = grp[col].shift(lag)',
            f'df[new_col] = grp[col].shift(-1) if new_col == "{feat}" else grp[col].shift(lag)'
        )

def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(SRC_FILE, "r") as f:
        clean_content = f.read()

    print(f"Starting U2 mutation runs for {len(features_23)} features...", flush=True)

    summary = []
    for idx, feat in enumerate(features_23, 1):
        t0 = time.time()
        # 1. Apply mutation
        mutated_code = apply_mutation(clean_content, feat)
        if mutated_code == clean_content:
            print(f"FAILED to mutate {feat}", flush=True)
            sys.exit(1)

        with open(SRC_FILE, "w") as f:
            f.write(mutated_code)

        # 2. Run guard pytest
        mut_log_path = os.path.join(LOG_DIR, f"mutation_{feat}.txt")
        res_mut = subprocess.run(
            [PYTHON, "-m", "pytest", "tests/test_features.py", "-k", "test_future_perturbation_does_not_alter_past_features"],
            capture_output=True, text=True
        )
        with open(mut_log_path, "w") as f:
            f.write(res_mut.stdout)
            if res_mut.stderr:
                f.write("\n--- STDERR ---\n")
                f.write(res_mut.stderr)

        mut_passed = (res_mut.returncode == 0)

        # 3. Restore clean file
        with open(SRC_FILE, "w") as f:
            f.write(clean_content)

        # 4. Run clean full suite
        clean_log_path = os.path.join(LOG_DIR, f"clean_after_{feat}.txt")
        res_clean = subprocess.run(
            [PYTHON, "-m", "pytest"],
            capture_output=True, text=True
        )
        with open(clean_log_path, "w") as f:
            f.write(res_clean.stdout)
            if res_clean.stderr:
                f.write("\n--- STDERR ---\n")
                f.write(res_clean.stderr)

        clean_passed = (res_clean.returncode == 0)

        elapsed = time.time() - t0
        status_str = "MUTATION CAUGHT (FAIL)" if not mut_passed else "MUTATION UNCAUGHT (PASS)"
        clean_str = "CLEAN PASSED" if clean_passed else "CLEAN FAILED"
        print(f"[{idx:02d}/{len(features_23)}] {feat:22s} | {status_str} | {clean_str} ({elapsed:.1f}s)", flush=True)

        summary.append({
            "feature": feat,
            "mut_passed": mut_passed,
            "clean_passed": clean_passed,
            "mut_log": mut_log_path,
            "clean_log": clean_log_path,
        })

    print("\nAll 23 mutation iterations completed successfully!", flush=True)

if __name__ == "__main__":
    main()
