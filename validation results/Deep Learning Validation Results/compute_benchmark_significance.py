
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

BASE_PEAK = 0.35
BASE_DAY = 2.0
N_HOLDOUT = 20
DEFAULT_B = 20000

def smape_vec(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return 200.0 * np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true) + eps)

def compute_headline_from_arrays(true_peak, pred_peak, true_day, pred_day, baseline_peak=BASE_PEAK, baseline_day=BASE_DAY):
    peak_model_i = smape_vec(true_peak, pred_peak)
    peak_base_i = smape_vec(true_peak, np.full_like(true_peak, baseline_peak, dtype=float))
    day_model_i = smape_vec(true_day, pred_day)
    day_base_i = smape_vec(true_day, np.full_like(true_day, baseline_day, dtype=float))
    out = {
        "peak_model_smape_mean": float(peak_model_i.mean()),
        "peak_base_smape_mean": float(peak_base_i.mean()),
        "day_model_smape_mean": float(day_model_i.mean()),
        "day_base_smape_mean": float(day_base_i.mean()),
        "USS_peak": float(1 - peak_model_i.mean() / peak_base_i.mean()),
        "USS_days": float(1 - day_model_i.mean() / day_base_i.mean()),
    }
    return out, peak_model_i, peak_base_i, day_model_i, day_base_i

def bootstrap_uss(true_arr, pred_arr, baseline_const, B=DEFAULT_B, seed=42):
    rng = np.random.default_rng(seed)
    n = len(true_arr)
    idx = rng.integers(0, n, size=(B, n))
    t = true_arr[idx]
    p = pred_arr[idx]
    b = np.full_like(t, baseline_const, dtype=float)
    model = smape_vec(t, p).mean(axis=1)
    base = smape_vec(t, b).mean(axis=1)
    uss = 1 - model / base
    return np.quantile(uss, [0.025, 0.5, 0.975])

def make_sign_matrix(n):
    ints = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = ((ints >> np.arange(n, dtype=np.uint32)) & 1).astype(np.int8)
    return 1 - 2 * bits

SIGNS = make_sign_matrix(N_HOLDOUT)

def signflip_pvalue(diff, alternative="greater"):
    d = np.asarray(diff, dtype=float)
    if len(d) != SIGNS.shape[1]:
        raise ValueError(f"Expected {SIGNS.shape[1]} paired observations, got {len(d)}")
    stat = d.mean()
    vals = (SIGNS @ d) / len(d)
    if alternative == "greater":
        count = np.sum(vals >= stat - 1e-12)
    elif alternative == "less":
        count = np.sum(vals <= stat + 1e-12)
    elif alternative == "two-sided":
        count = np.sum(np.abs(vals) >= abs(stat) - 1e-12)
    else:
        raise ValueError("alternative must be greater, less, or two-sided")
    return float(stat), max(int(count), 1) / len(vals)

def summarize_model(true_peak, pred_peak, true_day, pred_day, baseline_peak=BASE_PEAK, baseline_day=BASE_DAY, B=DEFAULT_B):
    hd, peak_model_i, peak_base_i, day_model_i, day_base_i = compute_headline_from_arrays(
        true_peak, pred_peak, true_day, pred_day, baseline_peak, baseline_day
    )
    peak_ci = bootstrap_uss(np.asarray(true_peak), np.asarray(pred_peak), baseline_peak, B=B)
    day_ci = bootstrap_uss(np.asarray(true_day), np.asarray(pred_day), baseline_day, B=B)
    peak_diff = peak_base_i - peak_model_i
    day_diff = day_base_i - day_model_i

    peak_w = stats.wilcoxon(peak_diff, alternative="greater", zero_method="wilcox", mode="auto").pvalue
    day_w = stats.wilcoxon(day_diff, alternative="greater", zero_method="wilcox", mode="auto").pvalue

    return {
        **hd,
        "USS_peak_ci_low": float(peak_ci[0]),
        "USS_peak_ci_med": float(peak_ci[1]),
        "USS_peak_ci_high": float(peak_ci[2]),
        "USS_days_ci_low": float(day_ci[0]),
        "USS_days_ci_med": float(day_ci[1]),
        "USS_days_ci_high": float(day_ci[2]),
        "peak_diff_mean": float(peak_diff.mean()),
        "peak_exact_signflip_p_greater": signflip_pvalue(peak_diff, "greater")[1],
        "peak_exact_signflip_p_less": signflip_pvalue(peak_diff, "less")[1],
        "peak_exact_signflip_p_two_sided": signflip_pvalue(peak_diff, "two-sided")[1],
        "peak_wilcoxon_p_greater": float(peak_w),
        "day_diff_mean": float(day_diff.mean()),
        "day_exact_signflip_p_greater": signflip_pvalue(day_diff, "greater")[1],
        "day_exact_signflip_p_less": signflip_pvalue(day_diff, "less")[1],
        "day_exact_signflip_p_two_sided": signflip_pvalue(day_diff, "two-sided")[1],
        "day_wilcoxon_p_greater": float(day_w),
        "n_peak_better": int((peak_diff > 0).sum()),
        "n_day_better": int((day_diff > 0).sum()),
    }

def clean_json_text(s):
    s = str(s).strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()

def parse_resp(s):
    s = clean_json_text(s)
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    out = {}
    for key in ["pred_type", "pred_peak_pct", "pred_peak_day"]:
        m = re.search(r'"%s"\s*:\s*([-+]?\d+(?:\.\d+)?)' % key, s)
        if m:
            val = float(m.group(1))
            out[key] = int(round(val)) if key in ["pred_type", "pred_peak_day"] else float(val)
    return out if out else None

def get_ipo_from_targetfile(text):
    m = re.search(r"adjusted IPO price\s+([0-9]+(?:\.[0-9]+)?)", str(text))
    return float(m.group(1)) if m else np.nan

def load_dl_table(path, model_name):
    df = pd.read_csv(path)
    out = summarize_model(df["peak_pct_true"], df["peak_pct_pred"], df["peak_day_true"], df["peak_day_pred_exp"])
    out["family"] = "DL"
    out["model"] = model_name
    out["temp"] = ""
    out["type_acc"] = float((df["type_true"] == df["type_pred"]).mean())
    out["type_macro_f1"] = float(f1_score(df["type_true"], df["type_pred"], average="macro"))
    out["peak_pct_mae"] = float(np.mean(np.abs(df["peak_pct_true"] - df["peak_pct_pred"])))
    out["peak_price_mae"] = float(np.mean(np.abs(df["peak_price_true"] - df["peak_price_pred"])))
    out["peak_day_mae_exp"] = float(np.mean(np.abs(df["peak_day_true"] - df["peak_day_pred_exp"])))
    out["peak_day_mae_mode"] = float(np.mean(np.abs(df["peak_day_true"] - df["peak_day_pred_mode"])))
    return out, df

def load_llm_table(path, temp_label):
    name_map = {
        "Gemini (Custom, google-genai — fixed)": "Gemini",
        "xAI Grok-4 (Chat)": "Grok-4",
        "OpenAI (Responses API, GPT-5.4 reasoning)": "OpenAI GPT-5.4 reasoning",
    }
    raw = pd.read_csv(path)
    parsed = raw["response"].map(parse_resp)
    parsed_df = pd.json_normalize(parsed)
    df = pd.concat([raw.reset_index(drop=True), parsed_df], axis=1)
    df["model"] = df["llm"].map(name_map)
    df["temp"] = temp_label
    outputs = []
    for model, sub in df.groupby("model"):
        true_peak = sub["true_peak_pct"].astype(float).to_numpy()
        pred_peak = sub["pred_peak_pct"].astype(float).to_numpy()
        true_day = sub["true_peak_day"].astype(float).to_numpy()
        pred_day = sub["pred_peak_day"].astype(float).to_numpy()
        out = summarize_model(true_peak, pred_peak, true_day, pred_day)
        out["family"] = "LLM"
        out["model"] = model
        out["temp"] = temp_label
        out["type_acc"] = float((sub["true_type"].astype(int).to_numpy() == sub["pred_type"].astype(int).to_numpy()).mean())
        out["type_macro_f1"] = float(f1_score(sub["true_type"].astype(int), sub["pred_type"].astype(int), average="macro"))
        out["peak_pct_mae"] = float(np.mean(np.abs(true_peak - pred_peak)))
        ipo = sub["targetfile"].map(get_ipo_from_targetfile).astype(float).to_numpy()
        out["peak_price_mae"] = float(np.mean(np.abs(ipo * (1 + true_peak) - ipo * (1 + pred_peak))))
        out["peak_day_mae_exp"] = float(np.mean(np.abs(true_day - pred_day)))
        out["peak_day_mae_mode"] = np.nan
        outputs.append(out)
    return outputs

def pairwise_dl_significance(dl_tables):
    rows = []
    names = list(dl_tables.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m1, m2 = names[i], names[j]
            d1, d2 = dl_tables[m1], dl_tables[m2]

            peak_adv = smape_vec(d2["peak_pct_true"], d2["peak_pct_pred"]) - smape_vec(d1["peak_pct_true"], d1["peak_pct_pred"])
            rows.append({
                "metric": "peak",
                "model1": m1,
                "model2": m2,
                "mean_smape_advantage_model1": float(peak_adv.mean()),
                "p_greater_model1_better": signflip_pvalue(peak_adv, "greater")[1],
                "p_two_sided": signflip_pvalue(peak_adv, "two-sided")[1],
                "n_cases_model1_better": int((peak_adv > 0).sum()),
            })

            day_adv = smape_vec(d2["peak_day_true"], d2["peak_day_pred_exp"]) - smape_vec(d1["peak_day_true"], d1["peak_day_pred_exp"])
            rows.append({
                "metric": "day",
                "model1": m1,
                "model2": m2,
                "mean_smape_advantage_model1": float(day_adv.mean()),
                "p_greater_model1_better": signflip_pvalue(day_adv, "greater")[1],
                "p_two_sided": signflip_pvalue(day_adv, "two-sided")[1],
                "n_cases_model1_better": int((day_adv > 0).sum()),
            })
    return pd.DataFrame(rows)

def main(data_dir="."):
    data_dir = Path(data_dir)

    summary_rows = []
    dl_tables = {}

    dl_specs = [
        ("MoE", data_dir / "moe_holdout20_predictions.csv"),
        ("LSTM", data_dir / "lstm_holdout20_predictions.csv"),
        ("Transformer", data_dir / "transformer_holdout20_predictions.csv"),
    ]
    for model_name, path in dl_specs:
        out, table = load_dl_table(path, model_name)
        summary_rows.append(out)
        dl_tables[model_name] = table

    llm_specs = [
        ("Low", data_dir / "LLM_Temp_Low_holdout20_predictions.csv"),
        ("Medium", data_dir / "LLM_Temp_Medium_holdout20_predictions.csv"),
        ("High", data_dir / "LLM_Temp_High_holdout20_predictions.csv"),
    ]
    for temp, path in llm_specs:
        summary_rows.extend(load_llm_table(path, temp))

    summary_df = pd.DataFrame(summary_rows)
    temp_order = {"": 0, "Low": 1, "Medium": 2, "High": 3}
    model_order = {"MoE": 0, "LSTM": 1, "Transformer": 2, "Gemini": 3, "OpenAI GPT-5.4 reasoning": 4, "Grok-4": 5}
    summary_df["sort_family"] = summary_df["family"].map({"DL": 0, "LLM": 1})
    summary_df["sort_model"] = summary_df["model"].map(model_order)
    summary_df["sort_temp"] = summary_df["temp"].map(temp_order)
    summary_df = summary_df.sort_values(["sort_family", "sort_model", "sort_temp"]).drop(columns=["sort_family", "sort_model", "sort_temp"])

    summary_df["USS_peak_95CI"] = summary_df.apply(lambda r: f"[{r['USS_peak_ci_low']:.3f}, {r['USS_peak_ci_high']:.3f}]", axis=1)
    summary_df["USS_days_95CI"] = summary_df.apply(lambda r: f"[{r['USS_days_ci_low']:.3f}, {r['USS_days_ci_high']:.3f}]", axis=1)

    summary_cols = [
        "family", "model", "temp",
        "USS_peak", "USS_peak_95CI", "peak_exact_signflip_p_two_sided", "peak_exact_signflip_p_greater", "peak_exact_signflip_p_less",
        "USS_days", "USS_days_95CI", "day_exact_signflip_p_two_sided", "day_exact_signflip_p_greater", "day_exact_signflip_p_less",
        "type_acc", "type_macro_f1", "peak_pct_mae", "peak_price_mae", "peak_day_mae_exp", "peak_day_mae_mode",
        "n_peak_better", "n_day_better",
        "peak_model_smape_mean", "peak_base_smape_mean", "day_model_smape_mean", "day_base_smape_mean",
    ]
    summary_df[summary_cols].to_csv(data_dir / "benchmark_significance_summary.csv", index=False)
    pairwise_dl_significance(dl_tables).to_csv(data_dir / "dl_pairwise_significance.csv", index=False)
    print("Wrote benchmark_significance_summary.csv")
    print("Wrote dl_pairwise_significance.csv")

if __name__ == "__main__":
    main(".")
