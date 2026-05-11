# -*- coding: utf-8 -*-

#Reaction-level sensitivity analysis


from __future__ import annotations

import re
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cobra
import tellurium as te

import newbapara_train_test_modified as src



OPTIMIZED_PARAMS_CSV = Path("optimized_parameters.csv")
GEM_MODEL_FILE = Path("yeast-GEM.mat")
OUTPUT_DIR = Path("reaction_sensitivity_gem_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


if not OPTIMIZED_PARAMS_CSV.exists():
    alt_path = Path(getattr(src, "OUTPUT_DIR", ".")) / "optimized_parameters.csv"
    if alt_path.exists():
        OPTIMIZED_PARAMS_CSV = alt_path

# 动力学仿真设置
SIM_START = getattr(src, "SIM_START", 0)
SIM_END = getattr(src, "SIM_END", 200)
SIM_POINTS = getattr(src, "SIM_POINTS_FLUX", 2001)

# 灵敏度分析设置
SENS_DELTA = 0.10        # 反应速率扰动幅度：±10%
SENS_EPS = 1e-9          # 防止分母为 0
SCALER_PREFIX = "sens_scale_"

# GEM 设置，参考 kgem_batch_7D.py
D_VALUE = 0.027
OBJECTIVE_RXN = "r_1714"
GLC_UPTAKE_LB = -10
DILUTION_RXN = "r_2111"
SCALE_FACTOR = 6.12
ZERO_TOL = 1e-9
ZERO_RELAX = 1e-8
FIX_ABS_TOL = 1e-9
FIX_REL_TOL = 1e-7

# 是否在固定通量方向与 GEM 原始方向冲突时尝试取反。
# 一般先保持 False；如果因为方向相反导致不可行，可改为 True。
TRY_SIGN_FLIP_IF_DIRECTION_CONFLICT = False

# 选择灵敏度最高/最低反应数量：5 + 5
N_SELECT_EACH_SIDE = 5

# GEM 约束回退策略中使用的范围：0.1~10 倍
RANGE_LOWER_FACTOR = 0.001
RANGE_UPPER_FACTOR = 1000.0

# 约束模式名称
CONSTRAINT_FIXED = "fixed_final_flux"
CONSTRAINT_RANGE_01_10 = "range_0.1_10"




PPP_FLUX_ORDER = ["vZWF", "vGND", "vTKLRS", "vTAL", "vTKLEF"]
TCA_FLUX_ORDER = ["vCIT1", "vACO", "vFUM", "vSDH"]
EMP_FLUX_ORDER = ["vALD", "vPGI", "vGAPDH", "vGLK", "vPFK", "vPGM", "vPYK", "vTPI", "vPDC"]
SENS_REACTIONS = PPP_FLUX_ORDER + TCA_FLUX_ORDER + EMP_FLUX_ORDER

# 安全检查：确保与原程序中的集合一致
_expected_set = set(src.PPP_FLUXES) | set(src.TCA_FLUXES) | set(src.EMP_FLUXES)
if set(SENS_REACTIONS) != _expected_set:
    raise ValueError(
        "SENS_REACTIONS 与原程序 PPP_FLUXES/TCA_FLUXES/EMP_FLUXES 不一致，"
        f"请检查。差异：{set(SENS_REACTIONS) ^ _expected_set}"
    )


REACTION_MAP = {
    "vACO":   "r_0302",
    "vALD":   "r_0450",
    "vZWF":   "r_0466",
    "vPGI":   "r_0467",
    "vGAPDH": "r_0486",
    "vGLK":   "r_0534",
    "vPFK":   "r_0886",
    "vGND":   "r_0889",
    "vPGM":   "r_0893",
    "vPYK":   "r_0962",
    "vSDH":   "r_1021",
    "vTKLRS": "r_1049",
    "vTKLEF": "r_1050",
    "vPDC":   "r_0959",
    "vTAL":   "r_1048",
    "vTPI":   "r_1054",
    "vFUM":   "r_0451",
    "vCIT1":  "r_0300",
}


def get_pathway(rxn: str) -> str:
    if rxn in src.PPP_FLUXES:
        return "PPP"
    if rxn in src.TCA_FLUXES:
        return "TCA"
    if rxn in src.EMP_FLUXES:
        return "EMP"
    return "OTHER"



def add_reaction_scalers_to_model_text(model_text: str, reaction_names: list[str]) -> str:

    modified = set()
    new_lines = []

    for line in model_text.splitlines():
        stripped = line.lstrip()
        matched_rxn = None

        for rxn in reaction_names:
            # 只匹配 Antimony 反应定义行，例如 "vPGI:" 或 "vTKLEF:"
            if re.match(rf"^{re.escape(rxn)}\s*:", stripped):
                matched_rxn = rxn
                break

        if matched_rxn is None:
            new_lines.append(line)
            continue

        # reaction definition 与 rate law 之间的第一个分号
        if ";" not in line:
            raise ValueError(f"反应行无法解析，缺少分号：{line}")

        reaction_part, after_first_semicolon = line.split(";", 1)

        # rate law 结束的最后一个分号；后面可能有注释
        if ";" not in after_first_semicolon:
            raise ValueError(f"反应行无法解析速率方程：{line}")

        rate_law, comment_part = after_first_semicolon.rsplit(";", 1)
        rate_law = rate_law.strip()

        scale_name = f"{SCALER_PREFIX}{matched_rxn}"
        new_line = f"{reaction_part}; {scale_name} * ({rate_law});{comment_part}"
        new_lines.append(new_line)
        modified.add(matched_rxn)

    missing = set(reaction_names) - modified
    if missing:
        raise ValueError(f"以下反应没有在 MODEL_TEXT 中找到，无法添加灵敏度缩放因子：{sorted(missing)}")

    scaler_block = "\n  // Reaction sensitivity scaling factors:\n" + "\n".join(
        f"  {SCALER_PREFIX}{rxn} = 1;" for rxn in reaction_names
    )

    new_model_text = "\n".join(new_lines)
    new_model_text = re.sub(r"\nend\s*$", scaler_block + "\nend", new_model_text, flags=re.M)
    return new_model_text


MODEL_TEXT_WITH_SCALERS = add_reaction_scalers_to_model_text(src.MODEL_TEXT, SENS_REACTIONS)


def build_scaled_model():
    return te.loada(MODEL_TEXT_WITH_SCALERS)



def load_optimized_parameters(csv_path: Path) -> OrderedDict[str, float]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"找不到优化参数文件：{csv_path}\n"
            "请把 optimized_parameters.csv 放到当前目录，或修改 OPTIMIZED_PARAMS_CSV。"
        )

    df = pd.read_csv(csv_path)
    required_cols = {"parameter", "optimized_value"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"{csv_path} 必须包含列：parameter, optimized_value")

    params = OrderedDict()
    for _, row in df.iterrows():
        params[str(row["parameter"])] = float(row["optimized_value"])
    return params


def apply_optimized_parameters(rr, optimized_params: OrderedDict[str, float]) -> None:
    missing = []
    for name, value in optimized_params.items():
        try:
            rr[name] = float(value)
        except Exception:
            missing.append(name)
    if missing:
        print(f"[WARN] 有 {len(missing)} 个优化参数无法写入模型，已跳过。前几个：{missing[:10]}")


def build_optimized_scaled_model(optimized_params: OrderedDict[str, float], scale_overrides: dict[str, float] | None = None):
    rr = build_scaled_model()
    apply_optimized_parameters(rr, optimized_params)

    # 所有反应缩放因子默认为 1
    for rxn in SENS_REACTIONS:
        rr[f"{SCALER_PREFIX}{rxn}"] = 1.0

    if scale_overrides:
        for rxn, scale in scale_overrides.items():
            rr[f"{SCALER_PREFIX}{rxn}"] = float(scale)

    return rr



def simulate_flux_timecourse(rr, reactions: list[str]) -> pd.DataFrame:
    selections = ["time"] + reactions
    sim = rr.simulate(SIM_START, SIM_END, SIM_POINTS, selections=selections)
    return pd.DataFrame(sim, columns=sim.colnames)


def get_final_fluxes(flux_df: pd.DataFrame, reactions: list[str]) -> pd.Series:
    return flux_df[reactions].iloc[-1].astype(float)


def run_baseline_optimized_model(optimized_params: OrderedDict[str, float]):
    rr = build_optimized_scaled_model(optimized_params)
    flux_df = simulate_flux_timecourse(rr, SENS_REACTIONS)
    final_flux = get_final_fluxes(flux_df, SENS_REACTIONS)
    return rr, flux_df, final_flux


def calculate_reaction_sensitivity(optimized_params: OrderedDict[str, float], baseline_final_flux: pd.Series):

    summary_rows = []
    detail_rows = []

    for perturb_rxn in SENS_REACTIONS:
        print(f"正在分析反应灵敏度：{perturb_rxn}")

        try:
            rr_plus = build_optimized_scaled_model(
                optimized_params,
                scale_overrides={perturb_rxn: 1.0 + SENS_DELTA},
            )
            plus_df = simulate_flux_timecourse(rr_plus, SENS_REACTIONS)
            plus_final = get_final_fluxes(plus_df, SENS_REACTIONS)

            rr_minus = build_optimized_scaled_model(
                optimized_params,
                scale_overrides={perturb_rxn: 1.0 - SENS_DELTA},
            )
            minus_df = simulate_flux_timecourse(rr_minus, SENS_REACTIONS)
            minus_final = get_final_fluxes(minus_df, SENS_REACTIONS)

            sensitivities = (plus_final - minus_final) / (
                2.0 * SENS_DELTA * np.maximum(np.abs(baseline_final_flux), SENS_EPS)
            )

            abs_sens = sensitivities.abs().replace([np.inf, -np.inf], np.nan)
            mean_abs_sens = float(abs_sens.mean(skipna=True))
            max_abs_sens = float(abs_sens.max(skipna=True))
            self_sens = float(sensitivities.loc[perturb_rxn]) if perturb_rxn in sensitivities.index else np.nan
            n_valid = int(abs_sens.notna().sum())
            status = "success"
            message = ""

            for output_rxn in SENS_REACTIONS:
                detail_rows.append({
                    "perturbed_reaction": perturb_rxn,
                    "perturbed_pathway": get_pathway(perturb_rxn),
                    "output_reaction": output_rxn,
                    "output_pathway": get_pathway(output_rxn),
                    "baseline_output_flux": float(baseline_final_flux[output_rxn]),
                    "plus_output_flux": float(plus_final[output_rxn]),
                    "minus_output_flux": float(minus_final[output_rxn]),
                    "normalized_sensitivity": float(sensitivities[output_rxn]),
                    "abs_normalized_sensitivity": float(abs_sens[output_rxn]) if pd.notna(abs_sens[output_rxn]) else np.nan,
                })

        except Exception as exc:
            mean_abs_sens = np.nan
            max_abs_sens = np.nan
            self_sens = np.nan
            n_valid = 0
            status = "failed"
            message = str(exc)
            print(f"[WARN] {perturb_rxn} 灵敏度分析失败：{message}")

        summary_rows.append({
            "reaction": perturb_rxn,
            "pathway": get_pathway(perturb_rxn),
            "baseline_final_flux": float(baseline_final_flux.get(perturb_rxn, np.nan)),
            "mean_abs_sensitivity": mean_abs_sens,
            "max_abs_sensitivity": max_abs_sens,
            "self_sensitivity": self_sens,
            "n_valid_outputs": n_valid,
            "status": status,
            "message": message,
        })

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(detail_rows)

    summary_df = summary_df.sort_values("mean_abs_sensitivity", ascending=False).reset_index(drop=True)
    summary_df.insert(0, "sensitivity_rank", np.arange(1, len(summary_df) + 1))

    return summary_df, detail_df


def select_top_bottom_reactions(sens_summary_df: pd.DataFrame):
    """选择灵敏度最高 5 条和最低 5 条反应。"""
    ok_df = sens_summary_df.loc[sens_summary_df["status"] == "success"].copy()
    ok_df = ok_df.dropna(subset=["mean_abs_sensitivity"])

    required_n = 2 * N_SELECT_EACH_SIDE
    if len(ok_df) < required_n:
        raise ValueError(
            f"成功完成灵敏度分析的反应少于 {required_n} 条，"
            f"无法选择最高 {N_SELECT_EACH_SIDE} 条和最低 {N_SELECT_EACH_SIDE} 条。"
        )

    top_df = ok_df.sort_values("mean_abs_sensitivity", ascending=False).head(N_SELECT_EACH_SIDE).copy()
    bottom_df = ok_df.sort_values("mean_abs_sensitivity", ascending=True).head(N_SELECT_EACH_SIDE).copy()

    top_df["selected_group"] = f"top{N_SELECT_EACH_SIDE}_high_sensitivity"
    bottom_df["selected_group"] = f"bottom{N_SELECT_EACH_SIDE}_low_sensitivity"

    selected = pd.concat([top_df, bottom_df], axis=0, ignore_index=True)
    selected = selected.drop_duplicates(subset=["reaction"], keep="first").reset_index(drop=True)
    return top_df, bottom_df, selected



def validate_gem_model(model):
    required_rxns = set(REACTION_MAP.values()) | {OBJECTIVE_RXN, DILUTION_RXN}
    missing = []
    for rxn_id in required_rxns:
        try:
            model.reactions.get_by_id(rxn_id)
        except KeyError:
            missing.append(rxn_id)
    if missing:
        raise KeyError(f"GEM 模型缺少以下反应：{missing}")


def get_bounds_for_scaled_flux(value: float, constraint_mode: str):

    value = float(value)

    if abs(value) < ZERO_TOL:
        return -ZERO_RELAX, ZERO_RELAX

    if constraint_mode == CONSTRAINT_FIXED:
        tol = max(FIX_ABS_TOL, FIX_REL_TOL * abs(value))
        return value - tol, value + tol

    if constraint_mode == CONSTRAINT_RANGE_01_10:
        candidate1 = RANGE_LOWER_FACTOR * value
        candidate2 = RANGE_UPPER_FACTOR * value
        return min(candidate1, candidate2), max(candidate1, candidate2)

    raise ValueError(f"未知 constraint_mode: {constraint_mode}")


def apply_flux_constraints_to_gem(
    model,
    selected_reactions: list[str],
    kinetic_final_flux: pd.Series,
    constraint_modes: dict[str, str],
):
    """将选中反应的动力学最终通量乘以 SCALE_FACTOR 后约束到 GEM。"""
    rows = []

    for dyn_rxn in selected_reactions:
        if dyn_rxn not in REACTION_MAP:
            raise KeyError(f"反应 {dyn_rxn} 没有 GEM 映射，请补充 REACTION_MAP。")

        gem_rxn_id = REACTION_MAP[dyn_rxn]
        rxn = model.reactions.get_by_id(gem_rxn_id)
        constraint_mode = constraint_modes.get(dyn_rxn, CONSTRAINT_FIXED)

        kinetic_flux = float(kinetic_final_flux[dyn_rxn])
        scaled_kinetic_flux_for_gem = SCALE_FACTOR * kinetic_flux

        original_lb = float(rxn.lower_bound)
        original_ub = float(rxn.upper_bound)

        candidate_lb, candidate_ub = get_bounds_for_scaled_flux(
            scaled_kinetic_flux_for_gem,
            constraint_mode=constraint_mode,
        )

        # 参考 kgem_batch_7D.py：先与 GEM 原始边界取交集，避免直接破坏原模型方向性。
        final_lb = max(original_lb, candidate_lb)
        final_ub = min(original_ub, candidate_ub)
        direction_note = "normal_intersection"

        # 如果交集为空，可能是动力学/GEM 反应方向相反。默认不翻转，除非用户打开开关。
        if final_lb > final_ub:
            alt_value = -scaled_kinetic_flux_for_gem
            alt_candidate_lb, alt_candidate_ub = get_bounds_for_scaled_flux(
                alt_value,
                constraint_mode=constraint_mode,
            )
            alt_final_lb = max(original_lb, alt_candidate_lb)
            alt_final_ub = min(original_ub, alt_candidate_ub)
            can_flip = alt_final_lb <= alt_final_ub

            if TRY_SIGN_FLIP_IF_DIRECTION_CONFLICT and can_flip:
                scaled_kinetic_flux_for_gem = alt_value
                candidate_lb, candidate_ub = alt_candidate_lb, alt_candidate_ub
                final_lb, final_ub = alt_final_lb, alt_final_ub
                direction_note = "sign_flipped_intersection"
            else:
                direction_note = "direction_conflict_no_overlap"
                raise ValueError(
                    f"{dyn_rxn} -> {gem_rxn_id} 的约束范围与 GEM 原始边界无交集。\n"
                    f"kinetic_flux={kinetic_flux}, scaled_kinetic_flux_for_gem={SCALE_FACTOR * kinetic_flux}\n"
                    f"constraint_mode={constraint_mode}\n"
                    f"candidate_bounds=({candidate_lb}, {candidate_ub}), original_bounds=({original_lb}, {original_ub})\n"
                    f"如果确认只是方向定义相反，可将 TRY_SIGN_FLIP_IF_DIRECTION_CONFLICT 改为 True。"
                )

        rxn.bounds = (final_lb, final_ub)

        rows.append({
            "dynamic_reaction": dyn_rxn,
            "pathway": get_pathway(dyn_rxn),
            "gem_reaction_id": gem_rxn_id,
            "kinetic_final_flux": kinetic_flux,
            "scaled_kinetic_flux_for_gem": scaled_kinetic_flux_for_gem,
            "scale_factor": SCALE_FACTOR,
            "candidate_lb_before_intersection": candidate_lb,
            "candidate_ub_before_intersection": candidate_ub,
            "applied_lb": final_lb,
            "applied_ub": final_ub,
            "original_lb": original_lb,
            "original_ub": original_ub,
            "constraint_mode": constraint_mode,
            "direction_note": direction_note,
        })

    return pd.DataFrame(rows)


def solve_gem_with_constraint_modes(
    selected_reactions: list[str],
    kinetic_final_flux: pd.Series,
    constraint_modes: dict[str, str],
):
    if not GEM_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"找不到 GEM 模型文件：{GEM_MODEL_FILE}\n"
            "请把 yeast-GEM.mat 放到当前目录，或修改 GEM_MODEL_FILE。"
        )

    model = cobra.io.load_matlab_model(str(GEM_MODEL_FILE))
    validate_gem_model(model)

    # 与 kgem_batch_7D.py 保持一致
    model.objective = OBJECTIVE_RXN
    model.reactions.get_by_id(OBJECTIVE_RXN).lower_bound = GLC_UPTAKE_LB
    model.reactions.get_by_id(DILUTION_RXN).bounds = (D_VALUE, D_VALUE)

    constraint_df = apply_flux_constraints_to_gem(
        model=model,
        selected_reactions=selected_reactions,
        kinetic_final_flux=kinetic_final_flux,
        constraint_modes=constraint_modes,
    )

    solution = model.optimize()
    if solution.status != "optimal":
        raise RuntimeError(f"GEM 求解失败，状态为：{solution.status}")

    return model, solution, constraint_df


def solve_gem_with_fallback_strategy(
    top_reactions: list[str],
    bottom_reactions: list[str],
    kinetic_final_flux: pd.Series,
):

    selected_reactions = list(dict.fromkeys(top_reactions + bottom_reactions))

    attempts = [
        (
            "attempt1_all_10_fixed",
            {rxn: CONSTRAINT_FIXED for rxn in selected_reactions},
        ),
        (
            "attempt2_top5_fixed_bottom5_range_0.1_10",
            {**{rxn: CONSTRAINT_FIXED for rxn in top_reactions},
             **{rxn: CONSTRAINT_RANGE_01_10 for rxn in bottom_reactions}},
        ),
        (
            "attempt3_all_10_range_0.1_10",
            {rxn: CONSTRAINT_RANGE_01_10 for rxn in selected_reactions},
        ),
    ]

    attempt_rows = []
    last_error = None

    for attempt_order, (attempt_name, constraint_modes) in enumerate(attempts, start=1):
        try:
            print(f"正在尝试 GEM 约束策略 {attempt_order}: {attempt_name}")
            model, solution, constraint_df = solve_gem_with_constraint_modes(
                selected_reactions=selected_reactions,
                kinetic_final_flux=kinetic_final_flux,
                constraint_modes=constraint_modes,
            )
            attempt_rows.append({
                "attempt_order": attempt_order,
                "attempt_name": attempt_name,
                "status": "success",
                "objective_value": float(solution.objective_value) if solution.objective_value is not None else np.nan,
                "message": "success",
            })
            return model, solution, constraint_df, pd.DataFrame(attempt_rows), attempt_name

        except Exception as exc:
            last_error = exc
            message = str(exc)
            print(f"[WARN] {attempt_name} 失败：{message}")
            attempt_rows.append({
                "attempt_order": attempt_order,
                "attempt_name": attempt_name,
                "status": "failed",
                "objective_value": np.nan,
                "message": message,
            })

    raise RuntimeError(
        "三种 GEM 约束策略均求解失败。最后一次错误：\n"
        f"{last_error}"
    )


def build_remaining_comparison(solution, selected_reactions: list[str], kinetic_final_flux: pd.Series):

    remaining_reactions = [rxn for rxn in SENS_REACTIONS if rxn not in selected_reactions]

    rows = []
    for dyn_rxn in remaining_reactions:
        gem_rxn_id = REACTION_MAP[dyn_rxn]
        gem_flux = float(solution.fluxes[gem_rxn_id])
        kinetic_flux = float(kinetic_final_flux[dyn_rxn])
        scaled_kinetic_flux_for_comparison = SCALE_FACTOR * kinetic_flux

        abs_error = abs(gem_flux - scaled_kinetic_flux_for_comparison)
        rel_error = abs_error / max(abs(scaled_kinetic_flux_for_comparison), SENS_EPS)

        rows.append({
            "dynamic_reaction": dyn_rxn,
            "pathway": get_pathway(dyn_rxn),
            "gem_reaction_id": gem_rxn_id,
            "kinetic_model_final_flux": kinetic_flux,
            "scaled_kinetic_flux_for_comparison": scaled_kinetic_flux_for_comparison,
            "gem_flux_raw": gem_flux,
            "abs_error_in_gem_unit": abs_error,
            "relative_error_in_gem_unit": rel_error,
        })

    return pd.DataFrame(rows)


def build_all_18_gem_result_table(solution, selected_reactions: list[str], kinetic_final_flux: pd.Series):
    rows = []
    for dyn_rxn in SENS_REACTIONS:
        gem_rxn_id = REACTION_MAP[dyn_rxn]
        gem_flux = float(solution.fluxes[gem_rxn_id])
        kinetic_flux = float(kinetic_final_flux[dyn_rxn])
        scaled_kinetic = SCALE_FACTOR * kinetic_flux
        rows.append({
            "dynamic_reaction": dyn_rxn,
            "pathway": get_pathway(dyn_rxn),
            "gem_reaction_id": gem_rxn_id,
            "is_constrained_in_gem": dyn_rxn in selected_reactions,
            "kinetic_model_final_flux": kinetic_flux,
            "scaled_kinetic_flux_for_comparison": scaled_kinetic,
            "gem_flux_raw": gem_flux,
            "abs_error_in_gem_unit": abs(gem_flux - scaled_kinetic),
            "relative_error_in_gem_unit": abs(gem_flux - scaled_kinetic) / max(abs(scaled_kinetic), SENS_EPS),
        })
    return pd.DataFrame(rows)



def plot_sensitivity_bar(sens_summary_df: pd.DataFrame, output_path: Path):
    df = sens_summary_df.sort_values("mean_abs_sensitivity", ascending=True).copy()
    plt.figure(figsize=(8, 7))
    plt.barh(df["reaction"], df["mean_abs_sensitivity"])
    plt.xlabel("Mean absolute normalized sensitivity")
    plt.ylabel("Reaction")
    plt.title("Reaction-level sensitivity analysis")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_remaining_8_comparison(comparison_df: pd.DataFrame, output_path: Path):
    df = comparison_df.copy().reset_index(drop=True)
    x = np.arange(len(df))
    width = 0.38

    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, df["scaled_kinetic_flux_for_comparison"], width=width, label="kinetic model")
    plt.bar(x + width / 2, df["gem_flux_raw"], width=width, label="GEM after constraining reactions")
    plt.xticks(x, df["dynamic_reaction"], rotation=45, ha="right")
    plt.xlabel("Reaction")
    plt.ylabel("Flux(mmol gDW-1 h-1)")
    plt.title("Flux comparison of unconstrained reactions between the kinetic model and constrained GEMs")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_all_outputs(
    baseline_flux_df: pd.DataFrame,
    kinetic_final_flux: pd.Series,
    sens_summary_df: pd.DataFrame,
    sens_detail_df: pd.DataFrame,
    top5_df: pd.DataFrame,
    bottom5_df: pd.DataFrame,
    selected10_df: pd.DataFrame,
    gem_constraint_df: pd.DataFrame,
    gem_attempt_summary_df: pd.DataFrame,
    remaining8_cmp_df: pd.DataFrame,
    all18_gem_df: pd.DataFrame,
):
    baseline_flux_df.to_csv(OUTPUT_DIR / "optimized_flux_timeseries_18.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame({
        "reaction": kinetic_final_flux.index,
        "pathway": [get_pathway(rxn) for rxn in kinetic_final_flux.index],
        "kinetic_model_final_flux": kinetic_final_flux.values,
        "gem_reaction_id": [REACTION_MAP[rxn] for rxn in kinetic_final_flux.index],
        "scaled_gem_flux_equivalent": [SCALE_FACTOR * float(v) for v in kinetic_final_flux.values],
        "scale_factor": SCALE_FACTOR,
    }).to_csv(OUTPUT_DIR / "optimized_final_flux_18.csv", index=False, encoding="utf-8-sig")

    sens_summary_df.to_csv(OUTPUT_DIR / "reaction_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    sens_detail_df.to_csv(OUTPUT_DIR / "reaction_sensitivity_detail_matrix.csv", index=False, encoding="utf-8-sig")
    top5_df.to_csv(OUTPUT_DIR / "top5_high_sensitivity_reactions.csv", index=False, encoding="utf-8-sig")
    bottom5_df.to_csv(OUTPUT_DIR / "bottom5_low_sensitivity_reactions.csv", index=False, encoding="utf-8-sig")
    selected10_df.to_csv(OUTPUT_DIR / "selected_10_reactions_for_gem_constraining.csv", index=False, encoding="utf-8-sig")
    gem_constraint_df.to_csv(OUTPUT_DIR / "gem_selected_10_constraints.csv", index=False, encoding="utf-8-sig")
    gem_attempt_summary_df.to_csv(OUTPUT_DIR / "gem_constraint_attempt_summary.csv", index=False, encoding="utf-8-sig")
    remaining8_cmp_df.to_csv(OUTPUT_DIR / "gem_selected_10_remaining_8_comparison.csv", index=False, encoding="utf-8-sig")
    all18_gem_df.to_csv(OUTPUT_DIR / "gem_selected_10_all_18_result.csv", index=False, encoding="utf-8-sig")

    plot_sensitivity_bar(sens_summary_df, OUTPUT_DIR / "reaction_sensitivity_bar.png")
    plot_remaining_8_comparison(remaining8_cmp_df, OUTPUT_DIR / "remaining_8_scaled_kinetic_vs_gem.png")

    excel_path = OUTPUT_DIR / "reaction_sensitivity_gem_validation_summary.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        sens_summary_df.to_excel(writer, sheet_name="sensitivity_summary", index=False)
        sens_detail_df.to_excel(writer, sheet_name="sensitivity_detail", index=False)
        selected10_df.to_excel(writer, sheet_name="selected_10", index=False)
        gem_constraint_df.to_excel(writer, sheet_name="gem_constraints", index=False)
        gem_attempt_summary_df.to_excel(writer, sheet_name="gem_attempts", index=False)
        remaining8_cmp_df.to_excel(writer, sheet_name="remaining_8_compare", index=False)
        all18_gem_df.to_excel(writer, sheet_name="all_18_gem_result", index=False)

    print(f"\n所有结果已保存到：{OUTPUT_DIR.resolve()}")
    print(f"Excel 汇总文件：{excel_path.resolve()}")


# =========================
# 8. 主程序
# =========================
def main():
    print("=" * 90)
    print("开始执行：18 条反应灵敏度分析 + 选 10 条约束 GEM + 剩余 8 条对比")
    print("=" * 90)

    print(f"读取优化参数：{OPTIMIZED_PARAMS_CSV}")
    optimized_params = load_optimized_parameters(OPTIMIZED_PARAMS_CSV)
    print(f"优化参数数量：{len(optimized_params)}")

    print("\n[1/5] 构建优化后的动力学模型并运行基线仿真...")
    _, baseline_flux_df, kinetic_final_flux = run_baseline_optimized_model(optimized_params)
    print("最后时刻 18 条反应通量：")
    print(pd.DataFrame({
        "reaction": kinetic_final_flux.index,
        "pathway": [get_pathway(r) for r in kinetic_final_flux.index],
        "final_flux": kinetic_final_flux.values,
        "final_flux_x_6.12_for_gem": [SCALE_FACTOR * float(v) for v in kinetic_final_flux.values],
    }).to_string(index=False))

    print("\n[2/5] 进行反应层面局部归一化灵敏度分析...")
    sens_summary_df, sens_detail_df = calculate_reaction_sensitivity(
        optimized_params=optimized_params,
        baseline_final_flux=kinetic_final_flux,
    )

    print("\n灵敏度分析排序结果：")
    print(sens_summary_df[[
        "sensitivity_rank", "reaction", "pathway", "baseline_final_flux", "mean_abs_sensitivity", "max_abs_sensitivity", "self_sensitivity", "status"
    ]].to_string(index=False))

    print(f"\n[3/5] 选择灵敏度最高 {N_SELECT_EACH_SIDE} 条与最低 {N_SELECT_EACH_SIDE} 条反应...")
    top5_df, bottom5_df, selected10_df = select_top_bottom_reactions(sens_summary_df)
    top_reactions = top5_df["reaction"].tolist()
    bottom_reactions = bottom5_df["reaction"].tolist()
    selected_reactions = selected10_df["reaction"].tolist()

    print(f"\n灵敏度最高 {N_SELECT_EACH_SIDE} 条反应：")
    print(top5_df[["reaction", "pathway", "mean_abs_sensitivity"]].to_string(index=False))
    print(f"\n灵敏度最低 {N_SELECT_EACH_SIDE} 条反应：")
    print(bottom5_df[["reaction", "pathway", "mean_abs_sensitivity"]].to_string(index=False))
    print("\n将约束到 GEM 中的 10 条反应：", selected_reactions)

    print("\n[4/5] 将这 10 条反应最后时刻通量约束到 GEM 并按回退策略求解...")
    model, solution, gem_constraint_df, gem_attempt_summary_df, constraint_mode_used = solve_gem_with_fallback_strategy(
        top_reactions=top_reactions,
        bottom_reactions=bottom_reactions,
        kinetic_final_flux=kinetic_final_flux,
    )

    print(f"GEM 求解成功，使用策略 = {constraint_mode_used}")
    print(f"GEM objective value = {float(solution.objective_value):.8g}")

    print("\n[5/5] 提取剩余 8 条反应，并将动力学通量 ×6.12 后与 GEM 输出对比...")
    remaining8_cmp_df = build_remaining_comparison(
        solution=solution,
        selected_reactions=selected_reactions,
        kinetic_final_flux=kinetic_final_flux,
    )
    all18_gem_df = build_all_18_gem_result_table(
        solution=solution,
        selected_reactions=selected_reactions,
        kinetic_final_flux=kinetic_final_flux,
    )

    print("\nGEM 约束策略尝试结果：")
    print(gem_attempt_summary_df.to_string(index=False))

    print("\n剩余 8 条反应对比结果：")
    print(remaining8_cmp_df.to_string(index=False))

    save_all_outputs(
        baseline_flux_df=baseline_flux_df,
        kinetic_final_flux=kinetic_final_flux,
        sens_summary_df=sens_summary_df,
        sens_detail_df=sens_detail_df,
        top5_df=top5_df,
        bottom5_df=bottom5_df,
        selected10_df=selected10_df,
        gem_constraint_df=gem_constraint_df,
        gem_attempt_summary_df=gem_attempt_summary_df,
        remaining8_cmp_df=remaining8_cmp_df,
        all18_gem_df=all18_gem_df,
    )

    print("\n完成。")


if __name__ == "__main__":
    main()
