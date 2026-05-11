# -*- coding: utf-8 -*-



import warnings
from pathlib import Path

import cobra
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cobra.util.array import create_stoichiometric_matrix



MODEL_FILE = "yeast-GEM.mat"


FLUX_TIMESERIES_FILE = "optimized_flux_timeseries.csv"

OUTPUT_DIR = Path("timeseries_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)



OBJECTIVE_RXN = "r_1714"
OBJECTIVE_DIRECTION = "max"
GLC_UPTAKE_LB = -10

DILUTION_RXN = "r_2111"


FIXED_DILUTION_VALUE = None   


scale_factor = 6.12
zero_tol = 1e-9
zero_relax = 1e-4



BOUND_MODE = "original_wide"


BOUND_CONFLICT_POLICY = "fail"


FLUX_SIGN_CORRECTION = {}


SAVE_FULL_EXCEL = False



reaction_map = {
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



skip_reactions = {
    "vCIT1", "vACO", "vFUM", "vZWF", "vGLK",
    "vGND", "vSDH", "vTKLRS", "vTKLEF", "vTAL"
}



important_20_rxns_preferred = [
    "r_0467",
    "r_0534",
    "r_0886",
    "r_1166",
    "r_1714",
    "r_0958",
    "r_1667",
    "r_2132",
    "r_0962",
    "r_0001",
    "r_0714",
    "r_0450",
    "r_0452",
    "r_0719",
    "r_0892",
    "r_0486",
    "r_1112",
    "r_1000",
    "r_1048",
    "r_1087",
]



important_metabolite_keywords = [
    "glucose",
    "glucose 6-phosphate",
    "fructose 6-phosphate",
    "fructose 1,6-bisphosphate",
    "glyceraldehyde 3-phosphate",
    "3-phosphoglycerate",
    "phosphoenolpyruvate",
    "pyruvate",
    "acetaldehyde",
    "acetate",
    "acetyl-coa",
    "citrate",
    "2-oxoglutarate",
    "succinate",
    "fumarate",
    "malate",
    "oxaloacetate",
    "ribulose 5-phosphate",
    "ribose 5-phosphate",
    "nadph",
]


INITIAL_CONCENTRATIONS = {}

CLIP_NEGATIVE_CONCENTRATION = False



def read_flux_table(path):
    """读取 csv/xlsx 时序通量表。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到通量时序文件：{path}")

    if path.suffix.lower() in [".xlsx", ".xls"]:
        data = pd.read_excel(path)
    else:
        data = pd.read_csv(path, encoding="utf-8-sig")

    data = data.dropna(how="all").copy()
    if data.empty:
        raise ValueError("通量时序表为空。")

    return data


def detect_time_column(fluxdata):
    """自动识别时间列。"""
    candidates = ["time", "Time", "t", "T", "时间", "Time(s)", "time_s"]
    for c in candidates:
        if c in fluxdata.columns:
            return c
    raise ValueError(
        "通量时序表中没有找到时间列。请将时间列命名为 time、Time、t、T 或 时间。"
    )


def validate_inputs(base_model, fluxdata, time_col):
    """检查模型、时序通量表和映射关系。"""
    required_cols = list(reaction_map.keys())
    missing_cols = [col for col in required_cols if col not in fluxdata.columns]
    if missing_cols:
        raise ValueError(f"时序通量表缺少这些动力学通量列: {missing_cols}")

    if time_col not in fluxdata.columns:
        raise ValueError(f"时序通量表缺少时间列：{time_col}")

    for rxn_id in [OBJECTIVE_RXN]:
        try:
            base_model.reactions.get_by_id(rxn_id)
        except KeyError:
            raise KeyError(f"反应 {rxn_id} 不在模型中，请检查 OBJECTIVE_RXN。")

    if DILUTION_RXN is not None:
        try:
            base_model.reactions.get_by_id(DILUTION_RXN)
        except KeyError:
            warnings.warn(f"DILUTION_RXN={DILUTION_RXN} 不在模型中，将不会固定稀释速率。")

    for flux_name, rxn_id in reaction_map.items():
        if rxn_id is None:
            raise ValueError(f"{flux_name} 尚未填写 yeast-GEM reaction ID。")
        try:
            base_model.reactions.get_by_id(rxn_id)
        except KeyError:
            raise KeyError(f"{flux_name} 对应的 reaction ID '{rxn_id}' 不在模型中，请检查。")


def get_bound_multiplier():
    """根据 BOUND_MODE 返回上下界倍率。"""
    if BOUND_MODE == "original_wide":
        return 0.1, 10.0
    if BOUND_MODE == "tight_20pct":
        return 0.8, 1.2
    raise ValueError("BOUND_MODE 只能是 'original_wide' 或 'tight_20pct'。")


def apply_constraints_from_row(model, row, time_value):
    """根据某一时间点的动力学通量，对 GEM 施加约束。"""
    lower_factor, upper_factor = get_bound_multiplier()
    skipped = []
    applied = []

    for flux_name, rxn_id in reaction_map.items():
        if flux_name in skip_reactions or rxn_id in skip_reactions:
            skipped.append((flux_name, rxn_id, "in skip_reactions"))
            continue

        flux_value = float(row[flux_name])
        sign = float(FLUX_SIGN_CORRECTION.get(flux_name, 1.0))
        scaled_flux = scale_factor * sign * flux_value

        rxn = model.reactions.get_by_id(rxn_id)

        if abs(scaled_flux) < zero_tol:
            new_lb = -zero_relax
            new_ub = zero_relax
        else:
            candidate1 = lower_factor * scaled_flux
            candidate2 = upper_factor * scaled_flux
            new_lb = min(candidate1, candidate2)
            new_ub = max(candidate1, candidate2)

        final_lb = max(rxn.lower_bound, new_lb)
        final_ub = min(rxn.upper_bound, new_ub)

        if final_lb > final_ub:
            msg = (
                f"time={time_value}: 反应 {flux_name} ({rxn_id}) 约束冲突。"
                f" scaled_flux={scaled_flux}, new_bounds=({new_lb}, {new_ub}), "
                f"model_bounds={rxn.bounds}, final_bounds=({final_lb}, {final_ub})。"
                f"可检查通量方向，或在 FLUX_SIGN_CORRECTION 中设置 {flux_name}: -1，"
                f"或将 BOUND_CONFLICT_POLICY 改为 'skip'。"
            )
            if BOUND_CONFLICT_POLICY == "skip":
                skipped.append((flux_name, rxn_id, msg))
                continue
            raise ValueError(msg)

        rxn.bounds = (final_lb, final_ub)
        applied.append((flux_name, rxn_id, final_lb, final_ub))

    return applied, skipped


def set_common_constraints(model, row):
    """设置目标函数、葡萄糖摄取下界和稀释速率。"""
    model.objective = OBJECTIVE_RXN
    model.objective.direction = OBJECTIVE_DIRECTION
    model.reactions.get_by_id(OBJECTIVE_RXN).lower_bound = GLC_UPTAKE_LB

    if DILUTION_RXN is None:
        return

    if DILUTION_RXN not in [r.id for r in model.reactions]:
        return

    if "D" in row.index and not pd.isna(row["D"]):
        d_value = float(row["D"])
        model.reactions.get_by_id(DILUTION_RXN).bounds = (d_value, d_value)
    elif FIXED_DILUTION_VALUE is not None:
        d_value = float(FIXED_DILUTION_VALUE)
        model.reactions.get_by_id(DILUTION_RXN).bounds = (d_value, d_value)


def safe_file_label(x):
    """把时间值转成适合文件名/日志的格式。"""
    try:
        return f"{float(x):.4f}".rstrip("0").rstrip(".")
    except Exception:
        return str(x).replace(" ", "_")


def choose_existing_rxns(model, preferred_ids, n=20):
    """按 preferred_ids 优先选择存在于模型中的 n 个反应，不足则用模型前面的反应补足。"""
    selected = []
    all_ids = [r.id for r in model.reactions]

    for rid in preferred_ids:
        if rid in all_ids and rid not in selected:
            selected.append(rid)

    if len(selected) < n:
        for rid in all_ids:
            if rid not in selected:
                selected.append(rid)
            if len(selected) >= n:
                break

    return selected[:n]


def score_metabolite_for_keyword(met, keyword):
    """给关键词匹配到的代谢物打分，优先 cytosol/c/cellular。"""
    keyword = keyword.lower()
    text = f"{met.id} {met.name}".lower()

    if keyword not in text:
        return -1

    score = 1
    if met.name.lower() == keyword:
        score += 5
    if met.id.lower() == keyword:
        score += 5

    comp = str(getattr(met, "compartment", "")).lower()
    if comp in {"c", "cytosol", "cytoplasm", "cytoplasmic"}:
        score += 3
    if "cytosol" in text or "cytoplasm" in text:
        score += 2
    if "mitochond" in text:
        score -= 1
    if "extracellular" in text or comp in {"e", "extracellular"}:
        score -= 2

    return score


def choose_important_metabolites(model, keywords, n=20):
    """用关键词从模型中自动挑选重要代谢物。"""
    selected = []
    selected_ids = set()

    for kw in keywords:
        candidates = []
        for met in model.metabolites:
            score = score_metabolite_for_keyword(met, kw)
            if score >= 0:
                candidates.append((score, met.id, met))

        candidates.sort(key=lambda x: (-x[0], x[1]))

        for _, _, met in candidates:
            if met.id not in selected_ids:
                selected.append(met.id)
                selected_ids.add(met.id)
                break

        if len(selected) >= n:
            break

    # 若关键词没有凑满 20 个，则按连接反应数量补充代谢物
    if len(selected) < n:
        mets_sorted = sorted(
            model.metabolites,
            key=lambda m: len(m.reactions),
            reverse=True
        )
        for met in mets_sorted:
            if met.id not in selected_ids:
                selected.append(met.id)
                selected_ids.add(met.id)
            if len(selected) >= n:
                break

    return selected[:n]


def get_metabolite_label(model, met_id):
    """用于作图的代谢物标签。"""
    met = model.metabolites.get_by_id(met_id)
    if met.name:
        return f"{met.name}\n({met.id})"
    return met.id


def get_reaction_label(model, rxn_id):
    """用于作图的反应标签。"""
    rxn = model.reactions.get_by_id(rxn_id)
    if rxn.name:
        return f"{rxn_id}\n{rxn.name}"
    return rxn_id


def calc_net_and_turnover(S, flux_vector):
    """
    计算：
    1. net_rate = S·v
    2. turnover_rate = 0.5*(总生成通量 + 总消耗通量)
    """
    net_rate = S.dot(flux_vector)

    # 生产/消耗计算，考虑可逆反应负通量
    S_pos = np.maximum(S, 0.0)
    S_neg_abs = np.maximum(-S, 0.0)
    v_pos = np.maximum(flux_vector, 0.0)
    v_neg_abs = np.maximum(-flux_vector, 0.0)

    production = S_pos.dot(v_pos) + S_neg_abs.dot(v_neg_abs)
    consumption = S_neg_abs.dot(v_pos) + S_pos.dot(v_neg_abs)
    turnover = 0.5 * (production + consumption)

    return net_rate, turnover


def integrate_concentration(time_values, net_rate_df, metabolite_ids):
    """
    根据 net_rate = dC/dt 用梯形积分估计 C(t)。
    注意：对于标准稳态 GEM，内部代谢物 net_rate 通常接近 0。
    """
    time_values = np.asarray(time_values, dtype=float)
    net_values = net_rate_df[metabolite_ids].to_numpy(dtype=float)

    conc = np.zeros_like(net_values, dtype=float)

    for j, met_id in enumerate(metabolite_ids):
        conc[0, j] = float(INITIAL_CONCENTRATIONS.get(met_id, 0.0))

    for i in range(1, len(time_values)):
        dt = time_values[i] - time_values[i - 1]
        if not np.isfinite(dt):
            dt = 0.0
        conc[i, :] = conc[i - 1, :] + 0.5 * (net_values[i - 1, :] + net_values[i, :]) * dt
        if CLIP_NEGATIVE_CONCENTRATION:
            conc[i, :] = np.maximum(conc[i, :], 0.0)

    conc_df = pd.DataFrame(conc, columns=metabolite_ids)
    return conc_df


def make_20_panel_plot(
    time_values,
    data_df,
    selected_ids,
    title,
    y_label,
    output_path,
    label_func=None,
):
    """生成 20 个子图的趋势图。"""
    selected_ids = [x for x in selected_ids if x in data_df.columns]
    if not selected_ids:
        warnings.warn(f"{title}: 没有可绘制的数据列。")
        return

    n = len(selected_ids)
    nrows, ncols = 4, 5

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 9), dpi=200)
    axes = axes.flatten()

    for i, data_id in enumerate(selected_ids[:20]):
        ax = axes[i]
        ax.plot(time_values, data_df[data_id].to_numpy(dtype=float), linewidth=1.5)
        label = label_func(data_id) if label_func is not None else data_id
        ax.set_title(label, fontsize=8)
        ax.set_xlabel("Time", fontsize=7)
        ax.set_ylabel(y_label, fontsize=7)
        ax.tick_params(axis="both", labelsize=7)
        ax.grid(True, alpha=0.25)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    print("===== 读取输入文件 =====")
    fluxdata = read_flux_table(FLUX_TIMESERIES_FILE)
    time_col = detect_time_column(fluxdata)

    fluxdata = fluxdata[fluxdata[time_col].notna()].copy()
    fluxdata = fluxdata.sort_values(time_col).reset_index(drop=True)

    print(f"时序通量文件: {FLUX_TIMESERIES_FILE}")
    print(f"时间列: {time_col}")
    print(f"时间点数量: {len(fluxdata)}")
    print(f"时间范围: {fluxdata[time_col].iloc[0]} -> {fluxdata[time_col].iloc[-1]}")

    print("\n===== 读取 yeast-GEM 模型 =====")
    base_model = cobra.io.load_matlab_model(MODEL_FILE)
    validate_inputs(base_model, fluxdata, time_col)

    all_rxn_ids = [rxn.id for rxn in base_model.reactions]
    all_met_ids = [met.id for met in base_model.metabolites]

    print(f"模型反应数量: {len(all_rxn_ids)}")
    print(f"模型代谢物数量: {len(all_met_ids)}")

    selected_20_rxns = choose_existing_rxns(base_model, important_20_rxns_preferred, n=20)
    selected_20_mets = choose_important_metabolites(base_model, important_metabolite_keywords, n=20)

    print("\n===== 20 个用于绘图的重要反应 =====")
    for rid in selected_20_rxns:
        rxn = base_model.reactions.get_by_id(rid)
        print(f"{rid:10s} | {rxn.name}")

    print("\n===== 20 个用于绘图的重要代谢物 =====")
    for mid in selected_20_mets:
        met = base_model.metabolites.get_by_id(mid)
        print(f"{mid:15s} | {met.name} | compartment={met.compartment}")

    print("\n===== 构建化学计量矩阵 S =====")
    # S 维度：metabolites × reactions，顺序与 base_model.metabolites / base_model.reactions 一致
    S = np.asarray(create_stoichiometric_matrix(base_model, array_type="dense"), dtype=float)

    print("\n===== 开始逐时间点约束并求解 yeast-GEM =====")
    flux_rows = []
    net_rate_rows = []
    turnover_rows = []
    status_rows = []

    for idx, row in fluxdata.iterrows():
        time_value = row[time_col]

        model = base_model.copy()

        try:
            set_common_constraints(model, row)
            applied, skipped = apply_constraints_from_row(model, row, time_value)

            solution = model.optimize()
            if solution.status != "optimal":
                raise RuntimeError(f"模型求解失败，状态为: {solution.status}")

            flux_vector = solution.fluxes.reindex(all_rxn_ids).to_numpy(dtype=float)

            net_rate, turnover = calc_net_and_turnover(S, flux_vector)

            flux_record = {
                "time": time_value,
                "status": solution.status,
                "objective_value": float(solution.objective_value) if solution.objective_value is not None else np.nan,
            }
            flux_record.update(dict(zip(all_rxn_ids, flux_vector)))
            flux_rows.append(flux_record)

            net_record = {"time": time_value}
            net_record.update(dict(zip(all_met_ids, net_rate)))
            net_rate_rows.append(net_record)

            turnover_record = {"time": time_value}
            turnover_record.update(dict(zip(all_met_ids, turnover)))
            turnover_rows.append(turnover_record)

            status_rows.append({
                "time": time_value,
                "status": solution.status,
                "objective_value": flux_record["objective_value"],
                "applied_constraints": len(applied),
                "skipped_constraints": len(skipped),
                "message": "success",
            })

            if idx % 100 == 0 or idx == len(fluxdata) - 1:
                print(
                    f"[{idx + 1:5d}/{len(fluxdata)}] "
                    f"time={safe_file_label(time_value)} success, "
                    f"objective={flux_record['objective_value']:.6g}"
                )

        except Exception as e:
            msg = str(e)
            print(f"[{idx + 1:5d}/{len(fluxdata)}] time={safe_file_label(time_value)} failed: {msg}")

            flux_record = {
                "time": time_value,
                "status": "failed",
                "objective_value": np.nan,
            }
            flux_record.update({rid: np.nan for rid in all_rxn_ids})
            flux_rows.append(flux_record)

            net_record = {"time": time_value}
            net_record.update({mid: np.nan for mid in all_met_ids})
            net_rate_rows.append(net_record)

            turnover_record = {"time": time_value}
            turnover_record.update({mid: np.nan for mid in all_met_ids})
            turnover_rows.append(turnover_record)

            status_rows.append({
                "time": time_value,
                "status": "failed",
                "objective_value": np.nan,
                "applied_constraints": np.nan,
                "skipped_constraints": np.nan,
                "message": msg,
            })

    print("\n===== 整理并保存结果 =====")
    all_flux_df = pd.DataFrame(flux_rows)
    all_net_rate_df = pd.DataFrame(net_rate_rows)
    all_turnover_df = pd.DataFrame(turnover_rows)
    status_df = pd.DataFrame(status_rows)

    # 浓度估计：C(t)=C0+∫S·v dt
    conc_only_df = integrate_concentration(
        time_values=all_net_rate_df["time"].to_numpy(dtype=float),
        net_rate_df=all_net_rate_df,
        metabolite_ids=all_met_ids,
    )
    all_conc_df = pd.concat([all_net_rate_df[["time"]].reset_index(drop=True), conc_only_df], axis=1)

    # 精选表
    selected_flux_df = all_flux_df[["time", "status", "objective_value"] + selected_20_rxns].copy()
    selected_conc_df = all_conc_df[["time"] + selected_20_mets].copy()
    selected_net_rate_df = all_net_rate_df[["time"] + selected_20_mets].copy()
    selected_turnover_df = all_turnover_df[["time"] + selected_20_mets].copy()

    # 保存 CSV
    all_flux_path = OUTPUT_DIR / "all_reaction_flux_timeseries.csv"
    all_net_path = OUTPUT_DIR / "all_metabolite_net_rate_timeseries.csv"
    all_conc_path = OUTPUT_DIR / "all_metabolite_concentration_timeseries.csv"
    all_turnover_path = OUTPUT_DIR / "all_metabolite_turnover_timeseries.csv"
    selected_flux_path = OUTPUT_DIR / "selected_20_reaction_flux_timeseries.csv"
    selected_conc_path = OUTPUT_DIR / "selected_20_metabolite_concentration_timeseries.csv"
    selected_turnover_path = OUTPUT_DIR / "selected_20_metabolite_turnover_timeseries.csv"
    status_path = OUTPUT_DIR / "run_status_summary.csv"

    all_flux_df.to_csv(all_flux_path, index=False, encoding="utf-8-sig")
    all_net_rate_df.to_csv(all_net_path, index=False, encoding="utf-8-sig")
    all_conc_df.to_csv(all_conc_path, index=False, encoding="utf-8-sig")
    all_turnover_df.to_csv(all_turnover_path, index=False, encoding="utf-8-sig")
    selected_flux_df.to_csv(selected_flux_path, index=False, encoding="utf-8-sig")
    selected_conc_df.to_csv(selected_conc_path, index=False, encoding="utf-8-sig")
    selected_turnover_df.to_csv(selected_turnover_path, index=False, encoding="utf-8-sig")
    status_df.to_csv(status_path, index=False, encoding="utf-8-sig")

    # 保存精选 Excel
    selected_excel_path = OUTPUT_DIR / "timeseries_selected_results.xlsx"
    with pd.ExcelWriter(selected_excel_path, engine="openpyxl") as writer:
        status_df.to_excel(writer, sheet_name="run_status_summary", index=False)
        selected_flux_df.to_excel(writer, sheet_name="selected_20_flux", index=False)
        selected_conc_df.to_excel(writer, sheet_name="selected_20_conc", index=False)
        selected_net_rate_df.to_excel(writer, sheet_name="selected_20_net_rate", index=False)
        selected_turnover_df.to_excel(writer, sheet_name="selected_20_turnover", index=False)

    # 可选：保存完整 Excel
    if SAVE_FULL_EXCEL:
        full_excel_path = OUTPUT_DIR / "timeseries_full_results.xlsx"
        with pd.ExcelWriter(full_excel_path, engine="openpyxl") as writer:
            status_df.to_excel(writer, sheet_name="run_status_summary", index=False)
            all_flux_df.to_excel(writer, sheet_name="all_reaction_flux", index=False)
            all_conc_df.to_excel(writer, sheet_name="all_metabolite_conc", index=False)
            all_net_rate_df.to_excel(writer, sheet_name="all_metabolite_net", index=False)
            all_turnover_df.to_excel(writer, sheet_name="all_metabolite_turnover", index=False)

    # 画图
    print("\n===== 生成趋势图 =====")
    flux_fig_path = OUTPUT_DIR / "selected_20_reaction_flux_timeseries.png"
    conc_fig_path = OUTPUT_DIR / "selected_20_metabolite_concentration_timeseries.png"
    turnover_fig_path = OUTPUT_DIR / "selected_20_metabolite_turnover_timeseries.png"

    time_values = all_flux_df["time"].to_numpy(dtype=float)

    make_20_panel_plot(
        time_values=time_values,
        data_df=selected_flux_df,
        selected_ids=selected_20_rxns,
        title="Selected 20 reaction flux trajectories in yeast-GEM",
        y_label="Flux",
        output_path=flux_fig_path,
        label_func=lambda rid: get_reaction_label(base_model, rid),
    )

    make_20_panel_plot(
        time_values=all_conc_df["time"].to_numpy(dtype=float),
        data_df=selected_conc_df,
        selected_ids=selected_20_mets,
        title="Selected 20 metabolite concentration trajectories estimated from S·v integration",
        y_label="Estimated concentration",
        output_path=conc_fig_path,
        label_func=lambda mid: get_metabolite_label(base_model, mid),
    )

    make_20_panel_plot(
        time_values=all_turnover_df["time"].to_numpy(dtype=float),
        data_df=selected_turnover_df,
        selected_ids=selected_20_mets,
        title="Selected 20 metabolite turnover trajectories in yeast-GEM",
        y_label="Turnover flux",
        output_path=turnover_fig_path,
        label_func=lambda mid: get_metabolite_label(base_model, mid),
    )

    n_success = int((status_df["status"] == "optimal").sum())
    n_failed = int((status_df["status"] != "optimal").sum())

    print("\n===== 全部完成 =====")
    print(f"成功时间点: {n_success}")
    print(f"失败时间点: {n_failed}")
    print(f"输出目录: {OUTPUT_DIR.resolve()}")
    print(f"1) 所有反应通量时序: {all_flux_path}")
    print(f"2) 所有代谢物净生成速率时序 S·v: {all_net_path}")
    print(f"3) 所有代谢物浓度估计时序: {all_conc_path}")
    print(f"4) 所有代谢物周转通量时序: {all_turnover_path}")
    print(f"5) 精选结果 Excel: {selected_excel_path}")
    print(f"6) 20 个重要反应通量图: {flux_fig_path}")
    print(f"7) 20 个重要代谢物浓度估计图: {conc_fig_path}")
    print(f"8) 20 个重要代谢物周转图: {turnover_fig_path}")

    if n_failed > 0:
        print("\n提示：存在失败时间点，请优先打开 run_status_summary.csv 查看 message。")
        print("常见原因是动力学通量方向与 GEM 反应方向相反。")
        print("可在 FLUX_SIGN_CORRECTION 中设置例如 {'vPGM': -1}，或把 BOUND_CONFLICT_POLICY 改为 'skip'。")

    print("\n科学解释提示：")
    print("标准 GEM/FBA 不能直接给出真实代谢物浓度。")
    print("all_metabolite_concentration_timeseries.csv 是由 S·v 积分得到的形式估计；")
    print("若内部代谢物 S·v≈0，则浓度曲线近似常数是正常现象。")
    print("此时 selected_20_metabolite_turnover_timeseries.png 更适合展示 GEM 层面的代谢物动态活跃程度。")


if __name__ == "__main__":
    main()
