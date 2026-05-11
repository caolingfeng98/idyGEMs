
# -*- coding: utf-8 -*-


import cobra
import pandas as pd
import numpy as np
from pathlib import Path


MODEL_FILE = "yeast-GEM.mat"
FLUX_FILE = "steady_fluxesall.csv"
OUTPUT_DIR = Path("batch_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


OBJECTIVE_RXN = "r_1714"   # 目标函数
GLC_UPTAKE_LB = -10        # 放宽葡萄糖摄取能力
DILUTION_RXN = "r_2111"    # 固定稀释速率对应反应

# 单位换算及限制参数
scale_factor = 6.12    # 单位换算
zero_tol = 1e-9        # 小于这个值就视为 0
zero_relax = 1e-4      # 0 通量时给的小松弛区间 [-zero_relax, zero_relax]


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


target_rxns = ["r_0713", "r_0831", "r_0958", "r_0961"]

selected_22_rxns = [
    "r_0300", "r_0302", "r_0450", "r_0451", "r_0466", "r_0467",
    "r_0486", "r_0534", "r_0886", "r_0889", "r_0893", "r_0962",
    "r_1021", "r_1054", "r_1049", "r_1048", "r_1050", "r_0959",
    "r_0713", "r_0831", "r_0958", "r_0961"
]


def validate_inputs(base_model, fluxdata):
    """检查输入文件和映射是否有效。"""
    if "D" not in fluxdata.columns:
        raise ValueError("CSV 文件缺少第一列 D（稀释速率）。")

    required_cols = list(reaction_map.keys())
    missing_cols = [col for col in required_cols if col not in fluxdata.columns]
    if missing_cols:
        raise ValueError(f"CSV 文件缺少这些动力学通量列: {missing_cols}")

    unfilled = [k for k, v in reaction_map.items() if v is None]
    if unfilled:
        raise ValueError(f"下面这些反应还没有填写 yeast-GEM 对应 reaction ID: {unfilled}")

    # 检查 reaction_map 里的 reaction ID 是否存在
    for flux_name, rxn_id in reaction_map.items():
        try:
            base_model.reactions.get_by_id(rxn_id)
        except KeyError:
            raise KeyError(f"{flux_name} 对应的 reaction ID '{rxn_id}' 不在模型中，请检查。")

    # 检查 target_rxns 和 selected_22_rxns 是否存在
    for rxn_id in set(target_rxns + selected_22_rxns + [OBJECTIVE_RXN, DILUTION_RXN]):
        try:
            base_model.reactions.get_by_id(rxn_id)
        except KeyError:
            raise KeyError(f"反应 {rxn_id} 不在模型中，请检查。")

def format_d_value(d):
    """用于文件名或打印时的 D 格式。"""
    return f"{float(d):.3f}"

def apply_constraints_from_row(model, row):
    """根据某一行通量数据，对模型施加约束。"""
    for flux_name, rxn_id in reaction_map.items():
        if flux_name in skip_reactions or rxn_id in skip_reactions:
            continue

        flux_value = float(row[flux_name])
        rxn = model.reactions.get_by_id(rxn_id)


        scaled_flux = scale_factor * flux_value


        if abs(scaled_flux) < zero_tol:
            new_lb = -zero_relax
            new_ub = zero_relax
        else:
            candidate1 = 0.1 * scaled_flux
            candidate2 = 10 * scaled_flux
            new_lb = min(candidate1, candidate2)
            new_ub = max(candidate1, candidate2)

        # 与模型原始边界取交集，避免违反原模型方向性
        final_lb = max(rxn.lower_bound, new_lb)
        final_ub = min(rxn.upper_bound, new_ub)

        if final_lb > final_ub:
            raise ValueError(
                f"反应 {flux_name} ({rxn_id}) 最终上下界无效："
                f"final_lb={final_lb}, final_ub={final_ub}。"
                f"建议检查通量方向、单位换算或将该反应加入 skip_reactions。"
            )

        rxn.bounds = (final_lb, final_ub)

def build_result_row(d_value, flux_series, rxn_list, status, objective_value=np.nan):
    """把某次求解结果整理成一行。"""
    row = {
        "D": d_value,
        "status": status,
        "objective_value": objective_value,
    }
    for rxn_id in rxn_list:
        row[rxn_id] = flux_series.get(rxn_id, np.nan)
    return row


def main():
    print("===== 读取输入文件 =====")
    fluxdata = pd.read_csv(FLUX_FILE)
    fluxdata = fluxdata.dropna(how="all")   # 去掉全空行
    fluxdata = fluxdata[fluxdata["D"].notna()].copy()  # 去掉 D 为空的行

    if fluxdata.empty:
        raise ValueError("CSV 中没有有效的稀释速率数据。")


    fluxdata = fluxdata.drop_duplicates(subset=["D"]).sort_values(by="D").reset_index(drop=True)

    print("检测到的稀释速率：", ", ".join(format_d_value(d) for d in fluxdata["D"].tolist()))

    # 读入基础模型
    base_model = cobra.io.load_matlab_model(MODEL_FILE)
    validate_inputs(base_model, fluxdata)

    print("\n===== 映射反应信息 =====")
    for flux_name, rxn_id in reaction_map.items():
        rxn = base_model.reactions.get_by_id(rxn_id)
        print(f"{flux_name:8s} -> {rxn_id:7s} | {rxn.reaction} | bounds={rxn.bounds}")

    # 用于汇总的列表
    target_rows = []
    selected22_rows = []
    all_rows = []
    run_summary_rows = []

    # 所有反应 ID（保持模型顺序）
    all_rxn_ids = [rxn.id for rxn in base_model.reactions]

    print("\n===== 开始批量运行 =====")
    for _, row in fluxdata.iterrows():
        d_value = float(row["D"])
        d_str = format_d_value(d_value)
        print(f"\n--- 正在运行 D = {d_str} ---")

        # 每个 D 都从基础模型复制，避免前一个 D 的约束影响后一个 D
        model = base_model.copy()

        # 设置目标函数
        model.objective = OBJECTIVE_RXN

        # 放宽葡萄糖摄取能力
        model.reactions.get_by_id(OBJECTIVE_RXN).lower_bound = GLC_UPTAKE_LB

        # 固定当前稀释速率
        model.reactions.get_by_id(DILUTION_RXN).bounds = (d_value, d_value)

        try:
            # 施加动力学约束
            apply_constraints_from_row(model, row)

            # 求解
            solution = model.optimize()

            if solution.status != "optimal":
                raise RuntimeError(f"模型求解失败，状态为: {solution.status}")

            fluxes = solution.fluxes
            objective_value = float(solution.objective_value) if solution.objective_value is not None else np.nan

            # 记录三张总表
            target_rows.append(
                build_result_row(d_value, fluxes, target_rxns, solution.status, objective_value)
            )
            selected22_rows.append(
                build_result_row(d_value, fluxes, selected_22_rxns, solution.status, objective_value)
            )
            all_rows.append(
                build_result_row(d_value, fluxes, all_rxn_ids, solution.status, objective_value)
            )

            run_summary_rows.append({
                "D": d_value,
                "status": solution.status,
                "objective_value": objective_value,
                "message": "success"
            })

            print(f"D = {d_str} 求解成功，objective = {objective_value:.6f}")

        except Exception as e:
            error_msg = str(e)
            print(f"D = {d_str} 求解失败：{error_msg}")

            nan_fluxes = pd.Series(dtype=float)

            target_rows.append(
                build_result_row(d_value, nan_fluxes, target_rxns, "failed", np.nan)
            )
            selected22_rows.append(
                build_result_row(d_value, nan_fluxes, selected_22_rxns, "failed", np.nan)
            )
            all_rows.append(
                build_result_row(d_value, nan_fluxes, all_rxn_ids, "failed", np.nan)
            )

            run_summary_rows.append({
                "D": d_value,
                "status": "failed",
                "objective_value": np.nan,
                "message": error_msg
            })

    # 转成 DataFrame
    target_df = pd.DataFrame(target_rows).sort_values("D").reset_index(drop=True)
    selected22_df = pd.DataFrame(selected22_rows).sort_values("D").reset_index(drop=True)
    all_fluxes_df = pd.DataFrame(all_rows).sort_values("D").reset_index(drop=True)
    run_summary_df = pd.DataFrame(run_summary_rows).sort_values("D").reset_index(drop=True)

    # 保存 CSV
    target_csv = OUTPUT_DIR / "target_rxns_summary.csv"
    selected22_csv = OUTPUT_DIR / "selected_22_rxns_summary.csv"
    all_csv = OUTPUT_DIR / "all_rxns_summary.csv"
    summary_csv = OUTPUT_DIR / "run_status_summary.csv"

    target_df.to_csv(target_csv, index=False, encoding="utf-8-sig")
    selected22_df.to_csv(selected22_csv, index=False, encoding="utf-8-sig")
    all_fluxes_df.to_csv(all_csv, index=False, encoding="utf-8-sig")
    run_summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    # 保存 Excel
    excel_path = OUTPUT_DIR / "batch_flux_summary.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        target_df.to_excel(writer, sheet_name="target_rxns_summary", index=False)
        selected22_df.to_excel(writer, sheet_name="selected_22_rxns_summary", index=False)
        all_fluxes_df.to_excel(writer, sheet_name="all_rxns_summary", index=False)
        run_summary_df.to_excel(writer, sheet_name="run_status_summary", index=False)

    print("\n===== 全部运行完成 =====")
    print(f"1) target_rxns 总表已保存：{target_csv}")
    print(f"2) 指定22条反应总表已保存：{selected22_csv}")
    print(f"3) 全部反应总表已保存：{all_csv}")
    print(f"4) Excel 汇总文件已保存：{excel_path}")
    print(f"5) 运行状态汇总已保存：{summary_csv}")

if __name__ == "__main__":
    main()
