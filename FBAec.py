# -*- coding: utf-8 -*-
import cobra
import pandas as pd
import numpy as np


# 1. 读取模型
model = cobra.io.load_matlab_model('ecYeast.mat')


# 1.1 放宽葡萄糖摄取能力



glucose_uptake_lb = -10

glc_rxn = model.reactions.get_by_id("r_1714")
glc_rxn.lower_bound = glucose_uptake_lb

print("葡萄糖交换反应:", glc_rxn.reaction)
print("放宽后 r_1714 的 bounds =", glc_rxn.bounds)


# 2. 设置目标函数

# 你原来写的是 r_1714，这里先保留
# 但如果 r_1714 是葡萄糖交换反应，这个目标函数设置通常不太合适
model.objective = "r_1714"


# 3. 设置固定稀释速率列表

dilution_rates = [0.027, 0.051, 0.118, 0.154, 0.207, 0.249, 0.316]

# 4. 需要保存通量的反应列表

target_reactions = [
    "r_0300",
    "r_0302",
    "r_0450",
    "r_0451",
    "r_0466",
    "r_0467",
    "r_0486",
    "r_0534",
    "r_0886",
    "r_0889",
    "r_0893",
    "r_0962",
    "r_1021",
    "r_1054",
    "r_1049",
    "r_1048",
    "r_1050",
    "r_0959",
    "r_0713",
    "r_0831",
    "r_0958",
    "r_0961"
]

target_reactions = [rid.strip() for rid in target_reactions]

# 可选：把葡萄糖交换反应和生长反应也保存下来，方便检查
extra_reactions = ["r_1714", "r_2111"]
for rid in extra_reactions:
    if rid not in target_reactions:
        target_reactions.append(rid)


# 5. 检查反应是否存在

model_reaction_ids = {rxn.id for rxn in model.reactions}
missing_reactions = [rid for rid in target_reactions if rid not in model_reaction_ids]

if missing_reactions:
    raise ValueError(f"以下反应在模型中不存在，请检查ID是否正确：{missing_reactions}")

if "r_2111" not in model_reaction_ids:
    raise ValueError("模型中不存在 r_2111，请检查该反应ID。")


# 6. 循环不同稀释速率进行求解

results = []

for D in dilution_rates:
    print(f"正在求解固定稀释速率 D = {D} ...")

    with model as m:
        # 固定稀释速率
        m.reactions.get_by_id("r_2111").bounds = (D, D)

        # 再次确保葡萄糖摄取能力已放宽
        m.reactions.get_by_id("r_1714").lower_bound = glucose_uptake_lb

        # 求解
        solution = m.optimize()

        row = {
            "dilution_rate": D,
            "status": solution.status,
            "objective_value": np.nan
        }

        if solution.status == "optimal":
            row["objective_value"] = solution.objective_value
            for rid in target_reactions:
                row[rid] = solution.fluxes[rid]
        else:
            print(f"警告：D = {D} 时模型求解状态为 {solution.status}")
            for rid in target_reactions:
                row[rid] = np.nan

        results.append(row)


# 7. 结果保存

results_df = pd.DataFrame(results)

results_df.to_csv("fluxes_by_dilution_glucose_relaxed.csv", index=False, encoding="utf-8-sig")
results_df.to_excel("fluxes_by_dilution_glucose_relaxed.xlsx", index=False)

print("\n计算完成，结果已保存为：")
print("1. ecfluxes_by_dilution_glucose_relaxed.csv")
print("2. ecfluxes_by_dilution_glucose_relaxed.xlsx")

print("\n结果预览：")
print(results_df)