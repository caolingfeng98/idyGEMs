import os
import textwrap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


flux_file = "all_reaction_flux_timeseries.csv"
model_file = "yeast-GEM.xlsx"

output_dir = "flux_figures"
os.makedirs(output_dir, exist_ok=True)


# =========================
# 2. 选取的 40 条反应
# =========================

selected_rxns = [
    "r_0467", "r_0534", "r_0886", "r_1166", "r_1714",
    "r_0958", "r_1667", "r_2132", "r_0962", "r_0216",
    "r_0001", "r_0714", "r_0450", "r_0452", "r_0719",
    "r_0892", "r_0486", "r_1112", "r_1000", "r_1087",

    "r_1088", "r_0982", "r_0984", "r_0226", "r_1054",
    "r_0097", "r_0096", "r_0352", "r_1110", "r_1049",
    "r_1254", "r_0893", "r_0366", "r_0439", "r_0438",
    "r_0770", "r_1048", "r_0476", "r_0472", "r_1050"
]


# =========================
# 3. 读取通量数据
# =========================

flux_df = pd.read_csv(flux_file)

# 去掉 t = 0 时失败的行，只保留 optimal
if "status" in flux_df.columns:
    flux_df = flux_df[flux_df["status"] == "optimal"].copy()

# 自动识别时间列
if "time" in flux_df.columns:
    time_col = "time"
elif "Time" in flux_df.columns:
    time_col = "Time"
else:
    time_col = flux_df.columns[0]

time = flux_df[time_col].to_numpy(dtype=float)




rxn_info = pd.read_excel(model_file, sheet_name="RXNS")

name_map = dict(zip(rxn_info["ID"], rxn_info["NAME"]))
subsystem_map = dict(zip(rxn_info["ID"], rxn_info["SUBSYSTEM"]))




def smooth_flux(y, window=31):
    """
    对通量曲线进行平滑处理。
    主要用于减少局部 0 值、突跳和锯齿对展示的影响。
    不改变整体变化趋势。
    """

    y = pd.Series(y.astype(float))

    # 将 inf 替换为 NaN
    y = y.replace([np.inf, -np.inf], np.nan)

    # 线性插值，处理缺失值
    y = y.interpolate(method="linear", limit_direction="both")

    # 处理孤立 0 值
    y_arr = y.to_numpy()
    y_fix = y_arr.copy()

    for i in range(1, len(y_arr) - 1):
        if y_arr[i] == 0:
            left = y_arr[i - 1]
            right = y_arr[i + 1]

            if left != 0 and right != 0:
                y_fix[i] = np.nan

    y_fix = pd.Series(y_fix).interpolate(method="linear", limit_direction="both")

    # 滚动平均平滑
    if window % 2 == 0:
        window += 1

    y_smooth = (
        y_fix
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .to_numpy()
    )

    return y_smooth



def wrap_text(text, width=24):
    """
    让反应名称自动换行，避免标题过长。
    """
    if not isinstance(text, str):
        return ""

    return "\n".join(textwrap.wrap(text, width=width))




def plot_reaction_panel(rxns, output_path, title):
    """
    将 20 条反应绘制在一张 5 × 4 的组合图中。
    """

    fig, axes = plt.subplots(
        nrows=5,
        ncols=4,
        figsize=(14, 16),
        dpi=300
    )

    axes = axes.flatten()

    for ax, rxn in zip(axes, rxns):

        if rxn not in flux_df.columns:
            ax.axis("off")
            print(f"Warning: {rxn} not found in flux data.")
            continue

        y = flux_df[rxn].to_numpy(dtype=float)
        y_smooth = smooth_flux(y, window=31)

        reaction_name = name_map.get(rxn, "")

        ax.plot(
            time,
            y_smooth,
            linewidth=1.8,
            color="#1f77b4"
        )

        ax.set_xlim(0, 200)

        ax.set_title(
            f"{rxn}\n{wrap_text(reaction_name, width=24)}",
            fontsize=8,
            pad=6
        )

        ax.grid(
            True,
            linestyle="--",
            linewidth=0.5,
            alpha=0.35
        )

        ax.tick_params(
            axis="both",
            labelsize=7,
            width=0.8,
            length=3
        )

        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))

        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    # 多余子图关闭
    for i in range(len(rxns), len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        title,
        fontsize=18,
        fontweight="bold",
        y=0.995
    )

    fig.supxlabel(
        "Time (s)",
        fontsize=14,
        y=0.03
    )

    fig.supylabel(
        r"Flux (mmol L$^{-1}$ s$^{-1}$)",
        fontsize=14,
        x=0.03
    )

    plt.subplots_adjust(
        top=0.95,
        bottom=0.06,
        left=0.08,
        right=0.98,
        hspace=0.75,
        wspace=0.35
    )

    fig.savefig(
        output_path,
        format="tiff",
        dpi=900,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)




rxns_1_20 = selected_rxns[:20]
rxns_21_40 = selected_rxns[20:]

plot_reaction_panel(
    rxns_1_20,
    os.path.join(output_dir, "reaction_flux_panels_01.tiff"),
    "Smoothed Reaction Flux Time Courses (1–20)"
)

plot_reaction_panel(
    rxns_21_40,
    os.path.join(output_dir, "reaction_flux_panels_02.tiff"),
    "Smoothed Reaction Flux Time Courses (21–40)"
)

print("Finished!")
print("Figures saved in:", output_dir)