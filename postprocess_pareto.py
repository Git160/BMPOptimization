import numpy as np
import matplotlib.pyplot as plt
import os
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


# =============================================================================
# === 独立后处理脚本 (post_process.py) ===
# =============================================================================

def analyze_generation_results(result_folder, gen_number):
    """
    读取指定代数的结果文件，执行非支配排序，并生成分析图和文件。
    """
    print(f"Analyzing results for Generation {gen_number} in folder: {result_folder}")

    # 1. 构造文件路径
    csv_file = os.path.join(result_folder, f"objectives_gen_{gen_number}.csv")
    if not os.path.exists(csv_file):
        print(f"Error: File not found - {csv_file}")
        return

    # 2. 读取数据
    # 我们只需要'Cost'和'TN_Reduction'这两列来做排序
    # 注意，为了与pymoo内部计算一致，我们需要将TN_Reduction转为负数（因为是最小化问题）
    data = np.genfromtxt(csv_file, delimiter=',', skip_header=1, usecols=(1, 2))
    costs = data[:, 0]
    tn_reductions = -data[:, 1]  # 转换为最小化目标

    # 将目标函数值合并成pymoo期望的格式
    F = np.column_stack([costs, tn_reductions])
    print(f"Successfully loaded {len(F)} solutions from Generation {gen_number}.")

    # 3. 【核心逻辑】执行非支配排序
    nds = NonDominatedSorting()
    fronts = nds.do(F, only_non_dominated_front=False)

    # 打印每个等级的解的数量
    print("\n--- Non-Dominated Sorting Results ---")
    for i, front in enumerate(fronts):
        print(f"Front {i}: {len(front)} solutions")
        if i == 0:
            print(f"   -> These {len(front)} solutions form the Pareto-optimal front.")
    print("-------------------------------------\n")

    # 创建一个数组，用于存储每个个体对应的等级号
    ranks = np.full(len(F), -1, dtype=int)
    for i, front in enumerate(fronts):
        ranks[front] = i

    # 4. 生成带等级的新CSV文件
    output_csv_file = os.path.join(result_folder, f"objectives_gen_{gen_number}_ranked.csv")
    original_data = np.genfromtxt(csv_file, delimiter=',', skip_header=1)
    with open(output_csv_file, 'w') as f:
        f.write("Solution,Rank,Cost,TN_Reduction\n")
        for i in range(len(original_data)):
            # original_data[:,0] is Solution ID, original_data[:,1] is Cost, etc.
            f.write(f"{int(original_data[i, 0])},{ranks[i]},{original_data[i, 1]},{original_data[i, 2]}\n")
    print(f"Ranked results saved to: {output_csv_file}")

    # 5. 生成带等级的彩色Pareto图
    output_fig_file = os.path.join(result_folder, f"pareto_front_gen_{gen_number}_ranked.png")
    plt.figure(figsize=(12, 8))
    cmap = plt.get_cmap("viridis")
    max_fronts_to_plot = 5

    for i in range(max_fronts_to_plot):
        in_front = (ranks == i)
        if np.any(in_front):
            plt.scatter(F[in_front, 0], np.abs(F[in_front, 1]),
                        color=cmap(i / max_fronts_to_plot),
                        s=60 if i == 0 else 20,
                        alpha=0.8,
                        label=f"Front {i} ({np.sum(in_front)} solutions)")

    plt.xlabel("Cost")
    plt.ylabel("Total Nitrogen Reduction Rate")
    plt.title(f"Ranked Pareto Fronts - Generation {gen_number}")
    plt.legend()
    plt.grid(alpha=0.4)
    plt.savefig(output_fig_file, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Ranked Pareto plot saved to: {output_fig_file}")


if __name__ == '__main__':
    # --- 你需要修改这里 ---
    # 指向你已经跑完的M2结果的 pareto_fronts 文件夹
    RESULTS_FOLDER = "20251110_185506_UACF_M1_results_FieldLevel/pareto_fronts"
    # 你想分析哪一代的结果？(通常是最后一代)
    GENERATION_TO_ANALYZE = 100
    # ---------------------

    analyze_generation_results(RESULTS_FOLDER, GENERATION_TO_ANALYZE)