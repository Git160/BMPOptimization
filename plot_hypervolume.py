import os
import re
import numpy as np
import csv
from pymoo.indicators.hv import Hypervolume


def load_objectives_from_file(file_path):
    """从逗号分隔的CSV文件中加载目标函数值"""
    objectives = []
    with open(file_path, "r") as f:
        # 使用逗号作为分隔符，与提供的CSV格式匹配
        reader = csv.DictReader(f, delimiter=',')
        for row in reader:
            try:
                # 提取成本和总氮削减率
                cost = float(row['Cost'])
                tn_reduction = float(row['TN_Reduction'])
                objectives.append([cost, tn_reduction])
            except Exception as e:
                print(f"解析行时出错: {row}，错误: {e}")
    return np.array(objectives)


def extract_generation_number(filename):
    """从文件名中提取代数（适应objectives_gen_1.csv格式）"""
    match = re.search(r"gen_(\d+)", filename)
    return int(match.group(1)) if match else -1


def calculate_hv_for_generations(result_folder, ref_point):
    """计算每一代的超体积指标"""
    hv = Hypervolume(ref_point=ref_point)
    generations = []
    hv_history = []

    # 获取所有目标函数值文件并过滤（适应CSV格式）
    files = [f for f in os.listdir(result_folder)
             if f.startswith("objectives_gen_") and f.endswith(".csv")]

    if not files:
        raise ValueError(f"在文件夹 {result_folder} 中未找到符合条件的文件")

    # 按代数排序
    files.sort(key=lambda x: extract_generation_number(x))

    for file in files:
        gen_number = extract_generation_number(file)
        if gen_number == -1:
            print(f"跳过无效文件名: {file}")
            continue

        file_path = os.path.join(result_folder, file)
        F = load_objectives_from_file(file_path)

        if F.size == 0:
            print(f"文件 {file} 中没有有效数据")
            continue

        # 计算超体积（根据你的数据情况决定是否需要调整符号）
        # 如果TN_Reduction是削减率（越大越好），则无需修改
        F[:, 1] = -F[:, 1]  # 仅在需要时取消注释

        current_hv = hv.do(F)
        generations.append(gen_number)
        hv_history.append(current_hv)
        print(f"处理完成 代 {gen_number}: 超体积 = {current_hv:.4f}")

    return generations, hv_history


def plot_hypervolume(generations, hv_history, output_path):
    """绘制超体积收敛曲线"""
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.plot(generations, hv_history, marker='o', linestyle='-')
    plt.xlabel("Generations")
    plt.ylabel("Hypervolume")
    plt.title("Hypervolume Convergence")
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()


if __name__ == "__main__":
    # 配置参数
    result_folder = "20251107_160119_UACF_M2_results/pareto_fronts"  # 替换为你的结果文件夹路径
    ref_point = np.array([1e10, 0.0])  # 参考点（成本上限，总氮削减率下限）

    try:
        # 计算超体积历史
        generations, hv_history = calculate_hv_for_generations(result_folder, ref_point)

        if not generations:
            print("没有有效的数据用于计算超体积")
        else:
            # 保存超体积数据到 CSV
            hv_data = np.column_stack([generations, hv_history])
            np.savetxt(os.path.join(result_folder, "hypervolume.csv"), hv_data,
                       header="Generation,Hypervolume", delimiter=",", fmt="%d,%.4f")

            # 绘制超体积曲线
            plot_hypervolume(generations, hv_history,
                             os.path.join(result_folder, "hypervolume_convergence.png"))

            print(f"Hypervolume 数据已保存到 {result_folder}/hypervolume.csv")
            print(f"收敛曲线已保存到 {result_folder}/hypervolume_convergence.png")
    except Exception as e:
        print(f"执行出错: {e}")
