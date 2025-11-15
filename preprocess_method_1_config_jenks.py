import mapclassify
import numpy as np

# 1. 原始数据（提取的占比列，去掉百分号转为浮点数）
ratio_data = [0.0, 20.0, 41.0, 36.2, 19.5, 8.0, 0.0, 11.7, 0.0, 14.1, 1.8, 17.9, 15.8, 10.5, 10.0, 26.7, 23.7, 10.3, 9.9, 0.0, 12.5, 22.8]

# 2. 运行Jenks自然断点算法（分成3类）
# 过滤掉可能的NaN值（当前数据无缺失，仅做兼容）
valid_data = np.array(ratio_data, dtype=float)
jenks = mapclassify.JenksNaturalBreaks(valid_data, k=3)

# 3. 查看算法生成的阈值和分类结果
print("自然断点阈值（分割点）:", jenks.bins)  # 输出3类对应的2个阈值
print("每个数据的分类标签（0=第一类，1=第二类，2=第三类）:", jenks.yb)

# 4. 定义分类规则（根据阈值自动匹配）
threshold1, threshold2 = jenks.bins  # 假设阈值为 [a, b]，对应  <a, a-b, >b
category_mapping = {
    0: "LSU_LEVEL",    # 占比 < threshold1
    1: "ADMIN_LEVEL",  # threshold1 ≤ 占比 ≤ threshold2
    2: "FIELD_LEVEL"   # 占比 > threshold2
}

# 5. 生成目标配置字典
method_1_config = {}
# 按顺序对应 admin_district_0 到 admin_district_21
for idx, (ratio, label) in enumerate(zip(ratio_data, jenks.yb)):
    district_key = f"admin_district_{idx}"
    category = category_mapping[label]
    method_1_config[district_key] = category
    # 添加注释，显示原始占比
    method_1_config[district_key] = f"{category}"  # 若需保留注释，可改为字典嵌套或字符串拼接

# 6. 格式化输出（按分类分组，更清晰）
print("\n最终 method_1_config:")
print("{")
# 先分组整理
groups = {
    "LSU_LEVEL": [],    # < threshold1
    "ADMIN_LEVEL": [],  # threshold1 - threshold2
    "FIELD_LEVEL": []   # > threshold2
}
for district, category in method_1_config.items():
    idx = int(district.split("_")[-1])
    ratio = ratio_data[idx]
    groups[category].append((district, ratio))

# 按分类输出，带注释
print(f"    # 占比 < {threshold1}% -> LSU_LEVEL")
for district, ratio in groups["LSU_LEVEL"]:
    print(f'    "{district}": "{category_mapping[0]}",  # {ratio}%')

print(f"\n    # {threshold1}% ≤ 占比 ≤ {threshold2}% -> ADMIN_LEVEL")
for district, ratio in groups["ADMIN_LEVEL"]:
    print(f'    "{district}": "{category_mapping[1]}",  # {ratio}%')

print(f"\n    # 占比 > {threshold2}% -> FIELD_LEVEL")
for district, ratio in groups["FIELD_LEVEL"]:
    print(f'    "{district}": "{category_mapping[2]}",  # {ratio}%')
print("}")