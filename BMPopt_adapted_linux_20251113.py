# coding=utf-8
import os
import json
import time
import numpy as np
import random
import datetime
import sys
import io
import copy

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair
from pymoo.core.population import Population
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scoop import futures

# ====================== CONFIGURATION ======================

with open("preprocess_Method_1_district_config.json", "r", encoding="utf-8") as f:
    ALL_METHOD_1_CONFIGS = json.load(f)

# 选择要使用的method_1配置（三选一，直接修改键名即可切换）
# 可选：method_1_config_natural_breaks / method_1_config_all_FIELD_LEVEL / method_1_config_all_LSU_LEVEL
SELECTED_CONFIG_KEY = "method_1_config_natural_breaks"

METHOD_CONFIG = {
    # 'method' 决定了运行哪个实验:
    # 1: 基于先验知识的静态分区优化
    # 2: 基于固定多层级结构的整体优化
    # 3: 配置单元自适应的协同进化
    "method": 1,

    # 'use_domain_knowledge' 控制BMP选择策略:
    # True: 智能策略 (从科学有效的BMP池中选择)
    # False: 随机策略 (从所有BMP池中选择)
    "use_domain_knowledge": True,

    # 决策概率
    "conf_rate": 0.5,  # 决定一个单元是否配置BMP的概率 (50%的单元会被配置)
    "admin_unify_field_prob": 0.2,  # 仅用于方法二初始化：行政区统一地块的概率

    # 方法一的预设分区 (仅当 method == 1 时生效)
    "method_1_config": ALL_METHOD_1_CONFIGS[SELECTED_CONFIG_KEY],
    # "method_1_config": {
    #     # 占比 < 10.2% -> LSU_LEVEL
    #     "admin_district_0": "LSU_LEVEL",  # 0.0%
    #     "admin_district_5": "LSU_LEVEL",  # 8.0%
    #     "admin_district_6": "LSU_LEVEL",  # 0.0%
    #     "admin_district_8": "LSU_LEVEL",  # 0.0%
    #     "admin_district_10": "LSU_LEVEL",  # 1.8%
    #     "admin_district_18": "LSU_LEVEL",  # 9.9%
    #     "admin_district_19": "LSU_LEVEL",  # 0.0%
    #
    #     # 10.2% ≤ 占比 ≤ 23.0% -> ADMIN_LEVEL
    #     "admin_district_1": "ADMIN_LEVEL",  # 20.0%
    #     "admin_district_4": "ADMIN_LEVEL",  # 19.5%
    #     "admin_district_7": "ADMIN_LEVEL",  # 11.7%
    #     "admin_district_9": "ADMIN_LEVEL",  # 14.1%
    #     "admin_district_11": "ADMIN_LEVEL",  # 17.9%
    #     "admin_district_12": "ADMIN_LEVEL",  # 15.8%
    #     "admin_district_13": "ADMIN_LEVEL",  # 10.5%
    #     "admin_district_14": "ADMIN_LEVEL",  # 10.0%
    #     "admin_district_16": "ADMIN_LEVEL",  # 23.7%
    #     "admin_district_17": "ADMIN_LEVEL",  # 10.3%
    #     "admin_district_20": "ADMIN_LEVEL",  # 12.5%
    #     "admin_district_21": "ADMIN_LEVEL",  # 22.8%
    #
    #     # 占比 > 23.0% -> FIELD_LEVEL
    #     "admin_district_2": "FIELD_LEVEL",  # 41.0%
    #     "admin_district_3": "FIELD_LEVEL",  # 36.2%
    #     "admin_district_15": "FIELD_LEVEL"   # 26.7%
    # },

    # 进化算子概率
    "prob_value_mutation": 0.8,  # 80%的子代会发生值变异
    "rate_value_mutation": 0.1,  # 对发生变异的个体，改变其10%的组的值
    "prob_structure_mutation": 0.15,   # 15%的子代会发生结构变异，随机选择一组进行变异
    "prob_crossover": 0.9,

    # 结构变异策略的参数: 探索阶段占总代数的比例, 在此阶段，精细化的概率会更高（前30%的代数偏向单元更精细的变异，后70%的代数偏向单元集中化的变异）
    "initial_exploration_phase": 0.3,

}

N_GENERATIONS = 5
POP_SIZE = 100

# BMP成本矩阵和编码（保持不变）
bmp_cost_matrix = {
    "TR": {"construction": 18804.3, "operation": 635.7, "benefit": 100},
    "FS": {"construction": 1030, "operation": 36.1, "benefit": 0},
    "CF": {"construction": 750, "operation": 26.5, "benefit": 0},
    "NMA": {"construction": 2325, "operation": 1860, "benefit": 0},
    "NMT": {"construction": 10650, "operation": 8520, "benefit": 0},
    "GW": {"construction": 387500.8, "operation": 1905, "benefit": 0},
    "WL": {"construction": 1262.3, "operation": 44.2, "benefit": 0},
    "CM": {"construction": 155.7, "operation": 60, "benefit": 535},
    "EF": {"construction": 8750, "operation": 150, "benefit": 690},
    "None": {"construction": 0, "operation": 0, "benefit": 0}
}
bmp_encoding = {
    "TR": 1, "FS": 2, "CF": 3, "NMA": 4, "NMT": 5, "GW": 6, "WL": 7, "CM": 8, "EF": 9, "None": 0
}
# 反向编码，用于根据属性选择有效BMP
VALID_BMPS = {
    "upslope_farmland": [bmp_encoding[b] for b in ["CM", "EF", "TR", "FS", "CF", "NMA", "NMT"]],
    "upslope_non_farmland": [bmp_encoding[b] for b in ["CM", "EF"]],
    "floodplain_farmland": [bmp_encoding[b] for b in ["GW", "WL", "TR", "FS", "CF", "NMA", "NMT"]],
    "floodplain_non_farmland": [bmp_encoding[b] for b in ["GW", "WL"]]
}

# ====================== BMP POOLS ======================
# 1. 适用于ADMIN_LEVEL和FIELD_LEVEL的“全家桶”
BMP_POOL_ALL = list(set(b for pool in VALID_BMPS.values() for b in pool))

# 2. 适用于LSU_LEVEL (覆盖全空间)
BMP_POOL_LSU_UPSLOPE = list(set(VALID_BMPS["upslope_farmland"] + VALID_BMPS["upslope_non_farmland"]))
BMP_POOL_LSU_FLOODPLAIN = list(set(VALID_BMPS["floodplain_farmland"] + VALID_BMPS["floodplain_non_farmland"]))

# 3. 适用于HYBRID_LEVEL下的地块组 (仅field)
BMP_POOL_FIELD_UPSLOPE = VALID_BMPS["upslope_farmland"]
BMP_POOL_FIELD_FLOODPLAIN = VALID_BMPS["floodplain_farmland"]

# 4. 适用于HYBRID_LEVEL下的LSU组 (仅非农田)
BMP_POOL_HYBRID_LSU_UPSLOPE = VALID_BMPS["upslope_non_farmland"]
BMP_POOL_HYBRID_LSU_FLOODPLAIN = VALID_BMPS["floodplain_non_farmland"]


# ====================== NEW CORE DATA STRUCTURES ======================

class Individual:
    """双层个体结构"""

    def __init__(self, gene_layer, grouping_layer):
        self.gene_layer = gene_layer  # Numpy array for evaluation
        self.grouping_layer = grouping_layer  # Dict for evolutionary operators

    def __deepcopy__(self, memo):
        # 实现深拷贝，对进化算法至关重要
        new_gene_layer = np.copy(self.gene_layer)
        new_grouping_layer = copy.deepcopy(self.grouping_layer)
        return Individual(new_gene_layer, new_grouping_layer)


def sync_gene_layer_from_groups(individual, n_genes):
    """根据分组层更新基因层"""
    if individual.gene_layer is None:
        individual.gene_layer = np.zeros(n_genes, dtype=int)

    for group_id, group_info in individual.grouping_layer.items():
        bmp = group_info.get("bmp", 0)
        for gene_index in group_info["members"]:
            individual.gene_layer[gene_index] = bmp
    return individual


def preprocess_data(full_mappings):
    """将原始映射处理成算法需要的结构"""
    print("Preprocessing data for the UACF framework...")
    gene_dict = full_mappings["gene_dict"]

    # 1. 创建基因索引到属性的映射
    gene_keys = sorted(list(gene_dict.keys()))  # 确保key是字符串列表
    gene_to_properties = [None] * len(gene_keys)
    for i, gene_id in enumerate(gene_keys):
        props = gene_dict[gene_id]

        # 判断是否为农田地块
        is_farmland = not props.get('field_id', '').startswith('hru_')
        position = 'upslope' if props.get('lsu_type') == 'upslope' else 'floodplain'

        bmp_key = f"{position}_{'farmland' if is_farmland else 'non_farmland'}"

        gene_to_properties[i] = {
            "gene_id": gene_id,
            "admin_id": props.get("admin_id"),
            "lsu_id": props.get("lsu_id"),
            "field_id": props.get("field_id"),
            "lsu_type": props.get("lsu_type"),
            "valid_bmps": VALID_BMPS[bmp_key]
        }

    # 2. 创建层级结构
    hierarchy = {}
    for i, props in enumerate(gene_to_properties):
        admin_id = props["admin_id"]
        lsu_id = props["lsu_id"]
        field_id = props["field_id"]

        if admin_id not in hierarchy:
            hierarchy[admin_id] = {"lsus": {}, "fields": {}}

        # LSU分组
        if lsu_id not in hierarchy[admin_id]["lsus"]:
            hierarchy[admin_id]["lsus"][lsu_id] = []
        hierarchy[admin_id]["lsus"][lsu_id].append(i)
        if not field_id.startswith('hru_'):
            if field_id not in hierarchy[admin_id]["fields"]: hierarchy[admin_id]["fields"][field_id] = []
            hierarchy[admin_id]["fields"][field_id].append(i)

    print("Preprocessing complete.")
    return gene_to_properties, hierarchy


# ====================== NEW EVOLUTIONARY OPERATORS ======================

class UACFSampling(Sampling):
    """根据总控配置，为三种不同方法执行特定的初始化策略"""

    def __init__(self, gene_to_properties, hierarchy, method_config):
        super().__init__()
        self.g2p = gene_to_properties
        self.hierarchy = hierarchy
        self.config = method_config
        self.n_genes = len(gene_to_properties)
        self.random_bmp_pool = [v for k, v in bmp_encoding.items() if k != "None"]

    def _do(self, problem, n_samples, **kwargs):
        population = []
        for _ in range(n_samples):
            method = self.config["method"]
            if method == 1:
                grouping_layer = self._initialize_method_1()
            elif method == 2:
                grouping_layer = self._initialize_method_2()
            else:  # method 3
                grouping_layer = self._initialize_method_3()

            # 为所有新创建的组分配初始BMP
            self._assign_bmp_to_all_groups(grouping_layer)

            ind = Individual(None, grouping_layer)
            sync_gene_layer_from_groups(ind, self.n_genes)
            population.append(ind)

        return np.array(population).reshape(-1, 1)

    def _initialize_method_1(self):
        """方法一：根据预设的静态分区进行初始化"""
        grouping_layer = {}
        group_counter = 0
        for admin_id in self.hierarchy.keys():
            level = self.config["method_1_config"].get(admin_id, "HYBRID")
            new_groups = self._create_groups_for_level(admin_id, level, group_counter)
            grouping_layer.update(new_groups)
            group_counter += len(new_groups)
        return grouping_layer

    def _initialize_method_2(self):
        """方法二：实现“由粗到细”的配置经验"""
        grouping_layer = {}
        group_counter = 0
        # 用于记录已被统一配置的地块基因，避免重复处理
        unified_field_genes = set()

        for admin_id in self.hierarchy.keys():
            if random.random() < self.config["admin_unify_field_prob"]:
                # 直接遍历所有基因来识别地块基因
                all_field_members = []
                for i, props in enumerate(self.g2p):
                    if props['admin_id'] == admin_id and not props['field_id'].startswith('hru_'):
                        all_field_members.append(i)

                if all_field_members:
                    unified_field_genes.update(all_field_members)
                    gid = f"group_{group_counter}";
                    group_counter += 1
                    grouping_layer[gid] = {"type": "FIELD_UNIFIED", "members": all_field_members, "admin_id": admin_id}

            # 步骤2: 按照HYBRID模式处理所有剩余基因

            new_groups = self._create_groups_for_level(admin_id, "HYBRID_LEVEL", group_counter, unified_field_genes)
            grouping_layer.update(new_groups)
            group_counter += len(new_groups)

        return grouping_layer

    def _initialize_method_3(self):
        """方法三：随机初始化结构，为自适应进化做准备"""
        grouping_layer = {}
        group_counter = 0
        for admin_id in self.hierarchy.keys():
            level = random.choice(["ADMIN_LEVEL", "LSU_LEVEL", "HYBRID_LEVEL"])
            new_groups = self._create_groups_for_level(admin_id, level, group_counter)
            grouping_layer.update(new_groups)
            group_counter += len(new_groups)
        return grouping_layer

    def _create_groups_for_level(self, admin_id, level, start_counter, excluded_genes=None):
        """
        根据指定的level规则，对行政区内的基因进行分组。
        """
        if excluded_genes is None:
            excluded_genes = set()

        groups = {}
        temp_groups = {}  # 使用临时字典来收集成员

        # 1. 首先获取该行政区内所有需要处理的基因
        admin_genes_with_props = [
            (i, props) for i, props in enumerate(self.g2p)
            if props['admin_id'] == admin_id and i not in excluded_genes
        ]

        # 2. 根据level规则进行分组
        if level == "ADMIN_LEVEL":
            all_members = [i for i, _ in admin_genes_with_props]
            temp_groups["admin_wide"] = all_members

        elif level == "LSU_LEVEL":
            for gene_idx, props in admin_genes_with_props:
                key = props['lsu_id']
                temp_groups.setdefault(key, []).append(gene_idx)

        elif level == "FIELD_LEVEL":
            for gene_idx, props in admin_genes_with_props:
                key = props['field_id']
                temp_groups.setdefault(key, []).append(gene_idx)

        elif level == "HYBRID_LEVEL":
            # 步骤 A: 首先，将所有地块基因分到它们自己的组里
            field_genes = set()
            for gene_idx, props in admin_genes_with_props:
                if not props['field_id'].startswith('hru_'):  # 正确的地块判断
                    key = f"field_{props['field_id']}"
                    temp_groups.setdefault(key, []).append(gene_idx)
                    field_genes.add(gene_idx)

            # 步骤 B: 然后，将所有 *剩余的* 基因按LSU分组
            for gene_idx, props in admin_genes_with_props:
                if gene_idx not in field_genes:  # 只处理非地块基因
                    key = f"lsu_{props['lsu_id']}"
                    temp_groups.setdefault(key, []).append(gene_idx)

        # 3. 将临时分组转换为最终的grouping_layer格式
        counter = 0
        for key, members in temp_groups.items():
            if not members: continue
            gid = f"group_{start_counter + counter}";
            counter += 1

            type_label = "UNKNOWN"
            if level == "ADMIN_LEVEL":
                type_label = "ADMIN_LEVEL"
            elif level == "LSU_LEVEL":
                type_label = "LSU_LEVEL"
            elif level == "FIELD_LEVEL":
                type_label = "FIELD_LEVEL"
            elif level == "HYBRID_LEVEL":
                type_label = "HYBRID_FIELD" if key.startswith("field_") else "HYBRID_LSU"

            groups[gid] = {
                "type": type_label,
                "members": members,
                "admin_id": admin_id
            }

        return groups

    def _assign_bmp_to_all_groups(self, grouping_layer):
        """
        遍历所有新创建的组，并调用本类的成员方法为它们分配BMP。
        """
        for group_id, group_info in grouping_layer.items():
            # 步骤 1: 根据 conf_rate 决定是否配置
            if random.random() < self.config["conf_rate"]:
                # 步骤 2: 根据 use_domain_knowledge 决定如何配置
                if self.config["use_domain_knowledge"]:
                    valid_pool = self._get_valid_bmp_pool_for_group(group_info)
                    group_info["bmp"] = random.choice(valid_pool) if valid_pool else 0
                else:  # 随机策略
                    group_info["bmp"] = random.choice(self.random_bmp_pool)
            else:  # 决定不配置
                group_info["bmp"] = 0

    def _get_valid_bmp_pool_for_group(self, group_info):
        """
        根据一个组的类型和属性，返回其有效的BMP池。
        """
        group_type = group_info.get("type", "UNKNOWN")
        rep_gene_idx = group_info["members"][0]
        props = self.g2p[rep_gene_idx]

        if group_type == "ADMIN_LEVEL": return BMP_POOL_ALL
        if group_type == "LSU_LEVEL":
            return BMP_POOL_LSU_UPSLOPE if props['lsu_type'] == 'upslope' else BMP_POOL_LSU_FLOODPLAIN
        if group_type == "FIELD_LEVEL": return BMP_POOL_ALL
        if group_type == "HYBRID_LSU":
            return BMP_POOL_HYBRID_LSU_UPSLOPE if props['lsu_type'] == 'upslope' else BMP_POOL_HYBRID_LSU_FLOODPLAIN
        if group_type == "HYBRID_FIELD":
            return BMP_POOL_FIELD_UPSLOPE if props['lsu_type'] == 'upslope' else BMP_POOL_FIELD_FLOODPLAIN

        # (FIELD_UNIFIED 类型是方法二初始化的特殊情况，可视为地块)
        if group_type == "FIELD_UNIFIED":
            return BMP_POOL_FIELD_UPSLOPE if props['lsu_type'] == 'upslope' else BMP_POOL_FIELD_FLOODPLAIN

        print(f"Warning: Unknown group type '{group_type}' found. Assigning BMP 0.")
        return []


class GroupCrossover(Crossover):
    def __init__(self, method_config):
        prob = method_config.get("prob_crossover", 0.9)
        super().__init__(n_parents=2, n_offsprings=2, prob=prob)

    def do(self, problem, pop, parents, **kwargs):
        # pop is a pymoo Population object.
        # parents is an integer array of indices, shape (n_matings, 2)
        n_matings, n_parents = parents.shape

        # The offspring should be created as a 1D array of Individual objects
        offspring_list = np.full(n_matings * n_parents, None, dtype=object)

        pop_X = pop.get("X")

        for i in range(n_matings):
            p1_idx, p2_idx = parents[i]
            p1 = pop_X[p1_idx, 0]
            p2 = pop_X[p2_idx, 0]

            if np.random.random() < self.prob:
                admin_ids = list(problem.hierarchy.keys())
                if len(admin_ids) < 2:
                    c1, c2 = self.manual_copy(p1), self.manual_copy(p2)
                else:
                    point1, point2 = sorted(random.sample(range(len(admin_ids)), 2))
                    c1_groups, c2_groups = {}, {}
                    for j, admin_id in enumerate(admin_ids):
                        if j < point1 or j > point2:
                            c1_groups.update(self._get_groups_for_admin(p1.grouping_layer, admin_id))
                            c2_groups.update(self._get_groups_for_admin(p2.grouping_layer, admin_id))
                        else:
                            c1_groups.update(self._get_groups_for_admin(p2.grouping_layer, admin_id))
                            c2_groups.update(self._get_groups_for_admin(p1.grouping_layer, admin_id))
                    c1 = Individual(None, c1_groups)
                    c2 = Individual(None, c2_groups)
                    sync_gene_layer_from_groups(c1, problem.n_genes)
                    sync_gene_layer_from_groups(c2, problem.n_genes)
                offspring_list[2 * i] = c1
                offspring_list[2 * i + 1] = c2
            else:
                offspring_list[2 * i] = self.manual_copy(p1)
                offspring_list[2 * i + 1] = self.manual_copy(p2)

        # 【THE DEFINITIVE, FINAL FIX】
        # Wrap the 1D array of Individual objects in a new Population object before returning.
        # The .reshape(-1, 1) is crucial because Population objects store their X in a 2D array.
        return Population.new("X", offspring_list.reshape(-1, 1))

    def manual_copy(self, ind):
        """A robust way to copy an Individual object."""
        new_gene_layer = np.copy(ind.gene_layer) if ind.gene_layer is not None else None
        new_grouping_layer = copy.deepcopy(ind.grouping_layer)
        return Individual(new_gene_layer, new_grouping_layer)

    def _get_groups_for_admin(self, grouping_layer, admin_id):
        return {gid: ginfo for gid, ginfo in grouping_layer.items() if ginfo.get("admin_id") == admin_id}


class StructuralMutation(Mutation):
    """结构和值变异"""

    def __init__(self, gene_to_properties, hierarchy, method_config):
        super().__init__()
        self.g2p = gene_to_properties
        self.hierarchy = hierarchy
        self.config = method_config
        self.random_bmp_pool = [v for k, v in bmp_encoding.items() if k != "None"]
        # 用于接收来自主循环的代数信息
        self.current_gen = 0
        self.total_gen = N_GENERATIONS

    def update_generation(self, current_gen, total_gen):
        """由外部调用，用于更新当前代数"""
        self.current_gen = current_gen
        self.total_gen = total_gen

    def _do(self, problem, X, **kwargs):
        offspring = np.full_like(X, None, dtype=object)

        for i, ind_array in enumerate(X):
            ind = ind_array[0]
            if ind is None:
                offspring[i, 0] = None
                continue
            mutated_ind = copy.deepcopy(ind)

            # 1. 值变异 （根据全局概率，决定是否对该个体进行值变异）
            if random.random() < self.config.get("prob_value_mutation", 0.8):
                self._do_value_mutation(mutated_ind)

            # 2. 结构变异 (仅方法三)
            if self.config["method"] == 3 and random.random() < self.config["prob_structure_mutation"]:
                self._do_structural_mutation(mutated_ind)

            sync_gene_layer_from_groups(mutated_ind, problem.n_genes)
            offspring[i, 0] = mutated_ind

        return offspring

    def _do_value_mutation(self, ind):
        """按比例变异一定数量的组"""
        if not ind.grouping_layer:
            return

        # 1. 获取所有组的ID
        all_group_ids = list(ind.grouping_layer.keys())
        n_groups = len(all_group_ids)
        if n_groups == 0:
            return

        # 2. 计算要变异的组的数量
        mutation_rate = self.config.get("rate_value_mutation", 0.1)  # 默认10%
        num_to_mutate = max(1, int(n_groups * mutation_rate))

        # 3. 随机选择要变异的组
        groups_to_mutate_ids = random.sample(all_group_ids, k=min(n_groups, num_to_mutate))

        # 4. 遍历并变异这些组
        for group_id in groups_to_mutate_ids:
            group_info = ind.grouping_layer[group_id]
            current_bmp = group_info["bmp"]

            possible_bmps = []
            if self.config["use_domain_knowledge"]:
                valid_pool = self._get_valid_bmp_pool_for_group(group_info)
                possible_bmps = [b for b in valid_pool if b != current_bmp]
            else:
                possible_bmps = [b for b in self.random_bmp_pool if b != current_bmp]

            if possible_bmps:
                group_info["bmp"] = random.choice(possible_bmps)

    def _do_structural_mutation(self, ind):
        """执行结构变异，包含动态概率和分层逻辑"""
        # 策略: 动态概率决定是拆分精细化是合并统一化 TODO: complicated
        phase_ratio = self.current_gen / self.total_gen
        exploration_phase_end = self.config["initial_exploration_phase"]

        if phase_ratio <= exploration_phase_end:
            prob_refine = 0.7  # 探索期，高概率精细化
        else:
            # 利用期，拆分概率从0.7线性下降到0.3
            prob_refine = 0.7 - 0.4 * ((phase_ratio - exploration_phase_end) / (1 - exploration_phase_end))

        # 随机选择一个行政区进行操作
        admin_id = random.choice(list(self.hierarchy.keys()))

        if random.random() < prob_refine:
            self._do_refinement(ind, admin_id)  # 精细化
        else:
            self._do_consolidation(ind, admin_id)  # 统一化

    def _do_refinement(self, ind, admin_id):
        """结构精细化 (Split)"""
        groups_in_admin = {gid: ginfo for gid, ginfo in ind.grouping_layer.items() if ginfo.get("admin_id") == admin_id}
        if not groups_in_admin: return

        # 通过分析组类型，判断当前结构层级
        current_level_type = list(groups_in_admin.values())[0]["type"]

        new_level = None
        if current_level_type == "ADMIN_LEVEL":
            new_level = random.choice(["LSU_LEVEL", "FIELD_LEVEL"])
        elif current_level_type in ["LSU_LEVEL", "FIELD_LEVEL"]:
            new_level = "HYBRID_LEVEL"

        if new_level is None: return  # 已经是HYBRID_LEVEL，无法再精细化

        for gid in groups_in_admin.keys(): del ind.grouping_layer[gid]
        new_groups = self._create_groups_for_level(admin_id, new_level, len(ind.grouping_layer))
        self._assign_bmp_to_new_groups_and_add(ind, new_groups)

    def _do_consolidation(self, ind, admin_id):
        """结构统一化 (Merge)"""
        groups_in_admin = {gid: ginfo for gid, ginfo in ind.grouping_layer.items() if ginfo.get("admin_id") == admin_id}
        if not groups_in_admin: return

        current_level_types = {ginfo["type"] for ginfo in groups_in_admin.values()}

        new_level = None
        # 【CORE LOGIC FIX】 Use robust checking of type labels
        if "HYBRID_FIELD" in current_level_types or "HYBRID_LSU" in current_level_types:
            new_level = random.choice(["LSU_LEVEL", "FIELD_LEVEL"])
        elif "LSU_LEVEL" in current_level_types or "FIELD_LEVEL" in current_level_types:
            new_level = "ADMIN_LEVEL"

        if new_level is None: return  # 已经是ADMIN_LEVEL，无法再统一化

        for gid in groups_in_admin.keys(): del ind.grouping_layer[gid]
        new_groups = self._create_groups_for_level(admin_id, new_level, len(ind.grouping_layer))
        self._assign_bmp_to_new_groups_and_add(ind, new_groups)

    def _get_valid_bmp_pool_for_group(self, group_info):
        """
        根据一个组的类型和属性，完全按照规则返回其有效的BMP池。
        """
        group_type = group_info.get("type", "UNKNOWN")
        rep_gene_idx = group_info["members"][0]
        props = self.g2p[rep_gene_idx]

        # 规则1: ADMIN_LEVEL -> 可选所有BMP
        if group_type == "ADMIN_LEVEL":
            return BMP_POOL_ALL

        # 规则2: LSU_LEVEL -> 根据lsu_type选择专用池
        if group_type == "LSU_LEVEL":
            if props['lsu_type'] == 'upslope':
                return BMP_POOL_LSU_UPSLOPE
            else:
                return BMP_POOL_LSU_FLOODPLAIN

        # 规则3: FIELD_LEVEL -> 可选所有BMP
        if group_type == "FIELD_LEVEL":
            return BMP_POOL_ALL

        # 规则4: HYBRID_LEVEL 下的子组
        if group_type == "HYBRID_LSU":
            if props['lsu_type'] == 'upslope':
                return BMP_POOL_HYBRID_LSU_UPSLOPE
            else:
                return BMP_POOL_HYBRID_LSU_FLOODPLAIN

        if group_type == "HYBRID_FIELD":
            if props['lsu_type'] == 'upslope':
                return BMP_POOL_FIELD_UPSLOPE
            else:  # floodplain
                return BMP_POOL_FIELD_FLOODPLAIN

        if group_type == "FIELD_UNIFIED":
            if props['lsu_type'] == 'upslope':
                return BMP_POOL_FIELD_UPSLOPE
            else:
                return BMP_POOL_FIELD_FLOODPLAIN

        # 安全保障: 如果出现未知类型，返回空池，将导致BMP设为0
        print(f"Warning: Unknown group type '{group_type}' found. Assigning BMP 0.")
        return []

    def _assign_bmp_to_new_groups_and_add(self, ind, new_groups):
        """
        为新组分配BMP并添加到个体。
        """
        for group_id, group_info in new_groups.items():
            if random.random() < self.config["conf_rate"]:
                if self.config["use_domain_knowledge"]:
                    valid_pool = self._get_valid_bmp_pool_for_group(group_info)
                    group_info["bmp"] = random.choice(valid_pool) if valid_pool else 0
                else:
                    group_info["bmp"] = random.choice(self.random_bmp_pool)
            else:
                group_info["bmp"] = 0

            ind.grouping_layer[group_id] = group_info

    def _create_groups_for_level(self, admin_id, level, start_counter, excluded_genes=None):
        """
        根据指定的level规则，对行政区内的基因进行分组。
        """
        if excluded_genes is None:
            excluded_genes = set()

        groups = {}
        temp_groups = {}  # 使用临时字典来收集成员

        # 1. 首先获取该行政区内所有需要处理的基因
        admin_genes_with_props = [
            (i, props) for i, props in enumerate(self.g2p)
            if props['admin_id'] == admin_id and i not in excluded_genes
        ]

        # 2. 根据level规则进行分组
        if level == "ADMIN_LEVEL":
            all_members = [i for i, _ in admin_genes_with_props]
            temp_groups["admin_wide"] = all_members

        elif level == "LSU_LEVEL":
            for gene_idx, props in admin_genes_with_props:
                key = props['lsu_id']
                temp_groups.setdefault(key, []).append(gene_idx)

        elif level == "FIELD_LEVEL":
            for gene_idx, props in admin_genes_with_props:
                key = props['field_id']
                temp_groups.setdefault(key, []).append(gene_idx)

        elif level == "HYBRID_LEVEL":
            # 步骤 A: 首先，将所有地块基因分到它们自己的组里
            field_genes = set()
            for gene_idx, props in admin_genes_with_props:
                if not props['field_id'].startswith('hru_'):  # 正确的地块判断
                    key = f"field_{props['field_id']}"
                    temp_groups.setdefault(key, []).append(gene_idx)
                    field_genes.add(gene_idx)

            # 步骤 B: 然后，将所有 *剩余的* 基因按LSU分组
            for gene_idx, props in admin_genes_with_props:
                if gene_idx not in field_genes:  # 只处理非地块基因
                    key = f"lsu_{props['lsu_id']}"
                    temp_groups.setdefault(key, []).append(gene_idx)

        # 3. 将临时分组转换为最终的grouping_layer格式
        counter = 0
        for key, members in temp_groups.items():
            if not members: continue
            gid = f"group_{start_counter + counter}";
            counter += 1

            type_label = "UNKNOWN"
            if level == "ADMIN_LEVEL":
                type_label = "ADMIN_LEVEL"
            elif level == "LSU_LEVEL":
                type_label = "LSU_LEVEL"
            elif level == "FIELD_LEVEL":
                type_label = "FIELD_LEVEL"
            elif level == "HYBRID_LEVEL":
                type_label = "HYBRID_FIELD" if key.startswith("field_") else "HYBRID_LSU"

            groups[gid] = {
                "type": type_label,
                "members": members,
                "admin_id": admin_id
            }

        return groups


# ====================== REFACTORED PROBLEM AND ALGORITHM ======================
class UACF_NSGA2(NSGA2):
    """干净的算法容器，用于容纳新的算子"""
    pass


class BMPOptimizationProblem(Problem):
    def __init__(self, gene_to_properties, hierarchy, full_mappings, source_model_folder):
        self.g2p = gene_to_properties
        self.hierarchy = hierarchy
        self.full_mappings = full_mappings  # 保留用于评估函数
        self.source_model_folder = source_model_folder

        self.n_genes = len(gene_to_properties)

        super().__init__(
            n_var=1,
            n_obj=2,
            n_constr=0,
            vtype=object
        )

    def _evaluate(self, X, out, *args, **kwargs):
        """评估种群适应度"""
        # X现在是一个包含Individual对象的数组
        gene_layers = np.array([ind[0].gene_layer for ind in X])

        print(f"\n开始评估种群，种群大小: {len(gene_layers)}")
        population_start = time.time()
        # enumerate(gene_layers) 将 Individual 对象数组转换为 numpy 数组
        results = list(futures.map(self.evaluate_single, enumerate(gene_layers)))
        population_end = time.time()
        print(f"种群评估完成，总耗时: {population_end - population_start:.2f}秒")

        costs = [res[0] for res in results]
        tn_reductions = [res[1] for res in results]

        out["F"] = np.column_stack([costs, -np.array(tn_reductions)])

    def evaluate_single(self, item):
        """评估单个个体 (现在接收扁平化的基因层)"""
        i, x = item
        # ... 此处及以下的评估逻辑完全保持不变 ...
        start_time = time.time()
        print(f"\n====== Evaluating individual {i} ======")

        # 计算目标值
        tn_reduction, hru_area = self.calculate_tn_reduction_rate(x)
        cost = self.calculate_cost(hru_area, x)

        total_time = time.time() - start_time
        print(f"Individual {i} completed. TN: {tn_reduction}, Cost: {cost}, Time: {total_time:.2f}s")
        return cost, tn_reduction

    # calculate_cost 和 calculate_tn_reduction_rate 函数保持原始版本不变
    def calculate_cost(self, hru_area, decoded_individual):
        total_cost = 0
        bmp_area_mapping = {}
        reverse_bmp_encoding = {value: key for key, value in bmp_encoding.items()}
        for hru_id, bmp_type, area in hru_area:
            if bmp_type not in bmp_area_mapping:
                bmp_area_mapping[bmp_type] = area
            else:
                bmp_area_mapping[bmp_type] += area
        for bmp_code in set(reverse_bmp_encoding.keys()):
            if bmp_code == 0: continue
            bmp = reverse_bmp_encoding[bmp_code]
            if bmp_code == 7:
                for index, bmp_icode in enumerate(decoded_individual):
                    if bmp_icode == 7:
                        num_sedimentation_pools = 1
                        construction_cost_per_pool = bmp_cost_matrix["WL"]["construction"]
                        operation_cost_per_pool = bmp_cost_matrix["WL"]["operation"]
                        benefit_per_pool = bmp_cost_matrix["WL"]["benefit"]
                        total_cost += (
                                num_sedimentation_pools * construction_cost_per_pool + num_sedimentation_pools * (
                                operation_cost_per_pool - benefit_per_pool) * 3)
                continue
            construction = bmp_cost_matrix[bmp]["construction"]
            operation = bmp_cost_matrix[bmp]["operation"]
            benefit = bmp_cost_matrix[bmp]["benefit"]
            area = bmp_area_mapping.get(bmp, 0)
            total_cost += area * construction + area * (operation - benefit) * 3
        return total_cost

    def calculate_tn_reduction_rate(self, x):
        hru_pairs = []
        gene_dict = self.full_mappings["gene_dict"]
        gene_keys = sorted(gene_dict.keys())
        for i, bmp_code in enumerate(x):
            if bmp_code == 0: continue
            gene_id = gene_keys[i]
            hrus = gene_dict[gene_id]["hru_list"]
            for hru in hrus: hru_pairs.append(f"{hru:04d}{bmp_code}")
        from SetBMP_nolog import calculate_tn_reduction
        return calculate_tn_reduction(hru_pairs, self.source_model_folder)


# ====================== UNCHANGED CALLBACK AND UTILITIES ======================
class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyJSONEncoder, self).default(obj)


class SaveParetoCallback:  # 保持完全不变
    def __init__(self, result_folder=None):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.result_folder = result_folder or f"{timestamp}_optimization_results"
        os.makedirs(self.result_folder, exist_ok=True)
        print(f"回调函数初始化，结果文件夹: {self.result_folder}")

    def notify(self, algorithm):
        try:
            pop = algorithm.pop
            current_X = np.array([ind[0].gene_layer for ind in pop.get("X")])
            current_F = pop.get("F")
            if current_F is None or len(current_F) == 0:
                print("WARNING: 当前代没有有效的目标函数值，跳过保存")
                return
            self._save_pareto_front(algorithm.n_gen, current_F)
            self._save_solutions(algorithm.n_gen, current_X, current_F)
        except Exception as e:
            print(f"ERROR: 回调函数执行出错: {str(e)}")
            import traceback;
            traceback.print_exc()

    def _save_pareto_front(self, gen, F):
        try:
            costs = F[:, 0]
            tn_reductions = np.abs(F[:, 1])
            plt.figure(figsize=(10, 6))
            plt.scatter(costs, tn_reductions, alpha=0.7)
            plt.xlabel("Cost");
            plt.ylabel("Total Nitrogen Reduction Rate")
            plt.title(f"Pareto Front - Generation {gen}")
            plt.grid(alpha=0.3)
            fig_path = os.path.join(self.result_folder, f"pareto_front_gen_{gen}.png")
            plt.savefig(fig_path, bbox_inches='tight', dpi=300);
            plt.close()
        except Exception as e:
            print(f"ERROR: 保存第 {gen} 代Pareto图时出错: {str(e)}")

    def _save_solutions(self, gen, X, F):
        try:
            txt_path = os.path.join(self.result_folder, f"solutions_gen_{gen}.txt")
            with open(txt_path, "w") as f:
                f.write(f"Generation {gen} Solutions:\n\n")
                for i, (solution, objective) in enumerate(zip(X, F)):
                    solution_str = ' '.join(map(str, solution))
                    f.write(f"Solution {i + 1}:\n")
                    f.write(f"Decision Variables:\n{solution_str}\n")
                    f.write(f"Objectives: Cost={objective[0]:.2f}, TN Reduction={-objective[1]:.4f}\n\n")
            obj_path = os.path.join(self.result_folder, f"objectives_gen_{gen}.csv")
            with open(obj_path, "w") as f:
                f.write("Solution,Cost,TN_Reduction\n")
                for i, objective in enumerate(F):
                    f.write(f"{i + 1},{objective[0]:.2f},{-objective[1]:.4f}\n")
        except Exception as e:
            print(f"ERROR: 保存第 {gen} 代解集时出错: {str(e)}")


# ====================== MAIN FUNCTION ======================
def main():
    start_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    SOURCE_MODEL_FOLDER = "/home/zhulj/wut/swat_test/TxtInOut"
    FULL_MAPPINGS_PATH = "/home/zhulj/wut/swat_test/preprocessed_full_mappings_20251101.json"
    OUTPUT_DIR = f"/home/zhulj/wut/swat_test/optimization_results/{start_timestamp}_UACF_M{METHOD_CONFIG['method']}_results"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.environ["PATH"] = f"{os.environ['HOME']}/soft/wine-4.0.3/build64:{os.environ['PATH']}"

    print("加载并预处理数据...")
    with open(FULL_MAPPINGS_PATH, "r", encoding="utf-8") as f:
        full_mappings = json.load(f)
    gene_to_properties, hierarchy = preprocess_data(full_mappings)

    print("初始化优化问题...")
    problem = BMPOptimizationProblem(
        gene_to_properties=gene_to_properties,
        hierarchy=hierarchy,
        full_mappings=full_mappings,
        source_model_folder=SOURCE_MODEL_FOLDER
    )

    print(f"配置优化算法 (方法 {METHOD_CONFIG['method']})...")
    sampling = UACFSampling(gene_to_properties, hierarchy, METHOD_CONFIG)
    crossover = GroupCrossover(METHOD_CONFIG)
    mutation = StructuralMutation(gene_to_properties, hierarchy, METHOD_CONFIG)

    algorithm = UACF_NSGA2(
        pop_size=POP_SIZE,
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        eliminate_duplicates=False  # 自定义对象可能导致去重失败，暂时关闭
    )

    callback = SaveParetoCallback(result_folder=os.path.join(OUTPUT_DIR, "pareto_fronts"))

    print("开始手动控制优化过程...")
    start_time = time.time()
    algorithm.setup(problem, termination=("n_gen", N_GENERATIONS), seed=42, verbose=True, save_history=True)

    # 手动优化循环
    generation_count = 0
    while algorithm.has_next():
        print(f"\n=== 开始第 {generation_count} 代 ===")
        # 更新变异算子中的代数信息
        algorithm.mating.mutation.update_generation(algorithm.n_gen, N_GENERATIONS)
        algorithm.next()
        print(f"手动调用回调函数，当前代数: {algorithm.n_gen}")
        callback.notify(algorithm)
        generation_count += 1
        print(f"=== 第 {algorithm.n_gen} 代完成 ===\n")

    res = algorithm.result()

    # 开始计算hypervolume值
    from pymoo.indicators.hv import Hypervolume

    # 1. 获取每一代的目标函数值历史
    history_F = [gen.pop.get("F") for gen in algorithm.history]

    # 2. 定义一个参考点 (根据问题大致估计一个最差的边界)
    # 比如，成本的上限和效益的下限(负数)
    ref_point = np.array([1e10, 0])

    # 3. 计算每一代的Hypervolume
    metric = Hypervolume(ref_point=ref_point, normalize=False)
    hv_history = [metric.do(f) for f in history_F]

    # 4. 绘图
    plt.figure(figsize=(12, 7))
    plt.plot(range(1, len(hv_history) + 1), hv_history, '-o', markersize=5)
    plt.title("Hypervolume Convergence over Generations")
    plt.xlabel("Generation")
    plt.ylabel("Hypervolume")
    plt.grid(True)
    hv_fig_path = os.path.join(OUTPUT_DIR, "hypervolume_convergence.png")
    plt.savefig(hv_fig_path, dpi=300)
    plt.close()

    print(f"Hypervolume convergence plot saved to: {hv_fig_path}")

    duration = time.time() - start_time
    print(f"\n优化完成! 总耗时: {duration:.2f}秒")

    # 保存最终解集
    final_X_flat = np.array([ind[0].gene_layer for ind in res.X])
    final_pop_path = os.path.join(OUTPUT_DIR, f"final_population_{start_timestamp}.json")
    try:
        with open(final_pop_path, "w", encoding='utf-8') as f:
            json.dump({"X": final_X_flat.tolist(), "F": res.F.tolist()}, f, indent=2)
        print(f"已保存最终种群到: {final_pop_path}")
    except Exception as e:
        print(f"保存最终种群失败: {str(e)}")

    print("优化作业已完成!")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    main()