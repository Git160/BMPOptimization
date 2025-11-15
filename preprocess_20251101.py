import json
import os


def preprocess_gene_dict(input_file_path, output_file_path):
    """
    将'none' field_id的基因拆分为独立的HRU基因。
    """
    print(f"Reading original gene dictionary from: {input_file_path}")
    with open(input_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        old_gene_dict = data['gene_dict']

    new_gene_dict = {}
    new_gene_id_counter = 10000  # 为新基因设置一个高的起始编号，避免冲突

    print("Processing genes...")
    for gene_id, props in old_gene_dict.items():
        if props.get('field_id') != 'none':
            # 这是一个“地块基因”，直接复制
            new_gene_dict[gene_id] = props
        else:
            # 这是一个“非地块基因包”，需要拆分
            hru_list = props.get('hru_list', [])
            if not hru_list:
                print(f"Warning: Gene {gene_id} has field_id 'none' and an empty hru_list. Skipping.")
                continue

            for hru_id in hru_list:
                new_gene_id_str = str(new_gene_id_counter)

                # 为每个HRU创建一个全新的基因
                new_gene_dict[new_gene_id_str] = {
                    "admin_id": props.get("admin_id"),
                    "lsu_id": props.get("lsu_id"),
                    "field_id": f"hru_{hru_id}",  # 新的核心逻辑！
                    "lsu_type": props.get("lsu_type"),
                    "hru_list": [hru_id]  # hru_list现在只包含一个元素
                }
                new_gene_id_counter += 1

    print(f"Preprocessing complete.")
    print(f"Original number of genes: {len(old_gene_dict)}")
    print(f"New number of genes: {len(new_gene_dict)}")

    # 将新的gene_dict写回一个完整的JSON结构中
    data['gene_dict'] = new_gene_dict
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"New gene dictionary saved to: {output_file_path}")


if __name__ == '__main__':
    # --- 你需要修改这里 ---
    # 你原始的、包含"gene_dict"的完整JSON文件
    INPUT_JSON = "preprocessed_full_mappings_20251030.json"
    # 预处理后，将要生成的新JSON文件
    OUTPUT_JSON = "preprocessed_full_mappings_20251101.json"
    # ---------------------

    if not os.path.exists(INPUT_JSON):
        print(f"Error: Input file not found at {INPUT_JSON}")
    else:
        preprocess_gene_dict(INPUT_JSON, OUTPUT_JSON)