"""逐项核验文稿的经验数值。期望值来自文稿，计算值来自Notebook重算结果。"""
import re
import numpy as np
from analysis_tools import auc_for

NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?%?")


def markdown_tables(text):
    tables, active = [], None
    for line_no, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("|"):
            fields = [x.strip().replace("**", "") for x in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r"[-: ]+", x) for x in fields):
                continue
            if active is None:
                active = {"header": fields, "rows": [], "line": line_no}
            else:
                active["rows"].append(fields)
        elif active is not None:
            tables.append(active)
            active = None
    if active:
        tables.append(active)
    return tables


def numeric_tokens(text):
    text = text.replace("−", "-").replace("＋", "+")
    text = re.sub(r"\^\{?\d+\}?", "", text)  # R²的指数等数学常量不作经验数值。
    return NUMBER.findall(text)


def audit_document(path, **data):
    text = path.read_text(encoding="utf-8")
    tables = markdown_tables(text)
    records = []

    def record(location, item, token, actual, source):
        percent = token.endswith("%")
        displayed = float(token.rstrip("%"))
        expected_units = float(actual) * (100 if percent else 1)
        digits = len(token.rstrip("%").split(".")[1]) if "." in token else 0
        tolerance = .5 * 10**(-digits) + 1e-12 if "." in token else 1e-12
        records.append({
            "位置": location, "对象": item, "文稿显示值": token,
            "重算原值": float(actual), "换为显示单位": expected_units,
            "容许舍入误差": tolerance,
            "通过": bool(abs(displayed-expected_units) <= tolerance),
            "依据": source,
        })

    def check_numbers(location, item, snippet, actuals, source):
        tokens = numeric_tokens(snippet)
        if len(tokens) != len(actuals):
            raise ValueError(f"{location}/{item}：找到{tokens}，但提供了{len(actuals)}个重算值")
        for i, (token, actual) in enumerate(zip(tokens, actuals), 1):
            record(location, f"{item}[{i}]", token, actual, source)

    def table(header):
        matches = [t for t in tables if header in " ".join(t["header"])]
        if len(matches) != 1:
            raise ValueError(f"不能唯一定位表头：{header}")
        return matches[0]

    def cell(t, row, column, actuals, source):
        check_numbers(f"表格@第{t['line']}行", f"{t['rows'][row][0]} / {t['header'][column]}",
                      t["rows"][row][column], actuals, source)

    def prose(needle, actuals, source):
        lines = [line for line in text.splitlines() if needle in line and not line.startswith("|")]
        if len(lines) != 1:
            raise ValueError(f"不能唯一定位正文：{needle}")
        check_numbers("正文", needle, lines[0], actuals, source)

    summary = data["summary"].set_index("condition")
    probe = data["probe"].set_index(["layer", "phase", "task"])
    intervals = data["intervals"].set_index("condition")
    pairs = data["pairs"].set_index(["layer", "condition"])
    coordinates = data["coordinates"].set_index(["layer", "group"])
    response = data["response"].set_index("layer")
    errors = data["error_response"].set_index(["condition", "group"])
    score = data["score_response"].set_index("condition")
    lengths = data["removal_lengths"].set_index("condition")
    partition = data["partition_counts"]
    comparison = data["probe_comparison"].iloc[0]
    protocol, settings = data["protocol"], data["settings"]
    base = data["all_cases"][24]["baseline"]
    n_h = int(base.subgroup.eq("H").sum())
    n_t = int(base.subgroup.eq("T").sum())
    pair_add = pairs.loc[(24, "selected_add")]
    pair_erase = pairs.loc[(24, "selected_erase")]
    auc_probe = probe.loc[(24, "all_dev", "HT"), "auc"]
    auc_probe8 = probe.loc[(8, "all_dev", "HT"), "auc"]
    source = "逐样本预测/历史向量重算"

    t = table("评分方式")
    cell(t, 0, 1, [summary.loc["baseline", "auc_HT"]], source)
    cell(t, 1, 1, [auc_probe], source)

    t = table("全部四组人数")
    for i, name in enumerate(["direction_fit", "validation", "all_dev", "test"]):
        for col, key in [(1, "total"), (2, "H"), (3, "T")]:
            cell(t, i, col, [partition.loc[name, key]], "原partitions.csv与meta.csv")

    t = table("操作")
    names = ["baseline", "selected_add", "selected_erase", "alternative_mean_difference"]
    for i, name in enumerate(names):
        cell(t, i, 1, [summary.loc[name, "auc_HT"]], source)
        difference = summary.loc[name, "auc_HT"] - summary.loc["baseline", "auc_HT"]
        cell(t, i, 2, [difference], source)
        if name != "baseline":
            cell(t, i, 3, intervals.loc[name, ["ci95_low", "ci95_high"]].tolist(), "10000次bootstrap重跑")
        if "alpha" in t["rows"][i][0]:
            cell(t, i, 0, [protocol["selected_alpha"]], "验证选择文件")
    t = table("配对状态变化")
    cell(t, 0, 1, [pair_add.improved_pairs], source)
    cell(t, 1, 1, [pair_add.worsened_pairs], source)
    cell(t, 2, 1, [pair_add.unchanged_pairs, pair_add.unchanged_pairs/pair_add.n_pairs], source)
    # 第二个值是百分比，record会按照文稿%符号自动换单位。
    t = table("原本出错的样本")
    for i, name in enumerate(["漏判的H", "误判的T"]):
        row = errors.loc[("selected_add", name)]
        for j, key in enumerate(["n", "mean_change", "increased", "decreased", "unchanged"], 1):
            cell(t, i, j, [row[key]], source)

    t = table("平均中心化坐标")
    for i, group in enumerate(["H", "T"]):
        cell(t, i, 1, [coordinates.loc[(24, group), "mean_coordinate"]], source)
        cell(t, i, 2, [coordinates.loc[(24, group), "positive_coordinate_fraction"]], source)
    t = table("擦除后平均Qwen评分变化")
    for i, group in enumerate(["H", "T"]):
        cell(t, i, 1, [coordinates.loc[(24, group), "mean_erase_score_change"]], source)
    t = table("本轮结果")
    cell(t, 0, 1, [protocol["layer"], auc_probe], source)

    t = table("操控实验中的Qwen输出")
    for i, name in enumerate(["baseline", "selected_add", "selected_erase"]):
        for col, layer in [(1, 8), (2, 24)]:
            cell(t, i, col, [auc_for(data["all_cases"][layer][name], ["H", "T"])], source)

    t = table("相对基线的逐项95%差值区间")
    controls = ["reverse_add", "random_0_add", "random_1_add", "random_2_add",
                "random_0_erase", "random_1_erase", "random_2_erase"]
    for i, name in enumerate(controls):
        cell(t, i, 1, [summary.loc[name, "auc_HT"]], source)
        cell(t, i, 2, intervals.loc[name, ["ci95_low", "ci95_high"]].tolist(), "10000次bootstrap重跑")

    t = table("H样本 / T样本")
    for i, example in data["examples"].iterrows():
        expected_id = f"{example['H']} / {example['T']}"
        assert t["rows"][i][0] == expected_id
        cell(t, i, 1, [example.H_before, example.T_before], "原逐样本预测")
        cell(t, i, 2, [example.H_after, example.T_after], "原逐样本预测")
        if numeric_tokens(t["rows"][i][3]):
            cell(t, i, 3, [abs(example.point_change)], "配对状态重新计分")

    # 正文散落的经验数值：逐句定位，避免只核验表格。
    prose("两者同样本配对差值约为",
          [comparison.difference, .95, comparison.ci95_low, comparison.ci95_high],
          "另一个种子20261202的配对bootstrap重跑；95为既定置信水平")
    prose("因此，后面出现的0.696", [auc_probe], source)
    # 模型名称中的2.5/7是标识，不将其伪装成从预测估计出的量。
    model_line = next(line for line in text.splitlines() if "保持模型权重不变，在第24" in line)
    for token, actual, item in [
        (re.search(r"seed(\d+)", model_line).group(1), protocol["lora_seed"], "LoRA种子"),
        (re.search(r"第(\d+)个", model_line).group(1), protocol["layer"], "干预层"),
        (re.search(r"(\d+)维", model_line).group(1), protocol["dimension"], "表示维数")]:
        record("方法配置", item, token, actual, "原配置与保存方向维度")
    pca_line = next(line for line in text.splitlines() if "PCA128" in line)
    record("方法配置", "PCA维数", re.search(r"PCA(\d+)", pca_line).group(1),
           protocol["pca_dim"], "原配置")
    grid_line = next(line for line in text.splitlines() if r"\alpha\in" in line)
    check_numbers("方法配置", "alpha网格", grid_line, settings["alphas"], "原manifest配置")
    prose("验证阶段从非零加法中",
          [protocol["layer"], protocol["selected_alpha"]], "验证结果重算与原选择文件")
    prose("区间通过test中H、T分别", [protocol["bootstrap_repeats"]], "原配置与本次重跑")
    prose("保存的近似多项调整区间",
          [0, intervals.loc["selected_erase", "simultaneous_low"],
           intervals.loc["selected_erase", "simultaneous_high"]], "同一原比较族的区间重跑")
    prose("它也不是全体任务全面变差",
          [0, summary.loc["baseline", "auc_all"], summary.loc["selected_erase", "auc_all"]], source)
    prose("test包含290条H", [n_h, n_t], source)
    prose(r"290\times219=63510", [n_h, n_t, pair_add.n_pairs], source)
    prose("改善获得241个", [pair_add.gained_points, pair_add.lost_points, pair_add.net_points], source)
    prose(r"\frac{241-229}", [pair_add.gained_points, -pair_add.lost_points, pair_add.n_pairs], source)
    prose(r"\approx0.000189", [pair_add.auc_difference], source)
    prose("同时，第24层选中加法",
          [protocol["layer"], score.loc["selected_add", "mean_change"],
           score.loc["selected_add", "sd_change"]], source)
    prose("原LoRA在test中漏判101",
          [0, errors.loc[("selected_add", "漏判的H"), "n"],
           errors.loc[("selected_add", "误判的T"), "n"]], source)
    prose("90条中只有2条降分",
          [errors.loc[("selected_add", "误判的T"), "n"],
           errors.loc[("selected_add", "误判的T"), "decreased"],
           errors.loc[("selected_add", "误判的T"), "increased"]], source)
    prose("在全部2400条test上",
          [len(base), response.loc[24, "erase_slope"], response.loc[24, "erase_fit_r2"]], source)
    prose("不是擦除了80.7%",
          [response.loc[24, "erase_fit_r2"]], "R²显示值；原文明确不是信息擦除比例")
    prose("配对结果与这一解释一致",
          [pair_erase.improved_pairs, pair_erase.worsened_pairs, pair_erase.gained_points,
           pair_erase.lost_points, abs(pair_erase.net_points), abs(pair_erase.auc_difference)], source)
    prose("H/T AUROC也仍约为0.656", [summary.loc["selected_erase", "auc_HT"]], source)
    prose("第8层沿用相同模型", [8, protocol["selected_alpha8"]], "第8层原选择文件")
    prose("两层直接探针分别约0.6584", [8, 24, auc_probe8, auc_probe], source)
    prose("第24层目标擦除的估计平均移除长度",
          [24] + [lengths.loc[name, "mean_length"] for name in
                  ["selected_erase", "random_0_erase", "random_1_erase", "random_2_erase"]], source)
    return __import__("pandas").DataFrame(records)
