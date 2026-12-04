"""编排实验、检查历史基线、缓存预测；不在这里挑选 test 上的最好结果。"""

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .data import file_hash, subset
from .directions import random_controls
from .model import predict


@dataclass
class Condition:
    name: str
    direction: object
    operation: str = "none"
    alpha: float = 0.0
    family: str = "baseline"


def atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)  # 只有完整写入后才出现正式文件。


def prepare_run(paths, settings, meta, training_config):
    """配置/代码/输入改变会产生新目录，避免误用旧缓存。"""
    inputs = {}
    files = [Path(paths["meta_csv"]), Path(paths["training_config"])]
    files += [Path(paths["split_dir"]) / f"{split}.json" for split in ("dev", "test")]
    files += [Path(paths["hidden_dir"]) / f"L{layer}.npy" for layer in settings["layers"]]
    files += [Path(paths["hidden_dir"]) / "prob_1.npy"]
    checkpoint = Path(paths["lora_checkpoint"])
    if settings["model_mode"] == "lora":
        files += list(checkpoint.glob("adapter*")) if checkpoint.is_dir() else [checkpoint]
    files += sorted(Path(__file__).parent.glob("*.py"))
    for path in files:
        inputs[str(path.resolve())] = file_hash(path)
    model_files = [
        (p.name, p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(Path(paths["model_dir"]).iterdir()) if p.is_file()
    ]  # 权重体积较大，这里记录文件名/大小/时间；LoRA、数据和代码计算 SHA256。
    image_files = [
        (row.sample_id, (Path(paths["image_root"]) / row.sample_id).stat().st_size,
         (Path(paths["image_root"]) / row.sample_id).stat().st_mtime_ns)
        for row in meta.itertuples()
    ]
    versions = {"python": platform.python_version()}
    for package in ("torch", "transformers", "peft", "accelerate", "numpy", "pandas", "scipy", "scikit-learn"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    manifest = dict(
        paths={key: str(value) for key, value in paths.items()}, settings=settings,
        training_config=training_config, input_hashes=inputs,
        model_files=model_files, image_files=image_files, versions=versions,
    )
    encoded = json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    root = Path(paths["output_root"]) / f'{settings["run_mode"]}_{digest}'
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_bytes(encoded)
    return root


def run_condition(model, loader, token_ids, rows, condition, directory):
    """每个条件独立缓存；再次运行 notebook 可以跳过已完成的条件。"""
    path = Path(directory) / f"{condition.name}.csv"
    signature = {
        "ids": list(rows.sample_id), "name": condition.name, "layer": condition.direction.layer,
        "operation": condition.operation, "alpha": float(condition.alpha),
        "scale": float(condition.direction.scale),
        "unit": hashlib.sha256(condition.direction.unit.tobytes()).hexdigest(),
        "mean": hashlib.sha256(condition.direction.mean.tobytes()).hexdigest(),
    }
    stamp = path.with_suffix(".json")
    if path.exists() and stamp.exists() and json.loads(stamp.read_text()) == signature:
        cached = pd.read_csv(path, dtype={"sample_id": str})
        if list(cached.sample_id) == list(rows.sample_id) and cached.margin.notna().all():
            print(f"复用：{condition.name}")
            return cached
    predicted, _ = predict(
        model, loader, token_ids, condition.direction,
        operation=condition.operation, alpha=condition.alpha, description=condition.name,
    )
    frame = rows.merge(predicted, on="sample_id", how="left", validate="one_to_one")
    if frame.margin.isna().any() or not np.isfinite(frame.margin).all():
        raise ValueError("预测缺失或含非有限数，不写缓存。")
    frame["condition"] = condition.name
    frame["layer"] = condition.direction.layer
    frame["direction"] = condition.direction.name
    frame["family"] = condition.family
    frame["operation"] = condition.operation
    frame["alpha"] = condition.alpha
    frame["step_length"] = condition.alpha * condition.direction.scale if condition.operation == "add" else np.nan
    atomic_csv(frame, path)
    stamp.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
    return frame


def baseline_audit(model, loader, token_ids, rows, meta, hidden_dir, direction,
                   prob_tolerance=0.02, hidden_tolerance=0.02,
                   reference_policy="strict", report_dir=None):
    """strict要求历史匹配；record仅记录跨后端差异，零干预检查始终必须通过。"""
    if reference_policy not in ("strict", "record"):
        raise ValueError("reference_policy只能是strict或record。")
    predicted, fresh = predict(model, loader, token_ids, direction, capture=True, description="历史基线核对")
    reference_rows = meta.set_index("sample_id").index.get_indexer(predicted.sample_id)
    if (reference_rows < 0).any():
        raise ValueError("预测ID不在历史元数据中。")
    reference_h = np.load(Path(hidden_dir) / f"L{direction.layer}.npy", mmap_mode="r")[reference_rows].astype(float)
    reference_p = np.load(Path(hidden_dir) / "prob_1.npy", mmap_mode="r")[reference_rows].astype(float)
    if fresh.shape != reference_h.shape or not np.isfinite(fresh).all():
        raise ValueError("历史/当前向量形状不一致，或当前向量含非有限数。")
    relative_rmse = float(np.sqrt(np.mean((fresh - reference_h) ** 2)) / max(np.sqrt(np.mean(reference_h ** 2)), 1e-12))
    probability_error = float(np.max(np.abs(predicted.prob_harm.to_numpy() - reference_p)))
    zero, _ = predict(model, loader, token_ids, direction, operation="add", alpha=0, description="本机零干预核对")
    zero_margin = zero.set_index("sample_id").loc[list(predicted.sample_id), "margin"].to_numpy()
    zero_error = float(np.max(np.abs(zero_margin - predicted.margin.to_numpy())))
    zero_passed = bool(np.allclose(zero_margin, predicted.margin.to_numpy(), atol=1e-5, rtol=1e-5))
    historical_passed = relative_rmse <= hidden_tolerance and probability_error <= prob_tolerance
    report = dict(
        hidden_relative_rmse=relative_rmse, maximum_probability_error=probability_error,
        hidden_tolerance=hidden_tolerance, probability_tolerance=prob_tolerance,
        historical_reference_passed=bool(historical_passed), zero_intervention_passed=zero_passed,
        zero_maximum_margin_error=zero_error, reference_policy=reference_policy,
        runtime_device=str(model.get_input_embeddings().weight.device),
        runtime_dtype=str(model.get_input_embeddings().weight.dtype),
    )
    samples = predicted.copy()
    samples["reference_probability"] = reference_p
    samples["probability_difference"] = samples.prob_harm.to_numpy() - reference_p
    samples["hidden_relative_rmse"] = np.sqrt(np.mean((fresh-reference_h)**2, axis=1)) / np.maximum(np.sqrt(np.mean(reference_h**2, axis=1)), 1e-12)
    samples["hidden_cosine"] = np.sum(fresh*reference_h, axis=1) / np.maximum(np.linalg.norm(fresh, axis=1)*np.linalg.norm(reference_h, axis=1), 1e-12)
    if report_dir is not None:  # 即使严格检查失败，也先保存诊断，不只留下异常文字。
        directory = Path(report_dir)
        directory.mkdir(parents=True, exist_ok=True)
        atomic_csv(samples, directory / "baseline_audit_samples.csv")
        (directory / "baseline_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not zero_passed:  # record模式也不允许非零的“零干预”。
        raise ValueError(f"本机零干预核对失败：{report}")
    if not historical_passed:
        if reference_policy == "strict":
            raise ValueError(f"历史基线核对失败：{report}\n先检查模型/LoRA、图文输入、版本和层位置；不要先放宽阈值。")
        print("历史数值匹配：未通过（已记录，不视为CUDA复现成功）。后续仅比较同一Mac后端的基线与干预。")
    return report


def validation_conditions(bank, layers, families, alphas):
    first = bank[(layers[0], families[0])]
    conditions = [Condition("baseline", first)]
    for layer in layers:
        for family in families:
            direction = bank[(layer, family)]
            prefix = f"L{layer}_{family}"
            for alpha in alphas:
                if alpha != 0:
                    label = str(float(alpha)).replace("-", "minus").replace(".", "p")
                    conditions.append(Condition(f"{prefix}_add_{label}", direction, "add", float(alpha), family))
            conditions.append(Condition(f"{prefix}_erase", direction, "erase", family=family))
    return conditions


def choose_on_validation(summary, conditions):
    """预先指定主指标 H/T AUROC；擦除只作机制分析，不参与选最优加法。"""
    candidates = summary[summary.operation.eq("add")].copy()
    if candidates.empty:
        raise ValueError("至少设置一个非零 alpha。")
    candidates["absolute_alpha"] = candidates.alpha.abs()
    ranked = candidates.sort_values(["auc_HT", "absolute_alpha", "condition"], ascending=[False, True, True])
    selected = ranked.iloc[0].condition
    return next(condition for condition in conditions if condition.name == selected)


def test_conditions(bank, chosen, families, random_count=3, seed=20261201):
    """test 只检查已选方案及预定对照，不再扫描全部强度。"""
    direction = bank[(chosen.direction.layer, chosen.direction.name)]
    cases = [Condition("baseline", direction)]
    if chosen.operation == "none":
        return cases  # 验证集没找到超过基线的加法时，明确保留这个结果。
    cases += [
        Condition("selected_add", direction, "add", chosen.alpha, direction.name),
        Condition("reverse_add", direction, "add", -chosen.alpha, direction.name),
        Condition("selected_erase", direction, "erase", family=direction.name),
    ]
    for family in families:
        if family != direction.name:
            other = bank[(direction.layer, family)]
            cases.append(Condition(f"alternative_{family}", other, "add", chosen.alpha, family))
    for control in random_controls(direction, random_count, seed):
        cases += [
            Condition(f"{control.name}_add", control, "add", chosen.alpha, "random"),
            Condition(f"{control.name}_erase", control, "erase", family="random"),
        ]
    return cases
