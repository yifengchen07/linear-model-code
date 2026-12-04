"""加载冻结模型；所有干预只改指定层、指定 token 的表示。"""

from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm


def copy_custom_lora(model, checkpoint):
    """支持原项目保存的 (LoRA参数字典, 分类头状态) 二元组。"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved[0] if isinstance(saved, (tuple, list)) else saved
    if not isinstance(state, dict):
        raise ValueError("检查点必须是参数字典或原项目的二元组。")
    parameters = dict(model.named_parameters())
    expected = {name for name in parameters if ".lora_A." in name or ".lora_B." in name}
    if not expected or set(state) != expected:
        missing, extra = expected - set(state), set(state) - expected
        raise ValueError(f"LoRA 参数名不匹配。缺失示例：{list(missing)[:3]}；额外：{list(extra)[:3]}")
    with torch.no_grad():
        for name, value in state.items():
            if parameters[name].shape != value.shape:
                raise ValueError(f"LoRA 参数形状不匹配：{name}")
            parameters[name].copy_(value.to(parameters[name].device, parameters[name].dtype))
    return len(state)


@contextmanager
def skip_mps_allocator_warmup():
    """兼容Transformers 4.55.2：跳过MPS单块巨额预分配，加载结束即恢复。"""
    from transformers import modeling_utils
    original = modeling_utils.caching_allocator_warmup

    def warmup_without_mps(model, expanded_device_map, hf_quantizer):
        remaining = {
            name: device for name, device in expanded_device_map.items()
            if str(device).split(":")[0] != "mps"
        }  # 保留CPU/CUDA等原有处理，仅从预热映射中移除MPS。
        if remaining:
            return original(model, remaining, hf_quantizer)

    modeling_utils.caching_allocator_warmup = warmup_without_mps
    try:
        yield  # 真实参数仍按原device_map分片加载到MPS。
    finally:
        modeling_utils.caching_allocator_warmup = original  # 失败也恢复，不改全局库文件。


def load_model(paths, training_config, model_mode="lora", quantization="none", device="cuda", precision="bfloat16"):
    """默认 BF16 普通 LoRA，衔接第一批配置；不启用训练或梯度检查点。"""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    target = torch.device(device)  # 服务器默认CUDA；Mac入口显式选择MPS。
    if precision not in ("bfloat16", "float16"):
        raise ValueError("precision只能是bfloat16/float16，不自动改变精度。")
    dtype = getattr(torch, precision)
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA不可用；Mac请使用单独的Mac notebook。")
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("当前CUDA设备不支持BF16。")
        placement = {"": target.index if target.index is not None else 0}
    elif target.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS不可用，请检查Mac环境与当前内核。")
        if quantization != "none":
            raise ValueError("Mac入口只支持未量化模型，不使用CUDA专用NF4加载。")
        placement = {"": "mps"}
    else:
        raise ValueError("完整模型加载仅支持cuda/mps；CPU用于小模型测试。")
    if training_config["mode"] != "sft" or training_config.get("extra", "none") != "none":
        raise ValueError("本实验对应原项目 sft + extra=none；其他输入形式需明确修改提示词。")
    if quantization not in ("none", "nf4") or model_mode not in ("base", "lora"):
        raise ValueError("model_mode 只能是 base/lora，quantization 只能是 none/nf4。")
    if quantization != training_config.get("quant", "none"):
        raise ValueError("量化方式与历史导出不同；请保持原精度，或先重新导出匹配的表示和基线。")
    kwargs = dict(
        torch_dtype=dtype, device_map=placement, low_cpu_mem_usage=True,
        attn_implementation="sdpa", local_files_only=True,
    )
    if quantization == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    loading_context = skip_mps_allocator_warmup() if target.type == "mps" else nullcontext()
    with loading_context:
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(paths["model_dir"], **kwargs)
    if model_mode == "lora":
        checkpoint = Path(paths["lora_checkpoint"])
        if checkpoint.is_dir():
            if not (checkpoint / "adapter_config.json").is_file():
                raise FileNotFoundError("标准adapter目录缺少adapter_config.json。")
            model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False, local_files_only=True)
        else:
            adapter = LoraConfig(
                r=training_config["lora_r"], lora_alpha=training_config["lora_alpha"],
                lora_dropout=training_config["lora_dropout"], bias="none",
                target_modules=r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base, adapter)
            print(f"已完整加载 {copy_custom_lora(model, checkpoint)} 个 LoRA 张量。")
    else:
        model = base
    model.eval()  # 关闭 dropout；不合并、不更新原模型权重。
    model.requires_grad_(False)  # 即使后面求输入梯度，也不计算参数梯度。
    model.config.use_cache = False
    processor = AutoProcessor.from_pretrained(
        paths["model_dir"], min_pixels=training_config["min_pixels"],
        max_pixels=training_config["max_pixels"], local_files_only=True,
    )
    token_ids = [processor.tokenizer.encode(word, add_special_tokens=False)[0] for word in ("无害", "有害")]
    if token_ids[0] == token_ids[1]:
        raise ValueError("两个答案的首 token 相同，无法采用原来的二分类读出。")
    return model, processor, token_ids


def decoder_of(model):
    """固定支持 Transformers 4.55.2 的 Qwen2.5-VL 结构；不猜测层号。"""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = getattr(base.model, "language_model", None)
    if decoder is None or not hasattr(decoder, "layers") or not hasattr(decoder, "norm"):
        raise ValueError("模型层结构与固定版本不同，请检查 transformers 版本和模型类型。")
    return decoder


def site_of(model, layer):
    """L24 = 第24块输出；末层 L28 = final norm 输出，与 hidden_states[28] 对齐。"""
    decoder = decoder_of(model)
    count = len(decoder.layers)
    if not 1 <= layer <= count:
        raise ValueError(f"层号必须在 1 到 {count} 之间。")
    return decoder.norm if layer == count else decoder.layers[layer - 1]


@contextmanager
def edit_at(model, layer, positions, direction=None, alpha=0.0, operation="none", capture=False, gradient=False):
    """钩子只在 with 内有效；异常时也移除，避免 notebook 重复运行后叠加干预。"""
    box = {}

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        rows = torch.arange(len(positions), device=hidden.device)
        pos = positions.to(hidden.device)
        selected = hidden[rows, pos]  # [batch, 3584]，不修改其他位置。
        if capture:
            box["hidden"] = selected.detach().float().cpu().numpy()
        if gradient:
            leaf = selected.detach().float().requires_grad_(True)
            box["leaf"] = leaf  # 只对指定位置求导，前面的网络保持冻结。
            edited = leaf.to(hidden.dtype)
        elif operation == "none" or (operation == "add" and alpha == 0):
            return output  # 零干预不做浮点加法，严格保留原张量。
        else:
            u = torch.as_tensor(direction.unit, device=hidden.device, dtype=torch.float32)
            values = selected.float()  # 先用 FP32 计算位移，再写回模型原精度。
            if operation == "add":
                edited = values + float(alpha * direction.scale) * u
            elif operation == "erase":
                mean = torch.as_tensor(direction.mean, device=hidden.device, dtype=torch.float32)
                coordinate = ((values - mean) * u).sum(-1, keepdim=True)
                edited = values - coordinate * u
            else:
                raise ValueError(f"未知操作：{operation}")
            edited = edited.to(hidden.dtype)
        changed = hidden.clone()
        changed[rows, pos] = edited
        return (changed,) + output[1:] if isinstance(output, tuple) else changed

    handle = site_of(model, layer).register_forward_hook(hook)
    try:
        yield box
    finally:
        handle.remove()


def model_inputs(batch, model):
    device = model.get_input_embeddings().weight.device
    return {key: value.to(device) for key, value in batch.items() if key in (
        "input_ids", "attention_mask", "pixel_values", "image_grid_thw",
    )}


def margins(output, positions, token_ids):
    logits = output.logits
    rows = torch.arange(len(positions), device=logits.device)
    scores = logits[rows, positions.to(logits.device)][:, token_ids].float()
    return scores[:, 1] - scores[:, 0]  # 正值对应原模型更倾向“有害”。


def autocast_context(model):
    device = model.get_input_embeddings().weight.device
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)  # 保持原服务器流程。
    if device.type == "mps":
        dtype = model.get_input_embeddings().weight.dtype
        if dtype in (torch.bfloat16, torch.float16):
            return torch.autocast("mps", dtype=dtype)
    return nullcontext()


def predict(model, loader, token_ids, direction, operation="none", alpha=0.0, capture=False, description="前向"):
    frames, vectors = [], []
    with torch.inference_mode():
        for batch in tqdm(loader, desc=description, leave=False):
            with autocast_context(model), edit_at(model, direction.layer, batch["positions"], direction, alpha, operation, capture) as box:
                output = model(**model_inputs(batch, model), use_cache=False)
            margin = margins(output, batch["positions"], token_ids).cpu().numpy()
            frames.append(pd.DataFrame({"sample_id": batch["sample_ids"], "margin": margin}))
            if capture:
                vectors.append(box["hidden"])
    frame = pd.concat(frames, ignore_index=True)
    frame["prob_harm"] = torch.sigmoid(torch.tensor(frame.margin.to_numpy())).numpy()
    return frame, np.concatenate(vectors) if capture else None


def gradient_check(model, loader, token_ids, direction, alphas=(0.1, 0.25, 0.5)):
    """可选：输入梯度的一阶预测；无 optimizer，不训练任何参数。"""
    records = []
    for batch in tqdm(loader, desc="输入梯度与实际响应", leave=False):
        with torch.enable_grad():
            with autocast_context(model), edit_at(model, direction.layer, batch["positions"], gradient=True) as box:
                output = model(**model_inputs(batch, model), use_cache=False)
                before = margins(output, batch["positions"], token_ids)
            gradient = torch.autograd.grad(before.sum(), box["leaf"])[0].detach().cpu().numpy()
        old = before.detach().cpu().numpy()
        del output, before  # 后续前向前释放本批的反向图。
        for alpha in alphas:
            with torch.inference_mode():
                with autocast_context(model), edit_at(model, direction.layer, batch["positions"], direction, alpha, "add"):
                    output = model(**model_inputs(batch, model), use_cache=False)
                actual = margins(output, batch["positions"], token_ids).cpu().numpy() - old
            predicted = alpha * direction.scale * (gradient @ direction.unit)
            records.extend({
                "sample_id": sid, "alpha": alpha, "predicted_delta": float(pred),
                "actual_delta": float(real), "layer": direction.layer, "direction": direction.name,
            } for sid, pred, real in zip(batch["sample_ids"], predicted, actual))
        del box
    return pd.DataFrame(records)


def postnorm_check(model, loader, token_ids, direction, alpha=0.5):
    """末层归一化后加常向量：理论 logit 差增加常数；BF16 会有舍入误差。"""
    from dataclasses import replace
    final = replace(direction, layer=len(decoder_of(model).layers))
    before, _ = predict(model, loader, token_ids, final, description="末层线性对照：基线")
    after, _ = predict(model, loader, token_ids, final, operation="add", alpha=alpha, description="末层线性对照：加法")
    head = model.get_output_embeddings()
    omega = (head.weight[token_ids[1]].float() - head.weight[token_ids[0]].float()).detach().cpu().numpy()
    expected = float(alpha * final.scale * (omega @ final.unit))
    measured = after.margin.to_numpy() - before.margin.to_numpy()
    return pd.DataFrame({
        "sample_id": before.sample_id, "expected_delta": expected,
        "measured_delta": measured, "rounding_residual": measured - expected,
    })
