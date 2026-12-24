"""Import the checkout as a Python package without HF remote-code loading."""
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def native_classes(path):
    path = Path(path).resolve()
    package = "_comor_native_glm_" + str(abs(hash(path)))
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(path)]
        sys.modules[package] = module
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        config = import_module(package + ".configuration_chatglm").ChatGLMConfig
        model = import_module(package + ".modeling_chatglm").ChatGLMForConditionalGeneration
        tokenizer = import_module(package + ".tokenization_chatglm").ChatGLMTokenizer
    finally:
        sys.dont_write_bytecode = previous
    return config, model, tokenizer


def load_local(path, device):
    config_cls, model_cls, tokenizer_cls = native_classes(path)
    tokenizer = tokenizer_cls(vocab_file=str(Path(path) / "tokenizer.model"))
    config = config_cls.from_json_file(str(Path(path) / "config.json"))
    config.torch_dtype = torch.bfloat16
    config.use_cache = False
    model, info = model_cls.from_pretrained(
        str(path), config=config, torch_dtype=torch.bfloat16, local_files_only=True,
        output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Unexpected backbone loading report: {info}")
    model.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    return model, tokenizer


class RoutedCoreAttention(nn.Module):
    """Native GLM inverts boolean masks. Additive masks already encode causality."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, query_layer, key_layer, value_layer, attention_mask):
        if attention_mask is None or attention_mask.dtype == torch.bool:
            return self.inner(query_layer, key_layer, value_layer, attention_mask)
        if not attention_mask.is_floating_point():
            raise TypeError("Expected a boolean or floating-point attention mask")
        q, k, v = (x.permute(1, 2, 0, 3) for x in (query_layer, key_layer, value_layer))
        context = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask.to(q.dtype), dropout_p=0., is_causal=False)
        return context.permute(2, 0, 1, 3).flatten(2)


class CheckpointBlock(nn.Module):
    """Native GLM skips its checkpoint path in eval. Keep every block in eval."""
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.enabled = False

    def forward(self, hidden, *args, **kwargs):
        if self.enabled and torch.is_grad_enabled() and (
                hidden.requires_grad or any(torch.is_tensor(a) and a.requires_grad for a in args)):
            return checkpoint(self.block, hidden, *args, use_reentrant=False, **kwargs)
        return self.block(hidden, *args, **kwargs)
