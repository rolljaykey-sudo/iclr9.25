"""Synthetic checks for the split seal, compact decoder and training contracts."""
from contextlib import ExitStack
from pathlib import Path
import io
import pickle
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import data, protocol, readout
from .backends import load_tokenizer
from .lora import LowRank, QVProjection, projection_roles
from .model import FRAME_WIDTHS, build_model
from .protocol import BACKBONES, DATASETS


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _nesting():
    rng = np.random.default_rng(376)
    n = 20
    p = rng.random((n, 3, 7))
    rows = dict(T=rng.normal(size=n), G=rng.normal(size=n), probabilities=p/p.sum(2, keepdims=True),
                presence=rng.integers(2, size=(n, 2)), logits_T=rng.normal(size=(n, 31)),
                logits_G=rng.normal(size=(n, 31)))
    static = dict(variant="U_four", track="plain", family="dual_7b", b=.02, a=-.05,
                  c=.17, visual_center=.22, trainable=["b", "a", "c", "w"])
    temperatures = {"T": {"temperature": .85}, "G": {"temperature": 1.23}}
    fits = dict(temperatures=temperatures, models={"U_four": static})
    for w in (0., .37, 1.):
        static["w"] = w
        base, _ = readout.predict(fits, "U_four", rows)
        for name, dim in readout.DIM.items():
            fits["models"][name] = {"theta": [0.] * dim}
            pred, gate = readout.predict(fits, name, rows)
            _require(np.array_equal(base, pred) and np.all(gate == w), f"{name} lost U_four nesting")
    return list(readout.DIM)


def _seal():
    # Exercise the public data entry point on an empty root. Any access past the
    # authorization check is an error, including attempts to stat a real archive.
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as tmp, patch.object(
            data, "_stat", side_effect=AssertionError("Attempted sealed archive access")), patch.object(
                protocol, "OUTPUT", Path(tmp)):
        manifest = {"synthetic": True}
        root = Path(tmp) / protocol.fingerprint(manifest)
        protocol.atomic_json(root / "protocol.json", manifest)
        for flag in (False, True):
            try:
                data.open_part(root, "mosi", "test", "G", unlock_test=flag)
            except PermissionError as exc:
                _require(("3b" if flag else "--unlock-test") in str(exc), f"Unexpected seal failure: {exc}")
                continue
            raise AssertionError(f"Opened sealed test split (unlock_test={flag})")
    return {"flag_required": True, "receipt_required": True}


def _split_bytes():
    """Verify ordinary reads and NumPy mappings do not touch sealed test value bytes."""
    from unittest.mock import patch

    train = dict(id=["fixture"], raw_text=["sample"], audio_lengths=[1], vision_lengths=[1],
                 regression_labels=np.array([.3], dtype=np.float32))
    train.update({k: np.arange(6, dtype=np.float32).reshape(1, 2, 3) for k in ("text", "audio", "vision", "text_bert")})
    sealed = {"regression_labels": np.array([458.12345, -342.89765], dtype=np.float32),
              "audio": np.arange(36, 71, dtype=np.float32).reshape(1, 5, 7),
              "raw_text": ["unique sealed transcript sentinel"]}
    sentinels = [sealed["regression_labels"].tobytes(), sealed["audio"].tobytes(), sealed["raw_text"][0].encode()]
    memmap = np.memmap
    for version in (3, 4, 5):
        payload = pickle.dumps({"test": sealed, "train": train}, protocol=version)
        _require(all(payload.count(s) == 1 for s in sentinels), "Ambiguous synthetic test byte range")
        spans = [(payload.index(s), payload.index(s)+len(s)) for s in sentinels]
        def check(start, size):
            _require(size >= 0 and all(start + size <= a or start >= b for a, b in spans),
                     f"Read a sealed value while indexing pickle protocol {version}")
        class GuardedFile(io.FileIO):
            def read(self, size=-1):
                check(self.tell(), size)
                return super().read(size)

            def readline(self, size=-1):
                start = self.tell()
                result = super().readline(size)
                check(start, len(result))
                return result

        def checked_map(stream, *, dtype, mode, offset, shape, order):
            check(offset, np.dtype(dtype).itemsize * int(np.prod(shape)))
            return memmap(stream, dtype=dtype, mode=mode, offset=offset, shape=shape, order=order)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pkl"
            path.write_bytes(payload)
            with GuardedFile(path, "r") as stream, patch.object(np, "memmap", checked_map):
                selected = data._selected(stream, "train")
                for k in train:
                    _require(np.array_equal(selected[k], train[k]), f"Wrong synthetic training field {k}")
    return {"pickle_protocols": [3, 4, 5], "protected_fields": sorted(sealed)}


class _Tokenizer:
    """Deterministic tokenizer for exercising either protocol in either environment."""
    @staticmethod
    def encode(text, *, add_special_tokens):
        _require(not add_special_tokens, "Unexpected tokenizer-added special tokens")
        return [sum(map(ord, word)) % 8000 + 1 for word in text.split()]


def _rows(ds):
    rng = torch.Generator().manual_seed(172)
    rows = []
    for i, transcript in enumerate(("Okay.", "A longer transcript for the padding check.")):
        row = {"id": f"synthetic$_${i}", "raw_text": transcript, "labels": torch.tensor(.25 - i*.6),
               "quality": torch.tensor([.3 + i*.5, .8 - i*.6]), "presence": torch.tensor([True, True])}
        for j, (key, width) in enumerate(zip(("audio", "vision"), FRAME_WIDTHS[ds])):
            n = 3 + i * 3 + j
            row[key] = torch.randn(n, width, generator=rng)
            row[key + "_lengths"] = torch.tensor(n)
        rows.append(row)
    return rows


def _compact(bb, tokenizer, profile):
    collate = data.make_collator(tokenizer, bb, profile)
    rows = _rows(profile)
    rows[1]["raw_text"] = " x" * 160
    rows[0]["presence"][1] = False
    rows[0]["vision"] = rows[0]["vision"][:0]
    rows[0]["vision_lengths"] = torch.tensor(0)
    batch = collate(rows)
    def tokens(s):
        return list(tokenizer.encode(s, add_special_tokens=False))
    for i, row in enumerate(rows):
        prefix = [BACKBONES[bb]["start"]] + tokens(row["raw_text"])[:128] + tokens(data.TEXT_PROMPTS[profile])
        before, after = tokens("<Multimodal>"), tokens("</Multimodal>")
        slots = list(range(len(prefix) + len(before), len(prefix) + len(before) + 8))
        prompt = tokens(data.MULTIMODAL_PROMPTS[profile])
        ids = prefix + before + [data.PAD]*8 + after + prompt
        t, m = len(prefix)-1, len(ids)-1
        positions = torch.arange(batch["input_ids"].shape[1])
        _require(tuple(batch["slot_indices"][i].shape) == (2, 4) and
                 batch["slot_indices"][i].flatten().tolist() == slots, f"{bb} carrier positions")
        _require((batch["t_idx"][i].item(), batch["m_idx"][i].item()) == (t, m), f"{bb} terminals")
        masks = {"role_t_mask": positions <= t, "role_m_mask": (positions > t) & (positions <= m),
                 "prompt_m_mask": (positions > m-len(prompt)) & (positions <= m), "attention_mask": positions <= m}
        for key, target in masks.items():
            _require(torch.equal(batch[key][i], target), f"{bb} {key} differs from token layout")
        _require(batch["input_ids"][i].tolist() == ids + [data.PAD] * (len(positions)-len(ids)),
                 f"{bb} compact IDs")
    _require(batch["m_idx"][0] < batch["m_idx"][1] and len(positions) <= 256, "Expected compact right padding")
    return {"profile": profile, "t": batch["t_idx"].tolist(), "m": batch["m_idx"].tolist()}


def _lora(bb, native):
    fused = bb == "qwen18"
    width = BACKBONES[bb]["hidden"]
    value_width = width if fused else 512
    text = torch.tensor([[True, False, False]])
    multimodal = torch.tensor([[False, True, False]])
    x = torch.randn(1, 3, width)
    # In the matching environment call the production adapter installer and
    # assert the existing separate K projection retained its frozen identity.
    attn, layer, decoder = nn.Module(), nn.Module(), nn.Module()
    decoder.config = SimpleNamespace(hidden_size=width)
    k = None
    if fused:
        layer.attn = attn
        decoder.h = nn.ModuleList([layer])
        attn.c_attn = nn.Linear(width, width*3)
        attn.split_size = width
    else:
        layer.self_attn = attn
        decoder.layers = nn.ModuleList([layer])
        attn.q_proj, attn.v_proj = nn.Linear(width, width), nn.Linear(width, value_width)
        attn.k_proj = k = nn.Linear(width, value_width)
    if native:
        if fused:
            from .backends.qwen18 import Qwen18 as Backend
        else:
            from .backends.qwen25 import Qwen25 as Backend
        Backend(decoder).add_adapter(layer, 8, True)
        if not fused:
            _require(attn.k_proj is k, "Separate K projection was replaced")
    else:
        decoder.requires_grad_(False)
        if fused:
            attn.c_attn = QVProjection(attn.c_attn, 8, True, fused=True)
        else:
            attn.q_proj = QVProjection(attn.q_proj, 8, True)
            attn.v_proj = QVProjection(attn.v_proj, 8, True)
    q = attn.c_attn if fused else attn.q_proj
    v = None if fused else attn.v_proj
    adapters = [q] if fused else [q, v]
    for projection in adapters:
        projection.eval()
        for adapter in projection.modules():
            if isinstance(adapter, LowRank):
                nn.init.normal_(adapter.up.weight, std=.01)
    with projection_roles(text, multimodal):
        if fused:
            output = q(x)
            query, key, value = output.chunk(3, -1)
            qb, kb, vb = q.base(x).chunk(3, -1)
        else:
            query, key, value = q(x), k(x), v(x)
            qb, kb, vb = q.base(x), k(x), v.base(x)
        _require(query.shape == (1, 3, width) and key.shape == value.shape == (1, 3, value_width),
                 f"{bb} Q/K/V widths")
        _require(torch.equal(key, kb) and torch.equal(query[:, 2], qb[:, 2]) and
                 torch.equal(value[:, 2], vb[:, 2]), f"{bb} K or padding was adapted")
        _require(all((p[:, :2] != base[:, :2]).any(-1).all() for p, base in ((query, qb), (value, vb))),
                 f"{bb} missing Q/V role update")
        for adjusted, base, path in ((query, qb, q.adapter), (value, vb, q.value_adapter if fused else v.adapter)):
            _require(torch.equal(adjusted[:, 0], (base + path.text(x))[:, 0]) and
                     torch.equal(adjusted[:, 1], (base + path.multimodal(x))[:, 1]), f"{bb} wrong role adapter")
        (query.square().mean() + value.square().mean()).backward()
    for projection in adapters:
        for name, p in projection.named_parameters():
            if name.startswith("base."):
                _require(not p.requires_grad and p.grad is None, f"{bb} trainable base {name}")
            else:
                _require(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0,
                         f"{bb} dead adapter gradient {name}")
    if not fused:
        _require(all(not p.requires_grad and p.grad is None for p in k.parameters()), "K received gradients")
    return {"q": width, "k": value_width, "v": value_width, "native_installer": native}


def _gate_slicing():
    from .training import predict_rows

    class GateEcho(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.tensor(0.))

        def forward(self, batch, *, gamma_override=None, return_gamma=False, query_off=False):
            gamma = torch.as_tensor(gamma_override)
            score = gamma[:, 0, 0, 0].float()
            endpoint = dict(score=score, logits=score[:, None].expand(-1, 31), polarity=score)
            return {"T": endpoint, "G": endpoint, "gamma": gamma, "signed": score[:, None].expand(-1, 3)}

    ids = np.array([f"fixture-{i}" for i in range(6)])
    override = np.linspace(0., 1., 6*4*5*2, dtype=np.float32).reshape(6, 4, 5, 2)
    order = np.array([5, 0, 2, 4, 1])
    loader = [{"id": ids[group].tolist()} for group in (order[:2], order[2:4], order[4:])]
    result = predict_rows(GateEcho(), SimpleNamespace(ids=ids), loader, gamma_override=override, return_gamma=True)
    _require(np.array_equal(result["ids"], ids[order]) and np.array_equal(result["gamma"], override[order]),
             "Full-split overrides did not follow batch recipient IDs")
    return {"source_rows": len(ids), "observed_order": order.tolist(), "batches": len(loader)}


def cpu_checks():
    """Run on CPU, without a model checkpoint or a registered data split."""
    import transformers
    native = next(bb for bb, spec in BACKBONES.items() if spec["transformers"] == transformers.__version__)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(716)
        tokenizer = load_tokenizer(native)
        return {"seal": _seal(), "split_bytes": _split_bytes(), "zero_router_nesting": _nesting(),
                "compact": {bb: [_compact(bb, _Tokenizer(), p) for p in ("mosi", "sims")] for bb in BACKBONES},
                "native_tokenizer": {native: [_compact(native, tokenizer, p) for p in ("mosi", "sims")]},
                "lora": {bb: _lora(bb, native=bb == native) for bb in BACKBONES}, "predictor_gate_slicing": _gate_slicing()}


def _endpoint_equal(a, b, role):
    for field in ("score", "polarity", "logits"):
        _require(torch.equal(a[role][field], b[role][field]), f"{role} {field} depends on forbidden inputs")


def _check_forward(model, bb, rows, collate, device):
    from .training import _on_device

    model.eval()
    counts = [0] * BACKBONES[bb]["layers"]
    def count(index):
        def hook(module, args, result):
            counts[index] += 1
        return hook
    batch = _on_device(collate(rows), device)
    with torch.inference_mode(), ExitStack() as hooks:
        for i, layer in enumerate(model.layers):
            hooks.callback(layer.register_forward_hook(count(i)).remove)
        natural = model(batch, return_gamma=True)
    _require(counts == [1]*len(counts), f"Expected exactly one native invocation per layer, got {counts}")
    t, m = batch["t_idx"], batch["m_idx"]
    suffix = torch.arange(int((m[0]-t[0]).item()), device=device)[None, :] + t[:, None] + 1
    prompt = batch["prompt_m_mask"].gather(1, suffix)
    slots = (suffix[:, :, None, None] == batch["slot_indices"][:, None]).any(-1)
    eligible = prompt[:, :, None] | slots
    gamma = natural["gamma"]
    _require(tuple(gamma.shape) == (len(rows), 4, suffix.shape[1], 2) and
             torch.equal(gamma > 0, eligible[:, None].expand_as(gamma)), "Incorrect gate sites")
    changes = {
        "audio": dict(audio=-batch["audio"]+2),
        "vision": dict(vision=-batch["vision"]-1),
        "length": dict(audio_lengths=batch["audio_lengths"] // 2, vision_lengths=batch["vision_lengths"] // 2),
        "quality": dict(quality=1 - batch["quality"]),
        "missing": dict(presence=~batch["presence"]),
        "zero_lengths": dict(audio_lengths=batch["audio_lengths"] * 0, vision_lengths=batch["vision_lengths"] * 0),
    }
    with torch.inference_mode():
        zero = model(batch, gamma_override=0., return_gamma=True)
        _require(torch.count_nonzero(zero["gamma"]) == 0, "gamma=0 failed at one or more sites")
        _endpoint_equal(natural, zero, "T")
        for key, replacement in changes.items():
            other = dict(batch, **replacement)
            observed = model(other, return_gamma=True)
            _endpoint_equal(natural, observed, "T")
            if key in ("missing", "zero_lengths"):
                _require(torch.count_nonzero(observed["gamma"]) == 0, "Missing stream received evidence")
            silent = model(other, gamma_override=0.)
            _endpoint_equal(zero, silent, "G")
        for options in (dict(query_off=True), dict(gamma_override=1.), dict(gamma_override=gamma.flip(0))):
            _endpoint_equal(natural, model(batch, **options), "T")
        # Alter only the suffix embedding IDs and then the learned carrier bank.
        suffix_ids = torch.where(batch["role_m_mask"], 321, batch["input_ids"])
        _endpoint_equal(natural, model(dict(batch, input_ids=suffix_ids)), "T")
        carriers = model.carriers.clone()
        try:
            model.carriers.mul_(-2)
            _endpoint_equal(natural, model(batch), "T")
        finally:
            model.carriers.copy_(carriers)
        padding = {}
        for i, row in enumerate(rows):
            single = model(_on_device(collate([row]), device))
            for role in ("T", "G"):
                difference = (natural[role]["score"][i] - single[role]["score"][0]).abs().item()
                padding[role] = max(padding.get(role, 0.), difference)
                tol = .005 if bb == "qwen18" else .02
                _require(difference <= tol, f"{bb} {role} singleton versus batch error {difference}")
    return {"decoder_calls": counts, "total_decoder_calls": sum(counts), "singleton_score_max_abs": padding,
            "t_exact": [*changes, "query_off", "gate_one", "gate_shuffle", "suffix_ids", "carriers", "gate_zero"],
            "raw_g_zero_gate_exact": list(changes), "gamma_shape": list(gamma.shape)}


def _step_checks(model, ds, batch):
    from .training import _restore, _weights, make_optimizers, step_window

    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    initial = _weights(model)
    main = {name for group, items in model.named_parameter_partitions().items()
            if group != "aux" for name, _ in items}
    device = next(iter(params.values())).device
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    def run(checkpointing, histogram, aux=True):
        _restore(model, initial)
        torch.set_rng_state(cpu_rng)
        if gpu_rng is not None:
            torch.cuda.set_rng_state(gpu_rng, device)
        model.checkpointing = checkpointing
        optimizers, schedulers = make_optimizers(model, horizon=2)
        grads = {}
        def capture(name):
            def record(grad):
                _require(name not in grads, f"Unexpected repeated backward for {name}")
                grads[name] = grad.detach().to("cpu", copy=True)
            return record
        with ExitStack() as stack:
            for name, param in params.items():
                stack.callback(param.register_hook(capture(name)).remove)
            losses = step_window(model, [batch], ds, optimizers, schedulers, private_histogram=histogram, aux_enabled=aux)
        _require(all(torch.isfinite(grad).all() for grad in grads.values()), "Nonfinite pre-clipping gradient")
        return grads, _weights(model), losses

    grads, weights, losses = run(True, True)
    # Both upper role branches, lower LoRA, evidence modules, carriers and endpoint heads
    # must each have a path to the training objective for a present two-stream example.
    _require(grads.keys() == params.keys(), f"Disconnected parameter(s): {sorted(params.keys() - grads.keys())}")
    for group, items in model.named_parameter_partitions().items():
        _require(any(grads[name].abs().max() > 0 for name, _ in items), f"Disconnected {group} partition")
    for name, mod in model.named_modules():
        if isinstance(mod, LowRank):
            _require(grads[name + ".up.weight"].abs().max() > 0, f"Disconnected Q/V adapter {name}")
    replay, replay_weights, other_losses = run(False, True)
    _require(grads.keys() == replay.keys(), "Checkpoint activation changed gradient reachability")
    max_abs = 0.
    for name, a in grads.items():
        b = replay[name]
        error = (a-b).abs().max().item()
        max_abs = max(max_abs, error)
        _require(torch.allclose(a, b, rtol=.005, atol=3e-5), f"Checkpoint gradient drift {name}: {error}")
    _require(all(np.isclose(v, other_losses[k], atol=3e-5, rtol=.005) for k, v in losses.items()),
             "Checkpoint training loss drift")
    result = {"checkpoint_gradients": len(grads), "checkpoint_max_abs": max_abs, "training_losses": losses}
    del replay, replay_weights
    if DATASETS[ds]["profile"] == "mosi":
        off_grad, off_weights, _ = run(True, False)
        signed = {n for n in params if n.startswith("signed_heads.")}
        for name in main | signed:
            _require(torch.equal(grads[name], off_grad[name]), f"Auxiliary histogram changed main gradient {name}")
            _require(torch.equal(weights[name], off_weights[name]), f"Auxiliary histogram changed AdamW update {name}")
        private = [n for n in params if n.startswith("private_histograms.")]
        _require(any(not torch.equal(initial[n], weights[n]) for n in private), "Private heads did not train")
        _require(all(n not in off_grad and torch.equal(initial[n], off_weights[n]) for n in private),
                 "Disabled private histogram received updates")
        _require(any(not torch.equal(initial[n], weights[n]) for n in main), "Main optimizer made no update")
        result["private_histogram_exact_main_gradients_and_updates"] = len(main)
        result["private_histogram_exact_signed_gradients_and_updates"] = len(signed)
        del off_grad, off_weights
        main_grads, main_weights, _ = run(True, False, aux=False)
        _require(main_grads.keys() == main, "Private gradient remained with all auxiliary losses disabled")
        for name in main:
            _require(torch.equal(grads[name], main_grads[name]) and torch.equal(weights[name], main_weights[name]),
                     f"Auxiliary losses changed main optimization at {name}")
        _require(all(torch.equal(main_weights[n], initial[n]) for n in signed | set(private)),
                 "Disabled auxiliary optimizers changed private weights")
        result["all_aux_exact_main_gradients_and_updates"] = len(main)
    return result


def gpu_checks(bb, variant, ds):
    """Exercise the registered native checkpoint on synthetic inputs in its worker environment."""
    if not torch.cuda.is_available():
        raise RuntimeError("Native GPU preflight requires an allocated GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native GPU preflight requires BF16")
    torch.manual_seed(756)
    model = build_model(bb, variant, ds, device)
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, LowRank):
                # Make both projections sensitive to a wrong role during replay.
                nn.init.normal_(mod.up.weight, std=.001)
        for stream in model.evidence:
            if stream.slopes is not None:
                stream.slopes.copy_(torch.tensor([.13, -.22, .37, .61], device=device))
    collate = data.make_collator(load_tokenizer(bb), bb, DATASETS[ds]["profile"])
    rows = _rows(ds)
    forward = _check_forward(model, bb, rows, collate, device)
    step = _step_checks(model, ds, collate(rows[:1]))
    return {"backbone": bb, "variant": variant, "dataset": ds, "gpu": torch.cuda.get_device_name(device),
            "forward": forward, "step": step, "passed": True}
