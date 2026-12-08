"""Stage 1.5: prompt-terminal readout, in-place gate interventions and transfer features."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import CoMoRModel, build_4d_causal_mask, compact_left_padding

PROMPTS = {
    "mosi": ("Please predict the sentiment intensity of the above multimodal content "
             "in the range [-3.0, +3.0]. Assistant: The sentiment is"),
    "sims": "请对上述多模态内容的情感强度进行预测，范围在[-1.0, 1.0]之间。响应: 情感为",
}


class TokenBatch15:
    """Raw-text truncation is independent of prompt/wrapper encoding. READ is the prompt end."""

    def __init__(self, tokenizer, bos_id, splits, dataset, max_tokens):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.bos = int(bos_id)
        self.pad = self.bos if tokenizer.pad_token_id is None else tokenizer.pad_token_id
        special = {"prompt_ids": PROMPTS[dataset], "wrapper_before_ids": "<Multimodal>",
                   "wrapper_after_ids": "</Multimodal>"}
        self.fixed_ids = {}
        for key, string in special.items():
            ids = tokenizer.encode(string, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Tokenizer returned an empty token sequence for {key}")
            self.fixed_ids[key] = torch.tensor(ids, dtype=torch.long)
        texts = sorted({str(t) for split in splits.values() for t in split.raw_text})
        self.tokens = {}
        for i in range(0, len(texts), 256):
            chunk = texts[i:i+256]
            ids = tokenizer(chunk, add_special_tokens=False, truncation=True,
                            max_length=max_tokens)["input_ids"]
            self.tokens.update(zip(chunk, (torch.tensor(v, dtype=torch.long) for v in ids)))

    def __call__(self, rows):
        from .data import collate_batch
        batch = collate_batch(rows)
        texts = [self.tokens[str(t)] for t in batch["raw_text"]]
        ids = nn.utils.rnn.pad_sequence(texts, batch_first=True, padding_value=self.pad)
        lengths = torch.tensor([t.numel() for t in texts])
        batch.update(token_ids=ids, token_mask=torch.arange(ids.size(1))[None, :] < lengths[:, None],
                     bos_id=self.bos, **self.fixed_ids)
        return batch


def _modal_mean(probabilities):
    if probabilities.ndim != 3 or probabilities.shape[1:] != (3, 7):
        raise ValueError("Expected ordered probe probabilities [batch, T/A/V, 7]")
    prob = probabilities.float()
    # Pair opposite anchors first so a symmetric or all-neutral distribution is exactly zero.
    signed_mass = prob[..., 4:] - prob[..., :3].flip([-1])
    return (signed_mass * prob.new_tensor([1., 2., 3.])).sum(-1) / 3


@torch.no_grad()
def fit_feature_stats(probabilities, presence):
    """Fit population moments to train OOF predictions only, excluding missing streams."""
    mu = _modal_mean(probabilities)
    present = presence.to(mu.device).bool()
    if not len(mu) or present.shape != (len(mu), 2):
        raise ValueError("Expected nonempty, aligned OOF predictions and A/V presence")
    present = torch.cat((torch.ones_like(present[:, :1]), present), dim=1)
    count = present.sum(0).clamp_min(1)
    mean = mu.masked_fill(~present, 0).sum(0) / count
    variance = (mu - mean).masked_fill(~present, 0).square().sum(0) / count
    # No training observations for a modality: use mean zero and the same scale floor.
    return mean, variance.sqrt().clamp_min(.15)


def routing_features15(probabilities, quality, presence, mean, scale, pairwise=False):
    """Conflict direction uses absolute sentiment sign; distance uses train OOF scaling."""
    prob = probabilities.float()
    mu = _modal_mean(prob)
    mean = torch.as_tensor(mean, device=mu.device, dtype=mu.dtype)
    scale = torch.as_tensor(scale, device=mu.device, dtype=mu.dtype).clamp_min(.15)
    if mean.shape != (3,) or scale.shape != (3,):
        raise ValueError("Expected OOF feature mean and scale vectors in T/A/V order")
    present = presence.to(mu.device).bool()
    z = ((mu - mean) / scale).clamp(-3, 3)
    delta = ((z[:, 1:] - z[:, :1]) / 2).masked_fill(~present, 0)
    v = torch.tanh(mu / scale)
    opposed = (-v[:, :1] * v[:, 1:]).relu()
    cdf = prob[:, 1:].cumsum(-1)[..., :-1]
    w1_half = (cdf[:, 0] - cdf[:, 1]).abs().mean(-1)
    coalition = (opposed.prod(-1) * (1 - w1_half)).masked_fill(~present.all(-1), 0)
    ambiguity = 2 * torch.minimum(prob[..., :3].sum(-1), prob[..., 4:].sum(-1))
    u = ambiguity[:, 1:].masked_fill(~present, 0)
    q = quality.float().masked_fill(~present, 0)
    features = torch.stack((mu[:, :1].expand_as(delta), delta, delta.flip([1]),
                            coalition[:, None].expand_as(delta), ambiguity[:, :1].expand_as(delta),
                            u, u.flip([1]), q, q.flip([1]), present.float().flip([1])), dim=-1)
    if pairwise:
        features[..., [2, 3, 6, 8, 9]] = 0
    return features


def sample_actions(batch_size, rng):
    """60% natural (NaN), then 10% each 11, 10, 01, 00. RNG is separate from dropout."""
    draw = torch.rand(batch_size, generator=rng)
    cutoffs = torch.tensor([.6, .7, .8, .9])
    index = torch.bucketize(draw, cutoffs, right=True)
    actions = torch.tensor([[float("nan"), float("nan")], [1., 1.], [1., 0.], [0., 1.], [0., 0.]])
    return actions[index]


class _HistogramHead(nn.Module):
    def __init__(self, scalar_head):
        super().__init__()
        self.shared = scalar_head[:-1]
        self.histogram = nn.Linear(128, 31)
        self.polarity = nn.Linear(128, 1)
        self.register_buffer("anchors", torch.arange(-15, 16, dtype=torch.float32) / 15, persistent=False)

    def forward(self, hidden):
        h = self.shared(hidden)
        logits = self.histogram(h)
        return {"z_hat": logits.softmax(-1) @ self.anchors, "hl_logits": logits,
                "polarity": self.polarity(h).squeeze(-1)}


class Stage15Model(CoMoRModel):
    def __init__(self, backbone, audio_dim, vision_dim, variant="G", backbone_mode="lora_full",
                 head="scalar", checkpointing=True, fp32_qk=True):
        if variant not in ("T", "G") or head not in ("scalar", "hl_gauss"):
            raise ValueError("Choose variant T/G and head scalar/hl_gauss")
        if backbone_mode not in ("lora_full", "lora_top8", "frozen"):
            raise ValueError("Unknown Stage 1.5 backbone mode")
        layers = len(backbone.layers)
        selected = list(range(max(0, layers - 8), layers)) if backbone_mode == "lora_top8" else None
        super().__init__(backbone, audio_dim, vision_dim, variant=variant, lora_layers=selected,
                         backbone_mode="frozen" if backbone_mode == "frozen" else "lora",
                         checkpointing=checkpointing, fp32_qk=fp32_qk)
        self.backbone_mode = backbone_mode
        self.head = head
        if head == "hl_gauss":
            device = self.backbone.get_input_embeddings().weight.device
            self.readout = _HistogramHead(self.readout).to(device)

    def _interpolate(self, evidence, gates):
        # This form also returns the exact endpoint floats for a hard 0 or 1.
        gate = gates.float()[:, :, None, None]
        return (1 - gate) * self.null_anchors[None] + gate * evidence.float()

    def _sequence(self, batch, available, gates):
        """Forced-off real modalities keep four attended Null tokens and fixed positions."""
        embed = self.backbone.get_input_embeddings()
        text = embed(batch["token_ids"])
        b = text.shape[0]
        parts, masks = [], []

        def add_fixed(ids):
            ids = torch.as_tensor(ids, device=text.device, dtype=torch.long).reshape(-1)
            if not ids.numel():
                raise ValueError("Fixed prompt components must be nonempty")
            parts.append(embed(ids).unsqueeze(0).expand(b, -1, -1))
            masks.append(torch.ones((b, len(ids)), device=text.device, dtype=torch.bool))

        add_fixed(batch["bos_id"])
        if self.variant != "T":
            add_fixed(batch["wrapper_before_ids"])
            slots = self._interpolate(self._evidence(batch), gates).to(text.dtype)
            parts.append(slots.flatten(1, 2))
            masks.append(available.repeat_interleave(4, dim=1))
            add_fixed(batch["wrapper_after_ids"])
        parts.append(text)
        masks.append(batch["token_mask"].bool())
        add_fixed(batch["prompt_ids"])
        return compact_left_padding(torch.cat(parts, dim=1), torch.cat(masks, dim=1))

    def forward(self, batch, gate_override=None):
        available = self._presence(batch, None)
        logits = self._gate_logits(batch, available)
        gates = logits.sigmoid()
        if gate_override is not None:
            forced = torch.as_tensor(gate_override, dtype=gates.dtype, device=gates.device)
            forced = torch.broadcast_to(forced, gates.shape)
            if torch.any((forced < 0) | (forced > 1)):
                raise ValueError("Gate override values must be in [0,1] or NaN for natural")
            # torch.where preserves the natural logit's gradient exactly on free actions.
            gates = torch.where(torch.isnan(forced), gates, forced)
        gates = gates * available
        embeddings, mask, positions = self._sequence(batch, available, gates)
        out = self.backbone(inputs_embeds=embeddings, position_ids=positions,
                            attention_mask=build_4d_causal_mask(mask, embeddings.dtype),
                            use_cache=False, return_dict=True)
        with torch.autocast(device_type=gates.device.type, enabled=False):
            scores = self.readout(out.last_hidden_state[:, -1].float())
        if self.head == "scalar":
            scores = {"z_hat": scores[:, 0], "polarity": scores[:, 1]}
        return dict(scores, gates=gates, gate_logits=logits)


def histogram_targets(z):
    """Gaussian mass integrated over equal-width bins on the finite target range."""
    anchors = torch.arange(-15, 16, device=z.device, dtype=torch.float32) / 15
    edges = torch.cat((anchors[:1], (anchors[1:] + anchors[:-1]) * .5, anchors[-1:]))
    cdf = .5 * (1. + torch.erf((edges - z.float()[..., None]) / (.05 * math.sqrt(2.))))
    mass = cdf.diff(dim=-1)
    return mass / mass.sum(-1, keepdim=True).clamp_min(torch.finfo(mass.dtype).tiny)


def task_loss15(output, batch, dataset, scale, totals=None):
    y = batch["labels"].reshape(-1).float()
    normalized = y / scale
    z = output["z_hat"].float()
    valid = (y != 0) if dataset == "mosi" else torch.ones_like(y, dtype=torch.bool)
    n, n_sign = totals if totals is not None else (len(y), int(valid.sum()))
    loss = F.smooth_l1_loss(z, normalized, reduction="sum", beta=.1) / n
    sign = (y > 0).float()
    for logit, coeff in ((output["polarity"].float(), .05), (z / .1, .02)):
        bce = F.binary_cross_entropy_with_logits(logit, sign, reduction="none")
        loss = loss + coeff * bce.masked_fill(~valid, 0).sum() / max(n_sign, 1)
    if "hl_logits" in output:
        target = histogram_targets(normalized)
        ce = -(target * output["hl_logits"].float().log_softmax(-1)).sum()
        loss = loss + .20 * ce / n
    return loss
