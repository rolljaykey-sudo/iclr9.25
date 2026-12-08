"""Mid-stack (layers 14..17) suffix A/V injection subclass of Stage3Model.

Changes exactly one architectural variable relative to Stage 3A `qwen25_7b/Shared`:
the four A/V suffix injections move from blocks 24..27 to blocks 14..17, giving
multimodal readout G 14 transformer blocks (14..27) of fusion depth while keeping
text readout T strictly causally invariant to A/V and total decoder calls = 28.
"""
from __future__ import annotations

import torch

from ..stage3.backends import load_backend
from ..stage3.model import MODALITIES, Stage3Model, rms


class MidStackStage3Model(Stage3Model):
    def __init__(self, backend, dataset, *, inject_at=14, variant="Shared", split_from=None):
        if split_from is not None:
            # Build with custom split_from so all layers >= split_from get role-specific rank-8 Q/V LoRA.
            torch.nn.Module.__init__(self)
            from ..stage3.model import Evidence, FRAME_WIDTHS, OutputHead
            import torch.nn as nn
            self.variant, self.dataset = variant, dataset
            self.backend = backend
            self.checkpointing = True
            self.split_at = int(split_from)
            if not (1 <= inject_at <= len(self.layers) - 4) or not (1 <= self.split_at <= len(self.layers) - 4):
                raise ValueError("Invalid inject_at or split_from")
            for i, layer in enumerate(self.layers):
                upper = i >= self.split_at
                backend.add_adapter(layer, 8, upper and variant != "Shared")
            width = backend.width
            self.carriers = nn.Parameter(torch.empty(2, 4, width))
            nn.init.normal_(self.carriers, std=0.02)
            self.evidence = nn.ModuleList(Evidence(d, width, variant == "Full") for d in FRAME_WIDTHS[dataset])
            chinese = dataset in ("sims", "simsv2")
            self.outputs = nn.ModuleDict({role: OutputHead(width, chinese) for role in ("T", "G")})
            with torch.random.fork_rng(devices=[]):
                self.signed_heads = nn.ModuleList(nn.Linear(d, 1) for d in (width, 128, 128))
                self.private_histograms = nn.ModuleDict()
                if not chinese:
                    for role in ("T", "G"):
                        from ..stage3.model import head_trunk
                        self.private_histograms[role] = nn.Sequential(head_trunk(width, 0), nn.Linear(128, 31))
            self.inject_at = int(inject_at)
            return
        super().__init__(backend, variant, dataset)
        if not (1 <= inject_at <= len(self.layers) - 4):
            raise ValueError(f"Invalid inject_at={inject_at} for {len(self.layers)}-layer decoder")
        self.inject_at = int(inject_at)

    def forward(self, batch, *, gamma_override=None, return_gamma=False, query_off=False):
        real = batch["attention_mask"].bool()
        text, multimodal = batch["role_t_mask"].bool() & real, batch["role_m_mask"].bool() & real
        ids = batch["input_ids"]
        x = self.backend.embed(ids)
        n, _, hidden = x.shape
        slots = batch["slot_indices"].long()
        slot_pos = slots.reshape(n, 8, 1).expand(-1, -1, hidden)
        x = x.scatter(1, slot_pos, self.carriers.reshape(1, 8, hidden).expand(n, -1, -1).to(x.dtype))
        context = self.backend.prepare(real, x.dtype)

        for i in range(self.inject_at):
            x = self._run(self.layers[i], context, x, text, multimodal)

        row = torch.arange(n, device=x.device)
        t_idx, m_idx = batch["t_idx"].long(), batch["m_idx"].long()
        u = rms(x[row, t_idx])
        present = batch["presence"].bool()
        quality = batch["quality"].float()
        evidence, signs, avail = [], [], []
        signs.append(self.signed_heads[0](u.detach()).squeeze(-1).tanh())
        for j, (name, module) in enumerate(zip(MODALITIES, self.evidence)):
            lengths = batch[name + "_lengths"]
            ok = present[:, j] & (lengths.to(x.device) > 0)
            effective = torch.where(ok, lengths.to(x.device), 0)
            keys, values, mean = module.prepare(batch[name], effective, u, query_off)
            evidence.append((keys, values))
            signs.append(self.signed_heads[j + 1](mean.detach()).squeeze(-1).tanh() * ok)
            avail.append(ok)
        signed = torch.stack(signs, dim=1)
        detached = signed.detach()

        suffix_len = int((m_idx[0] - t_idx[0]).item())
        suffix = t_idx[:, None] + 1 + torch.arange(suffix_len, device=x.device)[None, :]
        suffix_pos = suffix.unsqueeze(-1).expand(-1, -1, hidden)
        own = suffix[:, None, :, None] == slots[:, :, None, :]
        prompt = batch["prompt_m_mask"].bool().gather(1, suffix)
        override = None
        if gamma_override is not None:
            override = torch.as_tensor(gamma_override, dtype=torch.float32, device=x.device)
            if override.ndim and override.shape != (n, 4, suffix_len, 2):
                raise ValueError("Gamma override must be scalar or [batch,4,M suffix,2]")

        gamma = []
        for k in range(4):
            current = x.gather(1, suffix_pos)
            updates, gates = [], []
            for j, module in enumerate(self.evidence):
                forced = override[:, k, :, j] if override is not None and override.ndim else override
                delta, gate = module.inject(
                    current, evidence[j], own[:, j], prompt, avail[j],
                    quality[:, j], (detached[:, 0], detached[:, j + 1]), k, forced,
                )
                updates.append(delta)
                if return_gamma:
                    gates.append(gate)
            residual = updates[0] + updates[1]
            x = x.scatter(1, suffix_pos, (current.float() + residual).to(x.dtype))
            if return_gamma:
                gamma.append(torch.stack(gates, dim=-1))
            x = self._run(self.layers[self.inject_at + k], context, x, text, multimodal)

        for i in range(self.inject_at + 4, len(self.layers)):
            x = self._run(self.layers[i], context, x, text, multimodal)

        result = {"signed": signed}
        for role, pos in (("T", t_idx), ("G", m_idx)):
            state = self.backend.norm(x[row, pos])
            private = self.private_histograms[role] if role in self.private_histograms else None
            result[role] = self.outputs[role](state, private)
        if return_gamma:
            result["gamma"] = torch.stack(gamma, dim=1)
        return result


def build_mid_model(backbone, dataset, device, *, inject_at=14, variant="Shared", split_from=None):
    device = torch.device(device)
    backend = load_backend(backbone, device)
    return MidStackStage3Model(backend, dataset, inject_at=inject_at, variant=variant, split_from=split_from).to(device)
