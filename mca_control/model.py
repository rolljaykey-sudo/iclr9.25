"""Two direct TAV cues. V3 owns all learned modules and the shared attention backend."""
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

from comor_v2.stage3_v3 import model as base, ROLES
from comor_v2.stage3_v3.model import (BACKBONE, MODALITIES, START, TEXT_PROMPTS,
                                      collate_batch, effective_presence)


def make_mca_collator(tokenizer, profile):
    profile = {"mosei": "mosi", "simsv2": "sims"}.get(profile, profile)
    prompt = list(tokenizer.encode(TEXT_PROMPTS[profile], add_special_tokens=False))
    if len(prompt) < 2:
        raise ValueError("The text prompt must contain at least two tokens")
    beginning = getattr(tokenizer, "eos_token_id", None)
    if beginning is None:
        beginning = START[BACKBONE]

    def collate(rows):
        batch = collate_batch(rows)
        words = tokenizer(batch["raw_text"], add_special_tokens=False, truncation=True,
                          max_length=128)["input_ids"]
        n = torch.tensor([len(w) for w in words], dtype=torch.long)
        clean = [[beginning] + w + prompt for w in words]
        c = max(map(len, clean))
        ids = [prefix + [beginning] * (c - len(prefix) + 15) for prefix in clean]
        batch.update(input_ids=torch.tensor(ids), n_words=n, n_replay=torch.zeros_like(n),
                     t_idx=n + len(prompt), clean_width=c)
        return batch
    return collate


def build_mca_geometry(batch, present):
    """Use V3's zero-width replay span with the entire clean prefix as TAV context."""
    if batch["input_ids"].shape[1] != batch["clean_width"] + 15:
        raise ValueError("MCA_Direct expects exactly 15 multimodal positions")
    # V3's suffix reads 1..(n_words - n_replay) and places its cues at n_words + (9,10).
    # Only for geometry, use t_idx as that endpoint, including the clean prompt.
    # Thus max RoPE ID <= (c - 1) + 10 < c + 15. Keep actual word counts for reporting.
    t = batch["t_idx"]
    return base.build_geometry(dict(batch, n_words=t, n_replay=torch.zeros_like(t)), present)


class MCADirect(base.OnePassModelV3):
    """Identical V3 forward except for geometry and the absence of replay embeddings."""
    def forward(self, batch, ssd_actions=None):
        present = effective_presence(batch, ssd_actions)
        allowed, positions = build_mca_geometry(batch, present)
        c = batch["clean_width"]
        embedded = self.backend.embed(batch["input_ids"])
        slots, banks = [], []
        for j, name in enumerate(MODALITIES):
            lengths = batch[name + "_lengths"].to(present.device).masked_fill(~present[:, j], 0)
            sensor = self.encoders[j](batch[name], lengths)
            slots.append(sensor)
            banks.append(self.bank[j](sensor) * self.embedding_rms)
        # Unused bank slots are exactly zero. Masked cue states have
        # self-only rows and cannot be read by an active token.
        b = len(embedded)
        cues = self.cues.to(embedded.dtype).expand(b, -1, -1, -1)
        x = torch.cat((embedded[:, :c+1], *(bank.to(embedded.dtype) for bank in banks),
                       cues[:, :2].reshape(b, 4, -1), cues[:, 2]), dim=1)
        for i, layer in enumerate(self.layers):
            if self.refresh_at <= i < self.refresh_at + len(self.refresh):
                x = self._readout_refresh(x, c, slots, present, self.refresh[i-self.refresh_at])
            block = partial(self._block, layer, allowed, positions, c)
            if self.training and self.checkpointing and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        row = torch.arange(b, device=x.device)
        terminals = (x[row, batch["t_idx"]], x[:, c+10], x[:, c+12], x[:, -1])
        result = {role: self.outputs[role](self.backend.norm(state)) for role, state in zip(ROLES, terminals)}
        a, v = present.unbind(-1)
        for name in result["T"]:
            text = result["T"][name].detach()
            audio, video = (result[role][name] for role in ("TA", "TV"))
            full = result["TAV"][name]
            ma, mv = (mask[:, None] if text.ndim == 2 else mask for mask in (a, v))
            result["TA"][name] = torch.where(ma, audio, text)
            result["TV"][name] = torch.where(mv, video, text)
            result["TAV"][name] = torch.where(ma, torch.where(mv, full, audio), torch.where(mv, video, text))
        result["presence"] = present
        return result


def build_mca_model(ds, device):
    device = torch.device(device)
    return MCADirect(base.load_backend(BACKBONE, device), ds).to(device)
