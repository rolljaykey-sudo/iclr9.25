"""A causal prefix text readout and a suffix multimodal readout share one Qwen forward."""
import copy

import torch
from torch import nn

from ..model import build_4d_causal_mask, compact_left_padding
from ..stage15_model import Stage15Model
from ..trainer import seed_all

TEXT_PROMPTS = {"mosi":"Please predict the sentiment intensity of the above text in the range "
                       "[-3.0, +3.0]. Assistant: The sentiment is",
                "sims":"请对上述文本的情感强度进行预测，范围在[-1.0, 1.0]之间。响应: 情感为"}


class DualReadoutModel(Stage15Model):
    def __init__(self, backbone, audio_dim, vision_dim, *, text_prompt_ids, backbone_mode="lora_full",
                 head="scalar", aux=0., checkpointing=True, fp32_qk=True):
        if aux not in (0.,.2):
            raise ValueError("Choose V auxiliary weight 0 or .2")
        super().__init__(backbone,audio_dim,vision_dim,variant="G",backbone_mode=backbone_mode,
                         head=head,checkpointing=checkpointing,fp32_qk=fp32_qk)
        self.aux = float(aux)
        device = self.backbone.get_input_embeddings().weight.device
        text_prompt_ids = torch.as_tensor(text_prompt_ids,dtype=torch.long,device=device)
        if text_prompt_ids.ndim!=1 or not len(text_prompt_ids):
            raise ValueError("Text prompt must contain a terminal readout token")
        self.register_buffer("text_prompt_ids",text_prompt_ids,persistent=False)
        self.text_readout = copy.deepcopy(self.readout)
        hidden = self.backbone.get_input_embeddings().weight.shape[1]
        # The Stage 1.5 pair of temporal encoders each ends in a 128-to-Qwen projection.
        projections = [(name,m) for name,m in self.named_modules() if isinstance(m,nn.Linear)
                       and not name.startswith(("backbone.","readout.","text_readout."))
                       and m.in_features==128 and m.out_features==hidden]
        if len(projections)!=2:
            raise ValueError(f"Expected exactly two temporal slot projections, found {[n for n,_ in projections]}")
        self.projection_names = [n for n,_ in projections]
        self.vision_aux = nn.Linear(128,1).to(device) if self.aux else None

    def _observed_slots(self,batch):
        if self.vision_aux is None:
            return self._evidence(batch),None
        seen = []
        hooks = [self.get_submodule(name).register_forward_pre_hook(lambda module,args: seen.append(args[0]))
                 for name in self.projection_names]
        try:
            evidence = self._evidence(batch)
        finally:
            for handle in hooks:
                handle.remove()
        # _evidence executes encoders in the fixed A, V order of the natural gate and prefix.
        if len(seen)!=2 or seen[1].shape!=(len(batch["presence"]),4,128):
            raise ValueError("Expected four actual preprojection visual embeddings per example")
        with torch.autocast(device_type=evidence.device.type,enabled=False):
            v = self.vision_aux(seen[1].mean(1).float()).squeeze(-1)
        return evidence,v

    def audit_groups(self):
        groups = {"readout_t":list(self.text_readout.parameters()),
                  "readout_m":list(self.readout.parameters()),"null":[self.null_anchors]}
        # Projections are checked separately so a working audio route cannot hide inert visual slots.
        for i,name in enumerate(self.projection_names):
            groups[f"av_slot_projection_{i}"] = list(self.get_submodule(name).parameters())
        globals_ = [p for name,p in self.named_parameters(recurse=False) if p.requires_grad
                    and p is not self.null_anchors and p.numel()==2]
        groups["global_gate"] = globals_
        lora_b = [p for n,p in self.named_parameters() if n.endswith(".lora_B") and p.requires_grad]
        if lora_b:
            groups["lora_B"] = lora_b
        if self.vision_aux is not None:
            groups["vision_aux"] = list(self.vision_aux.parameters())
        return groups


    def _read(self,head,hidden):
        value = head(hidden.float())
        if self.head=="scalar":
            return {"z_hat":value[:,0],"polarity":value[:,1]}
        return value

    def forward(self,batch,gate_override=None):
        available = self._presence(batch,None)
        logits = self._gate_logits(batch,available)
        gates = logits.sigmoid()
        if gate_override is not None:
            action = torch.as_tensor(gate_override,dtype=gates.dtype,device=gates.device)
            action = torch.broadcast_to(action,gates.shape)
            if torch.any((action < 0) | (action > 1)):
                raise ValueError("Gate intervention must be in [0,1] or NaN")
            gates = torch.where(torch.isnan(action),gates,action)
        gates = gates * available
        evidence,vision_z = self._observed_slots(batch)
        tokens = self.backbone.get_input_embeddings()
        text = tokens(batch["token_ids"])
        b = text.size(0)
        pieces,masks = [],[]
        def fixed(ids):
            ids = torch.as_tensor(ids,device=text.device,dtype=torch.long).reshape(-1)
            if not ids.numel():
                raise ValueError("Empty fixed prompt")
            pieces.append(tokens(ids).unsqueeze(0).expand(b,-1,-1))
            masks.append(torch.ones((b,len(ids)),dtype=torch.bool,device=text.device))
        fixed(batch["bos_id"])
        pieces.append(text)
        masks.append(batch["token_mask"].bool())
        fixed(self.text_prompt_ids)
        text_ordinal = batch["token_mask"].sum(1) + self.text_prompt_ids.numel()
        fixed(batch["wrapper_before_ids"])
        pieces.append(self._interpolate(evidence,gates).flatten(1,2).to(text.dtype))
        masks.append(available.repeat_interleave(4,dim=1))
        fixed(batch["wrapper_after_ids"])
        fixed(batch["prompt_ids"])
        stream, mask, positions = compact_left_padding(torch.cat(pieces,1),torch.cat(masks,1))
        t_index = (~mask.bool()).sum(1)+text_ordinal.long()
        hidden = self.backbone(inputs_embeds=stream,position_ids=positions,
                               attention_mask=build_4d_causal_mask(mask,stream.dtype),
                               return_dict=True,use_cache=False).last_hidden_state
        with torch.autocast(device_type=text.device.type,enabled=False):
            t = self._read(self.text_readout,hidden[torch.arange(b,device=text.device),t_index])
            m = self._read(self.readout,hidden[:,-1])
        return dict(t=t,m=m,gates=gates,gate_logits=logits,vision_z=vision_z)


def make_model(ctx,recipe,seed,aux):
    from transformers import AutoTokenizer,Qwen2Model
    seed_all(seed)
    tok = AutoTokenizer.from_pretrained(ctx.backbone,local_files_only=True,use_fast=True)
    ids = tok.encode(TEXT_PROMPTS[ctx.dataset],add_special_tokens=False)
    backbone = Qwen2Model.from_pretrained(ctx.backbone,torch_dtype=torch.bfloat16,
                                          local_files_only=True,attn_implementation="eager").to(ctx.device)
    return DualReadoutModel(backbone,ctx.spec.audio_dim,ctx.spec.vision_dim,text_prompt_ids=ids,
                            backbone_mode=recipe["mode"],head=recipe["head"],aux=aux,
                            checkpointing=True,fp32_qk=True)
