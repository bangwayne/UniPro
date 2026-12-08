from typing import Optional
import torch
from torch import nn, Tensor
from torch.nn import functional as F

def deepcopy_tensor_list(tensor_list):
    return [tensor.clone() for tensor in tensor_list]

class SelfAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dropout=0.0,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt,
                     tgt_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)

        return tgt

    def forward_pre(self, tgt,
                    tgt_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)

        return tgt

    def forward(self, tgt,
                tgt_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, tgt_mask,
                                    tgt_key_padding_mask, query_pos)
        return self.forward_post(tgt, tgt_mask,
                                 tgt_key_padding_mask, query_pos)


class CrossAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dropout=0.0,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     memory_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)

        return tgt

    def forward_pre(self, tgt, memory,
                    memory_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout(tgt2)

        return tgt

    def forward(self, tgt, memory,
                memory_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, memory_mask,
                                    memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, memory_mask,
                                 memory_key_padding_mask, pos, query_pos)


class MoE_FFNLayer(nn.Module):
    def __init__(self, d_model, dim_feedforward=2048, dropout=0.0,
                 activation="relu", normalize_before=False, num_experts=4):
        super().__init__()
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward
        self.normalize_before = normalize_before
        self.num_experts = num_experts

        self.experts = nn.ModuleList()
        for _ in range(self.num_experts):
            activation_module: nn.Module
            if activation == "relu":
                activation_module = nn.ReLU()
            elif activation == "gelu":
                activation_module = nn.GELU()
            else:
                raise ValueError(f"Unsupported activation type '{activation}' for MoE expert. Supported: 'relu', 'gelu'.")
            
            self.experts.append(
                nn.Sequential(
                    nn.Linear(d_model, dim_feedforward),
                    activation_module,
                    nn.Dropout(dropout),
                    nn.Linear(dim_feedforward, d_model)
                )
            )

        self.gating_network = nn.Linear(d_model, self.num_experts)

        self.dropout_module = nn.Dropout(dropout)
        self.norm_module = nn.LayerNorm(d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for expert_module in self.experts:
            for p in expert_module.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def forward_post(self, tgt):
        seq_len, batch_size, d_model = tgt.shape
        tgt_flat = tgt.reshape(-1, d_model)

        gate_logits = self.gating_network(tgt_flat)
        gate_weights = F.softmax(gate_logits, dim=-1)

        expert_outputs_collected = []
        for expert_idx in range(self.num_experts):
            expert_outputs_collected.append(self.experts[expert_idx](tgt_flat))
        
        expert_outputs_tensor = torch.stack(expert_outputs_collected, dim=1)
        
        mo_output_flat = torch.sum(gate_weights.unsqueeze(2) * expert_outputs_tensor, dim=1)

        tgt2 = mo_output_flat.view(seq_len, batch_size, d_model)
        
        tgt = tgt + self.dropout_module(tgt2)
        tgt = self.norm_module(tgt)
        return tgt

    def forward_pre(self, tgt):
        tgt_norm = self.norm_module(tgt)
        
        seq_len, batch_size, d_model = tgt_norm.shape
        tgt_flat = tgt_norm.reshape(-1, d_model)

        gate_logits = self.gating_network(tgt_flat)
        gate_weights = F.softmax(gate_logits, dim=-1)

        expert_outputs_collected = []
        for expert_idx in range(self.num_experts):
            expert_outputs_collected.append(self.experts[expert_idx](tgt_flat))
        
        expert_outputs_tensor = torch.stack(expert_outputs_collected, dim=1)
        mo_output_flat = torch.sum(gate_weights.unsqueeze(2) * expert_outputs_tensor, dim=1)
        
        tgt2 = mo_output_flat.view(seq_len, batch_size, d_model)
        
        tgt = tgt + self.dropout_module(tgt2)
        return tgt

    def forward(self, tgt):
        if self.normalize_before:
            return self.forward_pre(tgt)
        return self.forward_post(tgt)


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


class MLP(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor):
        super(UpsampleBlock, self).__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=scale_factor, stride=scale_factor)

    def forward(self, x):
        return self.upsample(x)


class DownsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor):
        super(DownsampleBlock, self).__init__()
        self.downsample = nn.Conv2d(in_channels, out_channels, kernel_size=scale_factor, stride=scale_factor)

    def forward(self, x):
        return self.downsample(x)


def create_block_list(in_channels, out_channels):
    block_list = nn.ModuleList()
    block_list.append(UpsampleBlock(in_channels, out_channels, scale_factor=2))
    block_list.append(UpsampleBlock(out_channels, out_channels, scale_factor=2))
    block_list.append(DownsampleBlock(out_channels, out_channels, scale_factor=4))
    block_list.append(UpsampleBlock(out_channels, out_channels, scale_factor=2))
    block_list.append(UpsampleBlock(out_channels, out_channels, scale_factor=2))
    return block_list
