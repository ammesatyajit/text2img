from text2img.Utils import *

import torch
from torch import nn
import torch.nn.functional as F
import math
import numpy as np
from tqdm import tqdm

class Attn(nn.Module):
    def __init__(self, hid_dim, num_heads, block_len, attn_type='1d'):
        super().__init__()
        self.kd = hid_dim
        self.vd = hid_dim
        self.hid_dim = hid_dim
        self.num_heads = num_heads
        self.block_len = block_len
        self.attn_type = attn_type
        self.q_dense = nn.Linear(self.hid_dim, self.kd, bias=False)
        self.k_dense = nn.Linear(self.hid_dim, self.kd, bias=False)
        self.v_dense = nn.Linear(self.hid_dim, self.vd, bias=False)
        self.output_dense = nn.Linear(self.vd, self.hid_dim, bias=False)

    def forward(self, trg):
        q = self.q_dense(trg)
        k = self.k_dense(trg)
        v = self.v_dense(trg)

        # Split to shape [batch_size, num_heads, len, depth / num_heads]
        q = q.view(q.shape[:-1] + (self.num_heads, self.kd // self.num_heads)).permute([0, 2, 1, 3])
        k = k.view(k.shape[:-1] + (self.num_heads, self.kd // self.num_heads)).permute([0, 2, 1, 3])
        v = v.view(v.shape[:-1] + (self.num_heads, self.vd // self.num_heads)).permute([0, 2, 1, 3])
        q *= (self.kd // self.num_heads) ** (-0.5)

        i = 1
        j = i

        if self.attn_type == "1d":
            px_count = trg.shape[1]
            blen = self.block_len
            pad = (0, 0, 0, (-px_count) % self.block_len) # Append to multiple of block length
            q = F.pad(q, pad)
            k = F.pad(k, pad)
            v = F.pad(v, pad)

            bias = -1e9 * torch.triu(torch.ones(blen, blen), i).to(trg.device)
            first_output, attn_first = dot_product_attention(
                q[:,:,:blen,:], k[:,:,:blen,:], v[:,:,:blen,:], bias=bias)

            if q.shape[2] > blen:
                q = q.view(q.shape[0], q.shape[1], -1, blen, q.shape[3])
                k = k.view(k.shape[0], k.shape[1], -1, blen, k.shape[3])
                v = v.view(v.shape[0], v.shape[1], -1, blen, v.shape[3])
                local_k = torch.cat([k[:,:,:-1], k[:,:,1:]], 3) # [batch, nheads, (nblocks - 1), blen * 2, depth]
                local_v = torch.cat([v[:,:,:-1], v[:,:,1:]], 3)
                tail_q = q[:,:,1:]
                bias = -1e9 * torch.triu(torch.ones(blen, 2 * blen), blen + j).to(trg.device)
                tail_output, attn_tail = dot_product_attention(tail_q, local_k, local_v, bias=bias)
                tail_output = tail_output.view(tail_output.shape[0], tail_output.shape[1], -1, tail_output.shape[4])
                result = torch.cat([first_output, tail_output], 2)
                result = result[:,:,:trg.shape[1],:]
            else:
                result = first_output[:,:,:trg.shape[1],:]

            result = result.permute([0, 2, 1, 3]).contiguous()
            result = result.view(result.shape[0:2] + (-1,))
            result = self.output_dense(result)
            return result


class DecoderLayer(nn.Module):
    """Implements a single layer of an unconditional ImageTransformer"""
    def __init__(self, hid_dim, num_heads, query_block_len, pf_dim):
        super().__init__()
        self.attn = Attn(hid_dim, num_heads, query_block_len)
        self.dropout = nn.Dropout(0.1)
        self.layernorm_attn = nn.LayerNorm(hid_dim)
        self.layernorm_ffn = nn.LayerNorm(hid_dim)
        self.ffn = nn.Sequential(nn.Linear(hid_dim, pf_dim, bias=True),
                                 nn.ReLU(),
                                 nn.Linear(pf_dim, hid_dim, bias=True))

    def forward(self, X):
        y = self.attn(X)
        X = self.layernorm_attn(self.dropout(y) + X)
        y = self.ffn(X)
        X = self.layernorm_ffn(self.dropout(y) + X)
        return X


class ImageTransformerUnc(nn.Module):
    def __init__(self, hid_dim, query_block_len=128, out_dim=256, num_layers=4):
        super().__init__()
        heads = hid_dim // 64
        pf_dim = hid_dim * 2
        self.out_dim = out_dim
        self.hid_dim = hid_dim
        self.layers = nn.ModuleList([DecoderLayer(hid_dim, heads, query_block_len, pf_dim) for _ in range(num_layers)])
        self.input_dropout = nn.Dropout(0.1)
        self.embeds = nn.Embedding(out_dim * 3, hid_dim)
        self.output_dense = nn.Linear(hid_dim, out_dim, bias=True)

    def forward(self, X, sampling=False):
        # Reshape inputs
        if sampling:
            curr_infer_length = X.shape[1]
            row_size = 32 * 3
            nrows = curr_infer_length // row_size + 1
            X = F.pad(X, (0, nrows * row_size - curr_infer_length))
            X = X.view(X.shape[0], -1, row_size)
        else:
            X = X.permute([0, 2, 3, 1]).contiguous()
            X = X.view(X.shape[0], X.shape[1], X.shape[2] * X.shape[3]) # Flatten channels into width

        # Inputs -> embeddings
        # Convert to indexes, and use separate embeddings for different channels
        channel_addition = (torch.tensor([0, 1, 2]) * self.out_dim).to(X.device).repeat(X.shape[2] // 3).view(1, 1, -1)
        X += channel_addition
        X = self.embeds(X) * (self.hid_dim ** 0.5)
        X = self.shift_and_pad_(X)
        X = self.add_timing_signal(X)
        shape = X.shape
        X = X.view(shape[0], -1, shape[3])

        X = self.input_dropout(X)
        for layer in self.layers:
            X = layer(X)
        X = self.output_dense(X).view(shape[:3] + (-1,))

        if not sampling: # Unpack the channels
            X = X.view(X.shape[0], X.shape[1], X.shape[2] // 3, 3, X.shape[3])
            X = X.permute([0, 3, 1, 2, 4])

        return X

    def sample_from_cat(self, logits, argmax=False):
        if argmax:
            sel = torch.argmax(logits, -1, keepdim=False)
        else:
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) * (1. - 2 * 1e-5) + 1e-5))
            vec = logits.float() + gumbel_noise
            sel = torch.argmax(vec, -1, keepdim=False).long()
        return sel, vec

    def sample(self, n, device, argmax=False):
        total_len = (32 ** 2)
        total_len *= 3
        samples = torch.zeros((n, 3)).to(device).long()
        no_arg = None
        for curr_infer_length in tqdm(range(total_len)):
            outputs = self.forward(samples, sampling=True)
            outputs = outputs.view(n, -1, outputs.shape[-1])[:,curr_infer_length:curr_infer_length+1,:]
            x, vec = self.sample_from_cat(outputs, argmax=argmax)
            if curr_infer_length == 0:
                samples = x
                no_arg = vec
            else:
                samples = torch.cat([samples, x], 1)
                no_arg = torch.cat([no_arg, vec], 1)
        samples = samples.view(n, 32, 32, 3)
        samples = samples.permute(0, 3, 1, 2)
        return samples.float() / 255., no_arg

    def shift_and_pad_(self, X):
        # Shift inputs over by 1 and pad
        shape = X.shape
        X = X.view(shape[0], shape[1] * shape[2], shape[3])
        X = X[:,:-1,:]
        X = F.pad(X, (0, 0, 1, 0)) # Pad second to last dimension
        X = X.view(shape)
        return X

    def add_timing_signal(self, trg, min_timescale=1.0, max_timescale=1.0e4):
        num_dims = len(trg.shape) - 2 # 2 corresponds to batch and hidden_size dimensions
        num_timescales = self.hid_dim // (num_dims * 2)
        log_timescale_increment = np.log(max_timescale / min_timescale) / (num_timescales - 1)
        inv_timescales = min_timescale * torch.exp((torch.arange(num_timescales).float() * -log_timescale_increment))
        inv_timescales = inv_timescales.to(trg.device)
        total_signal = torch.zeros_like(trg) # Only for debugging purposes
        for dim in range(num_dims):
            length = trg.shape[dim + 1] # add 1 to exclude batch dim
            position = torch.arange(length).float().to(trg.device)
            scaled_time = position.view(-1, 1) * inv_timescales.view(1, -1)
            signal = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], 1)
            prepad = dim * 2 * num_timescales
            postpad = self.hid_dim - (dim + 1) * 2 * num_timescales
            signal = F.pad(signal, (prepad, postpad))
            for _ in range(1 + dim):
                signal = signal.unsqueeze(0)
            for _ in range(num_dims - 1 - dim):
                signal = signal.unsqueeze(-2)
            trg += signal
            total_signal += signal
        return trg
