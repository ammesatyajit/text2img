from text2img.Utils import *

import torch
from torch import nn
import torch.nn.functional as F
import math
import numpy as np
from tqdm import tqdm


class MultiHeadLocalAttn(nn.Module):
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
            display_attention(attn_first)

            if q.shape[2] > blen:
                q = q.view(q.shape[0], q.shape[1], -1, blen, q.shape[3])
                k = k.view(k.shape[0], k.shape[1], -1, blen, k.shape[3])
                v = v.view(v.shape[0], v.shape[1], -1, blen, v.shape[3])
                local_k = torch.cat([k[:,:,:-1], k[:,:,1:]], 3) # [batch, nheads, (nblocks - 1), blen * 2, depth]
                local_v = torch.cat([v[:,:,:-1], v[:,:,1:]], 3)
                tail_q = q[:,:,1:]
                bias = -1e9 * torch.triu(torch.ones(blen, 2 * blen), blen + j).to(trg.device)
                tail_output, attn_tail = dot_product_attention(tail_q, local_k, local_v, bias=bias)
                attn_tail = attn_tail[:, 0]
                display_attention(attn_tail)
                tail_output = tail_output.view(tail_output.shape[0], tail_output.shape[1], -1, tail_output.shape[4])
                result = torch.cat([first_output, tail_output], 2)
                result = result[:,:,:trg.shape[1],:]
            else:
                result = first_output[:,:,:trg.shape[1],:]

        result = result.permute([0, 2, 1, 3]).contiguous()
        result = result.view(result.shape[0:2] + (-1,))
        result = self.output_dense(result)
        return result


class EncDecAttn(nn.Module):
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
        assert self.kd % self.num_heads == 0
        assert self.vd % self.num_heads == 0

    def forward(self, trg, enc_dec, memory_mask):
        # trg = [batch_size, trg_len, hid_dim]
        # enc_dec = [batch_size, src_len, hid_dim]
        # memory mask = [batch_size, src_len]

        memory_mask = memory_mask.int().unsqueeze(1).unsqueeze(1).to(trg.device)

        q = self.q_dense(trg)
        k = self.k_dense(enc_dec)
        v = self.v_dense(enc_dec)

        # Split to shape [batch_size, num_heads, len, depth / num_heads]
        q = q.view(q.shape[:-1] + (self.num_heads, self.kd // self.num_heads)).permute([0, 2, 1, 3])
        k = k.view(k.shape[:-1] + (self.num_heads, self.kd // self.num_heads)).permute([0, 2, 1, 3])
        v = v.view(v.shape[:-1] + (self.num_heads, self.vd // self.num_heads)).permute([0, 2, 1, 3])
        q *= (self.kd // self.num_heads) ** (-0.5)

        if self.attn_type == "1d":
            px_count = trg.shape[1]
            blen = self.block_len
            pad = (0, 0, 0, (-px_count) % self.block_len) # Append to multiple of block length
            q = F.pad(q, pad)
            bias = -1e9 * memory_mask
            first_output, attn_first = dot_product_attention(q[:,:,:blen,:], k, v, bias=bias)

            if q.shape[2] > blen:
                q = q.view(q.shape[0], q.shape[1], -1, blen, q.shape[3])
                k = k.unsqueeze(2).repeat(1, 1, q.shape[2]-1, 1, 1)
                v = v.unsqueeze(2).repeat(1, 1, q.shape[2]-1, 1, 1)
                tail_q = q[:,:,1:]
                bias = bias.unsqueeze(2)
                tail_output, attn_tail = dot_product_attention(tail_q, k, v, bias=bias)
                attn_tail = attn_tail[:, 0]
                tail_output = tail_output.view(tail_output.shape[0], tail_output.shape[1], -1, tail_output.shape[4])
                result = torch.cat([first_output, tail_output], 2)
                result = result[:,:,:trg.shape[1],:]
            else:
                result = first_output[:,:,:trg.shape[1],:]

        result = result.permute([0, 2, 1, 3]).contiguous()
        result = result.view(result.shape[0:2] + (-1,))
        result = self.output_dense(result)
        return result


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=50000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class DecoderLayer(nn.Module):
    def __init__(self, hid_dim, num_heads, query_block_len, pf_dim):
        super().__init__()
        self.local_self_attn = MultiHeadLocalAttn(hid_dim, num_heads, query_block_len)
        self.enc_dec_attn = EncDecAttn(hid_dim, num_heads, query_block_len)
        self.dropout = nn.Dropout()
        self.self_attn_norm = nn.LayerNorm(hid_dim)
        self.encdec_attn_norm = nn.LayerNorm(hid_dim)
        self.feed_forward_norm = nn.LayerNorm(hid_dim)
        self.ffn = nn.Sequential(nn.Linear(hid_dim, pf_dim),
                                 nn.ReLU(),
                                 nn.Linear(pf_dim, hid_dim))

    def forward(self, trg, enc_dec, memory_mask):
        before = trg
        # print('SOS:', trg[0][0][:6].detach(), '\n1st token:', trg[0][1][:6].detach())
        _trg = self.local_self_attn(trg)
        trg = self.self_attn_norm(trg + self.dropout(_trg))
        # print('SOS:', trg[0][0][:6].detach(), '\n1st token:', trg[0][1][:6].detach())

        _trg = self.enc_dec_attn(trg, enc_dec, memory_mask)
        trg = self.encdec_attn_norm(trg + self.dropout(_trg))
        # print('SOS:', trg[0][0][:6].detach(), '\n1st token:', trg[0][1][:6].detach())

        _trg = self.ffn(trg)
        trg = self.feed_forward_norm(trg + self.dropout(_trg))
        # print('SOS:', trg[0][0][:6].detach(), '\n1st token:', trg[0][1][:6].detach(), '\n')

        print(arg_softmax(before).view(96, 32), '\n\n', arg_softmax(trg).view(96, 32))

        return trg


class Decoder(nn.Module):
    def __init__(self, num_layers, hid_dim, num_heads, query_block_len, pf_dim):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(hid_dim, num_heads, query_block_len, pf_dim) for _ in range(num_layers)])

    def forward(self, trg, enc_dec, memory_mask):
        for layer in self.layers:
            trg = layer(trg, enc_dec, memory_mask)

        return trg


class ImageTransformer(nn.Module):
    def __init__(self, device, vocab_size, hid_dim, query_block_len=128, out_dim=256, pad_idx=1, num_layers=6):
        super().__init__()

        self.pad_idx = pad_idx
        self.heads = hid_dim // 64
        self.pf_dim = hid_dim * 2
        self.device = device
        self.out_dim = out_dim
        self.hid_dim = hid_dim
        self.input_dropout = nn.Dropout(0.1)

        self.encoding = nn.Embedding(vocab_size, hid_dim)
        self.decoding = nn.Embedding(out_dim * 3, hid_dim)
        self.pos_encoder = PositionalEncoding(hid_dim)

        self.encoder_layer = nn.TransformerEncoderLayer(hid_dim, self.heads)
        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers)

        self.decoder = Decoder(num_layers, hid_dim, self.heads, query_block_len, self.pf_dim)

        self.fc_out = nn.Linear(hid_dim, out_dim)

    def forward(self, src, trg):
        src, src_mask = self._preprocess_src(src)
        trg = self._preprocess_trg(trg)
        enc_dec = self._encode(src, src_mask)
        out = self._decode(enc_dec, trg, src_mask)
        out = self._postprocess(out)

        return out

    def inference(self, src):
        img_size = 32 * 32 * 3
        samples = torch.tensor([0, 0, 0]).view(1, 3).to(self.device)

        src, src_mask = self._preprocess_src(src)
        enc_dec = self._encode(src, src_mask)

        for curr_infer_length in tqdm(range(img_size)):
            trg = self._preprocess_trg_infer(samples.long())
            out = self._decode(enc_dec, trg, src_mask)
            out = self._postprocess(out, inference=True)

            out = out.view(1, -1, out.shape[-1])[:,curr_infer_length:curr_infer_length+1,:]
            x = torch.argmax(torch.softmax(out, -1), -1, keepdim=False)
            if curr_infer_length == 0:
                samples = x
            else:
                samples = torch.cat([samples, x], 1)
        samples = samples.view(1, 32, 32, 3)
        samples = samples.permute(0, 3, 1, 2)
        return samples

    def _encode(self, src, src_mask):
        enc_dec = self.encoder(src, src_key_padding_mask=src_mask).transpose(0, 1)

        return enc_dec

    def _decode(self, enc_dec, trg, memory_mask):
        out = self.decoder(trg, enc_dec, memory_mask)

        return out

    def _preprocess_src(self, src):
        # SOURCE PREP
        src = src.transpose(0, 1)
        src_mask = self._pad_mask(src)
        src = self.encoding(src)
        src = self.pos_encoder(src)

        return src, src_mask

    def _preprocess_trg(self, trg):
        # TARGET PREP
        trg = trg.permute([0, 2, 3, 1]).contiguous()
        trg = trg.view(trg.shape[0], trg.shape[1], -1)

        channel_add = (torch.tensor([0, 1, 2]) * self.out_dim).to(self.device).repeat(trg.shape[2] // 3).view(1, 1, -1)
        trg += channel_add
        trg = self.decoding(trg) * (self.hid_dim ** 0.5)
        trg = self.shift_and_pad_(trg)
        trg = self.positional_encoding_for_image(trg)
        self.shape = trg.shape
        trg = trg.view(trg.shape[0], -1, trg.shape[3])
        trg = self.input_dropout(trg)

        return trg

    def _preprocess_trg_infer(self, trg):
        curr_infer_length = trg.shape[1]
        row_size = 32 * 3
        nrows = curr_infer_length // row_size + 1
        trg = F.pad(trg, (0, nrows * row_size - curr_infer_length))
        trg = trg.view(trg.shape[0], -1, row_size)

        channel_add = (torch.tensor([0, 1, 2]) * self.out_dim).to(self.device).repeat(trg.shape[2] // 3).view(1, 1, -1)
        trg += channel_add
        trg = self.decoding(trg) * (self.hid_dim ** 0.5)
        trg = self.shift_and_pad_(trg)
        trg = self.positional_encoding_for_image(trg)
        self.shape = trg.shape
        trg = trg.view(trg.shape[0], -1, trg.shape[3])
        trg = self.input_dropout(trg)

        return trg

    def _postprocess(self, out, inference=False):
        out = self.fc_out(out).view(self.shape[:3] + (-1,))

        if not inference:
            out = out.view(out.shape[0], out.shape[1], out.shape[2] // 3, 3, out.shape[3])
            out = out.permute([0, 3, 1, 2, 4])

        return out

    def _pad_mask(self, inp):
        return (inp == self.pad_idx).transpose(0, 1)

    def shift_and_pad_(self, trg):
        shape = trg.shape
        trg = trg.view(shape[0], -1, shape[3])
        trg = trg[:,:-1,:]
        trg = F.pad(trg, (0, 0, 1, 0))
        trg = trg.view(shape)
        return trg

    def positional_encoding_for_image(self, trg, min_timescale=1.0, max_timescale=1.0e4):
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
