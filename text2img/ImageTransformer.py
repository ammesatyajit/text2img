import torch
from torch import nn
import math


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


class ImageTransformer(nn.Module):
    def __init__(self, device, vocab_size, hid_dim, out_dim=256, pad_idx=1, num_layers=6):
        super(ImageTransformer, self).__init__()

        self.pad_idx = pad_idx
        self.heads = hid_dim // 64
        self.device = device

        self.encoding = nn.Embedding(vocab_size, hid_dim)
        self.decoding = nn.Embedding(out_dim, hid_dim)
        self.pos_encoder = PositionalEncoding(hid_dim)

        self.encoder_layer = nn.TransformerEncoderLayer(hid_dim, self.heads)
        self.decoder_layer = nn.TransformerDecoderLayer(hid_dim, self.heads)

        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers)
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers)

        self.fc_out = nn.Linear(hid_dim, out_dim)

    def forward(self, src, trg):
        src, trg = self._preProcess(src, trg)
        enc_dec = self._encode(src)
        out = self._decode(enc_dec, trg)
        print(out.shape)
        out = self._postProcess(out)

        return out

    def _encode(self, src):
        enc_dec = self.encoder(src, src_key_padding_mask=self.src_mask)

        return enc_dec

    def _decode(self, enc_dec, trg):
        out = self.decoder(trg, enc_dec, memory_key_padding_mask=self.src_mask, tgt_mask=self.square_mask)

        return out

    def _preProcess(self, src, trg):
        src = src.transpose(0, 1)
        trg = trg.transpose(0, 1)

        self.src_mask = self._pad_mask(src)
        self.square_mask = self._trg_square_mask(trg.shape[0])

        src = self.encoding(src)
        trg = self.decoding(trg)
        src = self.pos_encoder(src)
        trg = self.pos_encoder(trg)

        return src, trg

    def _postProcess(self, out):
        out = out.transpose(0, 1)
        out = self.fc_out(out)

        return out

    def _pad_mask(self, inp):
        return (inp == self.pad_idx).transpose(0, 1)

    def _trg_square_mask(self, seq_len):
        mask = torch.triu(torch.ones(seq_len, seq_len), 1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask.to(self.device)