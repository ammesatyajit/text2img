import torch
from torch import nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=100):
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

class PictureSpeakEncoderOnly(nn.Module):
    def __init__(self, vocab_size, hid_dim, out_dim, pad_idx=1, num_layers=6, enc_head=256):
        super(PictureSpeakEncoderOnly, self).__init__()

        self.pad_idx = pad_idx

        self.encoding = nn.Embedding(vocab_size, hid_dim)
        self.pos_encoder = PositionalEncoding(hid_dim)

        self.encoder_layer = nn.TransformerEncoderLayer(hid_dim, enc_head)
        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers)

        self.fc_out = nn.Linear(hid_dim, out_dim)
    
    def forward(self, src):
        src = self._preProcess(src)
        out = self._encode(src)
        out = self._postProcess(out)

        return out

    def _encode(self, src):
        enc_dec = self.encoder(src, src_key_padding_mask=self.src_mask)

        return enc_dec
    
    def _preProcess(self, src):
        src = src.transpose(0, 1)
        self.src_mask = self._pad_mask(src)
        src = self.encoding(src)
        src = self.pos_encoder(src)

        return src
    
    def _postProcess(self, out):
        out = out.transpose(0, 1)
        out = self.fc_out(out).mean(0)

        return out

    def _pad_mask(self, inp):
        return (inp == self.pad_idx).transpose(0, 1)


class MPEncoder(nn.Module):
    def __init__(self, vocab_size, main_layer_size, out_layer_size, pad_idx=1, num_layers=6, main_head=32):
        super(MPEncoder, self).__init__()

        main_layer = nn.TransformerEncoderLayer(main_layer_size, main_head)

        self.pad_idx = pad_idx

        self.encoding = nn.Embedding(vocab_size, main_layer_size)
        self.pos_encoder = PositionalEncoding(main_layer_size)

        self.main_encoder = nn.TransformerEncoder(main_layer, num_layers)
        self.fc_out = nn.Linear(main_layer_size, out_layer_size)

    def make_len_mask(self, inp):
        return (inp == self.pad_idx).transpose(0, 1)

    def forward(self, inp):
        inp = inp.transpose(0, 1)

        pad_mask = self.make_len_mask(inp)

        inp = self.encoding(inp)
        inp = self.pos_encoder(inp)

        inp = self.main_encoder(inp, src_key_padding_mask=pad_mask)
        inp = self.fc_out(inp)

        inp = inp.mean(0)

        return inp


class PictureSpeakFullTransformer(nn.Module):
    def __init__(self, vocab_size, hid_dim, out_dim, pad_idx=1, num_layers=6, enc_head=256, dec_head=256):
        super(PictureSpeakFullTransformer, self).__init__()

        self.pad_idx = pad_idx

        self.encoding = nn.Embedding(vocab_size, hid_dim)
        self.pos_encoder = PositionalEncoding(hid_dim)

        self.encoder_layer = nn.TransformerEncoderLayer(hid_dim, enc_head)
        self.decoder_layer = nn.TransformerDecoderLayer(hid_dim, dec_head)

        self.encoder = nn.TransformerEncoder(self.encoder_layer, num_layers)
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers)

        self.fc_out = nn.Linear(hid_dim, out_dim)

    def forward(self, src, trg):
        src, trg = self._preProcess(src, trg)
        enc_dec = self._encode(src)
        out = self._decode(enc_dec, trg)
        out = self._postProcess(out)

        return out

    def _encode(self, src):
        self.src_mask = self._pad_mask(src)
        enc_dec = self.encoder(src, src_key_padding_mask=self.src_mask)

        return enc_dec

    def _decode(self, enc_dec, trg):
        trg_mask = self._pad_mask(trg)
        square_mask = self._trg_square_mask(trg.shape[0])
        out = self.decoder(trg, enc_dec, trg_mask, self.src_mask, square_mask)

        return out

    def _preProcess(self, src, trg):
        src = src.transpose(0, 1)
        trg = trg.transpose(0, 1)

        src = self.encoding(src)
        src = self.pos_encoder(src)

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
        return mask
