#!/bin/env python3
import argparse
import matplotlib.pyplot as plt
from torchvision.utils import save_image

from text2img.DataClasses import *
from text2img.Utils import *
from text2img.ImageTransformer import *


def setup_inference(device, text_path, img_path, set_idx, hidden, output, query_blen, num_layers, saved_ckpt, vocab_path):
    # Get the vocab object
    en_vocab = torch.load(vocab_path)
    vocab_size = len(en_vocab.vocab.itos)

    # Instantiate text2img
    model = ImageTransformer(device,
                             vocab_size=vocab_size,
                             hid_dim=hidden,
                             out_dim=output,
                             query_block_len=query_blen,
                             num_layers=num_layers).to(device)

    model.load_state_dict(torch.load(saved_ckpt))
    model.eval()
    print('Model loaded!')

    # Get Sentence and Image sets
    textset, imgset, _ = get_img_trn_data(set_idx, text_path, img_path, 1, en_vocab)

    return model, textset, imgset


def inference(device, model, idx, textset, imgset, save_root):
    sent = trim_pad(textset[idx][0].unsqueeze(0)).to(device)
    img = imgset[idx][0].unsqueeze(0).to(device)

    out = model(sent, img, sampling=True)
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(out) * (1. - 2 * 1e-5) + 1e-5))
    out = torch.argmax(out + gumbel_noise, -1, keepdim=False)
    out = out.view(1, 32, 32, 3)
    out = out.permute(0, 3, 1, 2)

    img = seq2img(img)
    out = seq2img(out)
    return img, out