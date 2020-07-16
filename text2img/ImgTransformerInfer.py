#!/bin/env python3
import argparse
import matplotlib.pyplot as plt
from torchvision.utils import save_image

from text2img.DataClasses import *
from text2img.Utils import *
from text2img.ImageTransformer import *


def inference(device, idx, text_path, img_path, hidden, output, query_blen, num_layers, saved_ckpt, vocab_path, save_root):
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
    print('Model loaded!')

    # Get Sentence and Image
    textset, imgset, _ = get_img_trn_data(1, text_path, img_path, 1, en_vocab)
    sent = trim_pad(textset[idx][0].unsqueeze(0)).to(device)
    img = imgset[idx][0].unsqueeze(0).to(device)
    out = model(sent, img)
    loss = img_trn_loss_fn(out, img)
    print(loss)