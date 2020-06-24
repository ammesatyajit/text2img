#!/bin/env python3
import argparse
from torchvision.utils import save_image
from text2img.VQVAE import VQ_VAE
from text2img.Utils import *
from text2img.PictureSpeak import *

device = 'cpu'


def inference(device, hidden, output, model_path, vocab_path, vqvae_path, sentence, dec_path):
    # VQVAE initialization
    img_model = VQ_VAE()
    img_model.load_state_dict(torch.load(vqvae_path))
    img_model = img_model.to(device)
    img_model.eval()

    en_vocab = torch.load(vocab_path)
    vocab_size = len(en_vocab.vocab.itos)

    model = PictureSpeakEncoderOnly(vocab_size, hidden, output).to(device)
    if model_path:
        model.load_state_dict(torch.load(model_path))
    else:
        model.apply(init_weights)
        print('Re-initializing weights. Please check if the save path is correct.')

    sentence = sent2indices(device, sentence, en_vocab)

    out = model(sentence).view(-1, 64, 16, 16)
    out = img_model.decode(out, None)

    save_image(out+0.2, dec_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Picture Speak Arguments")
    parser.add_argument('hidden', type=int, default=4096, help='Number of hidden dimensions')
    parser.add_argument('output', type=int, default=16384, help='Number of output dimensions')
    parser.add_argument('vqvae_path', type=str, help='Path to VQVAE checkpoint')
    parser.add_argument('vocab_path', type=str, help='Path to vocab file')
    parser.add_argument('save_path', type=str, help='Path to file that weights will be saved in')
    parser.add_argument('sentence', type=str, help='Sentence for inference')
    parser.add_argument('dec_path', type=str, help='Decoded image path')

    args = parser.parse_args()
    initDevice(device)
    # Some other filler code
    inference(device, args.hidden, args.output, args.save_path, args.vocab_path, args.vqvae_path, args.sentence, args.dec_path)