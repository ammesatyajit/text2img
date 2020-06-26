#!/bin/env python3
import argparse
from skimage import io
from torchvision.utils import save_image
from torchvision import transforms

from text2img.Utils import *
from text2img.VQVAE import VQ_VAE

transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize(128),
        transforms.CenterCrop(128),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ]
)


def inference(device, channel, n_res_block, n_res_channel, embed_dim, n_embed, decay, saved_ckpt, img_path, dec_path, trn_path):
    # VQVAE Init
    img_model = VQ_VAE(channel=channel, n_res_block=n_res_block, n_res_channel=n_res_channel, embed_dim=embed_dim, n_embed=n_embed, decay=decay).to(device)
    if saved_ckpt:
        img_model.load_state_dict(torch.load(saved_ckpt))
    else:
        img_model.apply(init_weights)
        print('new weights.')
    img_model.eval()

    inp = transform(io.imread(img_path)).to(device).unsqueeze(0)
    save_image(inp, trn_path, normalize=True, range=(-1, 1))

    out, diff = img_model(inp)
    save_image(out, dec_path, normalize=True, range=(-1, 1))
    print(inp.shape, out.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test args for VQVAE')
    parser.add_argument('channel', default=128, help='Number of channels to use inside the VQVAE')
    parser.add_argument('n_res_block', default=2, help='Number of residual blocks to use in the encoder and decoder')
    parser.add_argument('n_res_channel', default=32, help='Number of channels in the residual blocks')
    parser.add_argument('embed_dim', default=64, help='Embedding dimension')
    parser.add_argument('n_embed', default=512, help='Number of embeddings to populate around each point when training')
    parser.add_argument('decay', default=0.99, help='Decay to use in Vector Quantization')
    parser.add_argument('saved_ckpt', type=str, default=None, help='Path to file with saved model weights (optional)')
    parser.add_argument('img_path', type=str, help='Path to image to decode')
    parser.add_argument('dec_path', type=str, help='Path to output file')

    args = parser.parse_args()
    device = initDevice()

    inference(device, args.channel, args.n_res_block, args.n_res_channel, args.embed_dim, args.n_embed, args.decay, args.save_ckpt, args.img_path, args.dec_path)