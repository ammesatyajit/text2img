#!/bin/env python3
import argparse
import matplotlib.pyplot as plt
from torch import optim

from text2img.DataClasses import *
from text2img.Utils import *
from text2img.VQVAE import VQ_VAE


def train_one_iter(device, model, dataloader, optimizer, epoch, iteration, quant_coeff, loss_list):
    model.train()
    total_loss = 0

    for batch_idx, (img, _) in enumerate(dataloader):
        optimizer.zero_grad()

        img = img.to(device)
        print(img.shape)

        out, quant_loss = model(img)

        loss = vqvae_loss(img, out) + quant_coeff * quant_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 20 == 0:
            print("Epoch: {} Iter: {} Idx: {}\tLoss: {}".format(epoch, iteration, batch_idx, loss.item()))

    avg = total_loss / len(dataloader)
    loss_list.append(avg)
    print("Epoch {} Avg Loss: {}".format(epoch, avg))


def train_vqvae(device, channel, n_res_block, n_res_channel, embed_dim, n_embed, decay, quant_coeff, saved_ckpt, img_path, num_epochs, num_iter, batch_size, lr, save_every, save_path):
    losses = []
    if num_iter > 13:
        print('Number of iterations out of range. Defaulting to maximum number of iterations, 13.')
        num_iter = 13

    if save_every > num_epochs:
        print('Model will never save since num_epochs is less than save_every. Consider changing these values appropriately.')


    # VQVAE Init
    img_model = VQ_VAE(channel=channel, n_res_block=n_res_block, n_res_channel=n_res_channel, embed_dim=embed_dim, n_embed=n_embed, decay=decay).to(device)
    if saved_ckpt:
        img_model.load_state_dict(torch.load(saved_ckpt))
    else:
        img_model.apply(init_weights)
        print('new weights.')

    model_optim = optim.Adam(img_model.parameters(), lr=lr)

    # Epoch loop
    for i in range(num_epochs):
        # Iteration loop
        for j in range(num_iter):
            # Getting the Dataloader
            _, dataloader = get_data_VQVAE(j, img_path, batch_size)

            # Training
            train_one_iter(device, img_model, dataloader, model_optim, i, j, quant_coeff, losses)
            print('Iter {} done!'.format(j))

        # Saving weights
        if i % save_every == 0 and i != 0:
            torch.save(img_model.state_dict(), save_path)
            print('saved weights!')
            plt.plot(losses)
            plt.show()
            plt.close()
        print("\nEpoch {}/{}\n########################################\n\n".format(i, num_epochs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VQVAE Arguments")
    parser.add_argument('channel', default=128, help='Number of channels to use inside the VQVAE')
    parser.add_argument('n_res_block', default=2, help='Number of residual blocks to use in the encoder and decoder')
    parser.add_argument('n_res_channel', default=32, help='Number of channels in the residual blocks')
    parser.add_argument('embed_dim', default=64, help='Embedding dimension')
    parser.add_argument('n_embed', default=512, help='Number of embeddings to populate around each point when training')
    parser.add_argument('decay', default=0.99, help='Decay to use in Vector Quantization')
    parser.add_argument('img_path', help='Path to folder with pickled images')
    parser.add_argument('batch_size', help='Batch size')
    parser.add_argument('num_epochs', help='Number of epochs during training')
    parser.add_argument('num_iter', help='Number of files to go through during training')
    parser.add_argument('saved_ckpt', type=str, default=None, help='Path to file with saved model weights (optional)')
    parser.add_argument('save_every', type=int, default=1, help='Number of epochs to save after')
    parser.add_argument('save_path', type=str, help='Path to file that weights will be saved in')
    parser.add_argument('lr', type=float, help='learning rate')
    parser.add_argument('quant_coeff', default=0.25, type=float, help='quantize loss coefficient')

    args = parser.parse_args()
    device = initDevice()

    train_vqvae(device, args.channel, args.n_res_block, args.n_res_channel, args.embed_dim, args.n_embed, args.decay, args.quant_coeff,
                args.saved_ckpt, args.img_path, args.num_epochs, args.num_iter, args.batch_size, args.lr,
                args.save_every, args.save_path)