#!/bin/env python3
import argparse
import matplotlib.pyplot as plt
from torch import optim
from text2img.Utils import *
from text2img.PictureSpeak import *
from text2img.VQVAE import VQ_VAE
from text2img.DataClasses import *


def train_one_iter(device, model, dataloader, optimizer, epoch, iteration, loss_list):
    model.train()
    total_loss = 0

    for batch_idx, ((sent, sent_neg), (img, neg)) in enumerate(dataloader):
        optimizer.zero_grad()

        batch_size = img.shape[0]

        img = img.view(batch_size, -1).to(device)
        batch = trim_pad(sent.to(device))
        sent_neg = trim_pad(sent_neg.to(device))

        out = model(batch)
        out_neg = model(sent_neg)

        loss, dp, dn = loss_fn(img, out, out_neg)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 20 == 0:
            print("Epoch: {} Iter: {} Idx: {}\tLoss: {} dp: {} dn: {}".format(epoch, iteration, batch_idx, loss.item(), dp, dn))

    avg = total_loss / len(dataloader)
    loss_list.append(avg)
    print("Epoch {} Avg Loss: {}".format(epoch, avg))


def train(device, hidden, output, channel, n_res_block, n_res_channel, embed_dim, n_embed, decay, vqvae_path,
          vocab_path, saved_ckpt, text_path, img_path, num_epochs,
          num_iter, batch_size, lr, save_every, save_path):
    losses = []
    if num_iter > 13:
        print('Number of iterations out of range. Defaulting to maximum number of iterations, 13.')
        num_iter = 13

    if save_every > num_epochs:
        print('Model will never save since num_epochs is less than save_every. Consider changing these values appropriately.')

    # VQVAE initialization
        img_model = VQ_VAE(channel=channel, n_res_block=n_res_block, n_res_channel=n_res_channel, embed_dim=embed_dim,
                           n_embed=n_embed, decay=decay).to(device)
    img_model.load_state_dict(torch.load(vqvae_path))
    img_model = img_model.to(device)
    img_model.eval()

    # Get the vocab object
    en_vocab = torch.load(vocab_path)
    vocab_size = len(en_vocab.vocab.itos)

    # Instantiate text2img
    model = PictureSpeakEncoderOnly(vocab_size, hidden, output).to(device)
    if saved_ckpt:
        model.load_state_dict(torch.load(saved_ckpt))
    else:
        model.apply(init_weights)
        print('new weights.')

    model_optim = optim.Adam(model.parameters(), lr=lr)

    # Epoch loop
    for i in range(num_epochs):
        # Iteration loop
        for j in range(num_iter):
            # Getting the Dataloader
            _, _, dataloader = get_data_for_train(j, text_path, img_path, vqvae_path, batch_size, en_vocab)

            # Training
            train_one_iter(device, model, dataloader, model_optim, i, j, losses)
            print('Iter {} done!'.format(j))

        # Saving weights
        if i % save_every == 0 and i != 0:
            torch.save(model.state_dict(), save_path)
            print('saved weights!')
            plt.plot(losses)
            plt.show()
            plt.close()
        print("\nEpoch {}/{}\n########################################\n\n".format(i, num_epochs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Picture Speak Arguments")
    parser.add_argument('hidden', type=int, default=4096, help='Number of hidden dimensions')
    parser.add_argument('output', type=int, default=16384, help='Number of output dimensions')
    parser.add_argument('channel', default=128, help='Number of channels to use inside the VQVAE')
    parser.add_argument('n_res_block', default=2, help='Number of residual blocks to use in the encoder and decoder')
    parser.add_argument('n_res_channel', default=32, help='Number of channels in the residual blocks')
    parser.add_argument('embed_dim', default=64, help='Embedding dimension')
    parser.add_argument('n_embed', default=512, help='Number of embeddings to populate around each point when training')
    parser.add_argument('decay', default=0.99, help='Decay to use in Vector Quantization')
    parser.add_argument('vqvae_path', type=str, help='Path to VQVAE checkpoint')
    parser.add_argument('text_path', type=str, help='Path to folder with all the compressed pickled sentences')
    parser.add_argument('img_path', type=str, help='Path to folder with all the compressed pickled image vectors')
    parser.add_argument('vocab_path', type=str, help='Path to vocab file')
    parser.add_argument('saved_ckpt', type=str, default=None, help='Path to file with saved model weights (optional)')
    parser.add_argument('num_epochs', type=int, help='Number of epochs to run the model for.')
    parser.add_argument('num_iter', type=int, help='Number of pickle files to go through during training (max 13)')
    parser.add_argument('batch_size', type=int, help='Batch size during training')
    parser.add_argument('save_every', type=int, default=1, help='Number of epochs to save after')
    parser.add_argument('save_path', type=str, help='Path to file that weights will be saved in')
    parser.add_argument('lr', type=float, help='learning rate')

    args = parser.parse_args()
    device = initDevice()
    train(device, args.hidden, args.output, args.channel, args.n_res_block, args.n_res_channel, args.embed_dim, args.n_embed, args.decay,
          args.vqvae_path, args.vocab_path, args.saved_ckpt, args.text_path, args.img_path,
          args.num_epochs, args.num_iter, args.batch_size, args.lr, args.save_every, args.save_path)