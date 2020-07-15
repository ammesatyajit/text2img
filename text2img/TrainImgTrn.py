#!/bin/env python3
import argparse
import matplotlib.pyplot as plt
from torch import optim

from text2img.DataClasses import *
from text2img.Utils import *
from text2img.ImageTransformer import *


def train_one_iter(device, model, dataloader, optimizer, epoch, iteration, loss_list):
    model.train()
    total_loss = 0

    for batch_idx, ((sent, _), (img, _)) in enumerate(dataloader):
        optimizer.zero_grad()

        sent = sent.to(device)
        img = img.to(device)
        batch = trim_pad(sent.to(device))

        out = model(batch, img)

        loss = img_trn_loss_fn(out, img)
        loss.backward()
        loss = loss.view(loss.shape[0], -1).sum(1)
        loss = loss.mean(0)
        print(loss)
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 20 == 0:
            print("Epoch: {} Iter: {} Idx: {}\tLoss: {}".format(epoch, iteration, batch_idx, loss.item()))

    avg = total_loss / len(dataloader)
    loss_list.append(avg)
    print("Epoch {} Avg Loss: {}".format(epoch, avg))


def train(device, hidden, output, query_blen, num_layers, vocab_path, saved_ckpt, text_path, img_path, num_epochs,
          num_iter, batch_size, lr, save_every, save_path):
    losses = []
    if num_iter > 13:
        print('Number of iterations out of range. Defaulting to maximum number of iterations, 13.')
        num_iter = 13

    if save_every > num_epochs:
        print('Model will never save since num_epochs is less than save_every. Consider changing these values appropriately.')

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
            _, _, dataloader = get_img_trn_data(j, text_path, img_path, batch_size, en_vocab)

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