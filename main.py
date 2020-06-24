#!/bin/env python3
import argparse
from torch import optim
from torchvision.utils import save_image
from PictureSpeak import *
from VQVAE import VQVAE
from Utils import *

device = 'cpu'


def train_one_iter(device, model, dataloader, optimizer, epoch, iteration, loss_list):
    model.train()
    total_loss = 0

    for batch_idx, ((sent, sent_neg), (img, neg)) in enumerate(dataloader):
        optimizer.zero_grad()

        batch_size = img.shape[0]

        img = img.view(batch_size, -1)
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


def train(device, hidden, output, vqvae_path, vocab_path, saved_ckpt, text_path, img_path, num_epochs,
          num_iter, batch_size, save_every, save_path):
    losses = []
    if num_iter > 13:
        print('Number of iterations out of range. Defaulting to maximum number of iterations, 13.')
        num_iter = 13

    if save_every > num_epochs:
        print('Model will never save since num_epochs is less than save_every. Consider changing these values appropriately.')

    # VQVAE initialization
    img_model = VQVAE()
    img_model.load_state_dict(torch.load(vqvae_path))
    img_model = img_model.to(device)
    img_model.eval()

    # Get the vocab object
    en_vocab = torch.load(vocab_path)
    vocab_size = len(en_vocab.itos)

    # Instantiate PictureSpeak
    model = PictureSpeakEncoderOnly(vocab_size, hidden, output).to(device)
    if saved_ckpt:
        model.load_state_dict(torch.load(saved_ckpt))
    else:
        model.apply(init_weights)
        print('new weights.')

    model_optim = optim.Adam(model.parameters(), lr=1e-5)

    # Epoch loop
    for i in range(num_epochs):
        # Iteration loop
        for j in range(num_iter):
            # Getting the Dataloader
            _, _, dataloader = get_data_for_train(j, text_path, img_path, batch_size, en_vocab)

            # Training
            train_one_iter(device, model, dataloader, model_optim, i, j, losses)
            print('Iter {} done!'.format(j))

        # Saving weights
        if i % save_every == 0 and i != 0:
            torch.save(model.state_dict(), save_path)
            print('saved weights!')
        print("\nEpoch {}/{}\n########################################\n\n".format(i, num_epochs))


def inference(device, hidden, output, model_path, vocab_path, vqvae_path, sentence, dec_path):
    # VQVAE initialization
    img_model = VQVAE()
    img_model.load_state_dict(torch.load(vqvae_path))
    img_model = img_model.to(device)
    img_model.eval()

    en_vocab = torch.load(vocab_path)
    vocab_size = len(en_vocab.itos)

    model = PictureSpeakEncoderOnly(vocab_size, hidden, output).to(device)
    if model_path:
        model.load_state_dict(torch.load(model_path))
    else:
        model.apply(init_weights)
        print('Re-initializing weights. Please check if the save path is correct.')

    sentence = sent2indices(device, sentence, en_vocab)

    out = model(sentence).view(-1, 64, 16, 16)
    out = img_model.decode(out, None)

    save_image(out+0.3, dec_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Picture Speak Arguments")
    parser.add_argument('hidden', type=int, default=4096, help='Number of hidden dimensions')
    parser.add_argument('output', type=int, default=16384, help='Number of output dimensions')
    parser.add_argument('vqvae_path', type=str, help='Path to VQVAE checkpoint')
    parser.add_argument('batch_size', type=int, help='Batch size during training')
    parser.add_argument('text_path', type=str, help='Path to folder with all the compressed pickled sentences')
    parser.add_argument('img_path', type=str, help='Path to folder with all the compressed pickled image vectors')
    parser.add_argument('vocab_path', type=str, help='Path to vocab file')
    parser.add_argument('saved_ckpt', type=str, default=None, help='Path to file with saved model weights (optional)')
    parser.add_argument('num_epochs', type=int, help='Number of epochs to run the model for.')
    parser.add_argument('num_iter', type=int, help='Number of pickle files to go through during training (max 13)')
    parser.add_argument('batch_size', type=int, help='Batch size during training')
    parser.add_argument('save_every', type=int, default=1, help='Number of epochs to save after')
    parser.add_argument('save_path', type=str, help='Path to file that weights will be saved in')
    parser.add_argument('sentence', type=str, help='Sentence for inference')
    parser.add_argument('dec_path', type=str, help='Decoded image path')

    args = parser.parse_args()
    initDevice()
    train(device, args.hidden, args.output, args.vqvae_path,
          args.vocab_path, args.saved_ckpt, args.text_path, args.img_path,
          args.num_epochs, args.num_iter, args.batch_size, args.save_every, args.save_path)

    # Some other filler code
    inference(device, args.hidden, args.output, args.save_path, args.vocab_path, args.vqvae_path, args.sentence, args.dec_path)