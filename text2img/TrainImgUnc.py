from torch import optim

from text2img.DataClasses import *
from text2img.Utils import *
from text2img.ImgTrnUnconditional import *


def train_one_iter(device, model, dataloader, optimizer, epoch, iteration, loss_list):
    model.train()
    total_loss = 0

    for batch_idx, (img, _) in enumerate(dataloader):
        optimizer.zero_grad()
        img = img.to(device)

        out = model(img)

        loss = img_trn_loss_fn(out, img)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 20 == 0:
            print("Epoch: {} Iter: {} Idx: {}\tLoss: {}".format(epoch, iteration, batch_idx, loss.item()))

    avg = total_loss / len(dataloader)
    loss_list.append(avg)
    print("Epoch {} Avg Loss: {}".format(epoch, avg))


def train(device, hidden, saved_ckpt, img_path, num_epochs, num_iter, batch_size, lr, save_every, save_path):
    losses = []
    if num_iter > 13:
        print('Number of iterations out of range. Defaulting to maximum number of iterations, 13.')
        num_iter = 13

    if save_every > num_epochs:
        print('Model will never save since num_epochs is less than save_every. Consider changing these values appropriately.')

    # Instantiate text2img
    model = ImageTransformerUnc(hid_dim=hidden).to(device)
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
            _, dataloader = get_data_unc_img_trn(j, img_path, batch_size)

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
