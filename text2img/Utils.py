import torch
from torch import nn
from torch.nn import functional as F
import spacy
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
spacy_en = spacy.load('en')


def initDevice():
    if torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'


def init_weights(m):
    if hasattr(m, 'weight') and m.weight.dim() > 1:
        nn.init.xavier_uniform_(m.weight.data)


def tokenize_en(text):
    return [tok.text.lower() for tok in spacy_en.tokenizer(text)]


def trim_pad(x):
    while not all(x[:,-1] - 1):
        x = x[:,:-1]
    return x


def size_down(img):
    orig_dim = len(img.shape)

    if orig_dim == 3:
        img = img.unsqueeze(0)
    img = F.interpolate(img, scale_factor=0.25, mode='bilinear')
    if orig_dim == 3:
        img = img.squeeze(0)

    return img


def img2seq(img):
    return ((img + 1) * 255 / 2).long()


def seq2img(longtensor):
    return (longtensor.float() * 2/255) - 1


def dot_product_attention(q, k, v, bias=None):
    logits = torch.einsum("...kd,...qd->...qk", k, q)
    if bias is not None:
        # print('Logits: {}\tBias: {}'.format(logits.shape, bias.shape))
        logits += bias
    weights = F.softmax(logits, dim=-1)
    return weights @ v, weights


def img_trn_loss_fn(out, real):
    loss = F.cross_entropy(out.permute(0, 4, 1, 2, 3), real, reduction='none')
    loss = loss.view(loss.shape[0], -1).sum(1)
    loss = loss.mean(0)
    return loss


def loss_fn(anc, pos, neg, thresh=1):
    dp = F.mse_loss(anc, pos)
    dn = F.mse_loss(anc, neg)
    x = 0
    if dp > thresh:
        x = dp - thresh
    loss = F.triplet_margin_loss(anc, pos, neg) + x
    return loss, dp, dn


def vqvae_loss(img, out):
    return F.mse_loss(out, img)


def sent2indices(device, sentence, field):
    sentence = tokenize_en(sentence)
    sentence = [field.vocab.stoi[i] for i in sentence]

    return torch.LongTensor(sentence).unsqueeze(0).to(device)


def display_attention(attention):

    fig = plt.figure(figsize=(15, 25))
    ax = fig.add_subplot(1, 3, 1)

    _attention = attention.squeeze(0)[0].cpu().detach().numpy()

    cax = ax.matshow(_attention, cmap='bone')

    ax.tick_params(labelsize=12, color='w')

    ax.xaxis.set_major_locator(ticker.MultipleLocator(32))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(32))

    plt.show()
    plt.close()


def display_mask(mask):
    fig = plt.figure(figsize=(15, 25))
    ax = fig.add_subplot(1, 1, 1)

    _mask = mask.cpu().detach().numpy()

    cax = ax.matshow(_mask, cmap='bone')

    ax.tick_params(labelsize=12, color='w')

    ax.xaxis.set_major_locator(ticker.MultipleLocator(32))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(32))

    plt.show()
    plt.close()


def arg_softmax(inp):
    return torch.argmax(torch.softmax(inp, -1), -1)