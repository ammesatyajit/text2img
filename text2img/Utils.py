import torch
from torch import nn
from torch.nn import functional as F
import spacy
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


def img2seq(img, size):
    return torch.LongTensor(((img + 1) * 255 / 2).long()).view(3 * size ** 2)


def seq2img(longtensor):
    return (torch.FloatTensor(longtensor.view(-1, 3, 128, 128).float()) * 2/255) - 1

def img_trn_loss_fn(out, real, out_dim):
    out = out.contigouus().view(-1, out_dim)
    real = real.contiguous().view(-1)
    return F.cross_entropy(out, real)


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