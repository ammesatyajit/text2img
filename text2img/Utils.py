from torch import nn
from torch.nn import functional as F
from text2img.DataClasses import *

import pickle
import lz4.frame as lz4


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


def loss_fn(anc, pos, neg, thresh=1):
    dp = F.mse_loss(anc, pos)
    dn = F.mse_loss(anc, neg)
    x = 0
    if dp > thresh:
        x = dp - thresh
    loss = F.triplet_margin_loss(anc, pos, neg) + x
    return loss, dp, dn


def sent2indices(device, sentence, field):
    sentence = tokenize_en(sentence)
    sentence = [field.vocab.stoi[i] for i in sentence]

    return torch.LongTensor(sentence).unsqueeze(0).to(device)


def get_data_for_train(idx, text_path, img_path, batch_size, en_vocab):
    with lz4.open(text_path + '/textset{}.lz4'.format(idx), "rb") as f:
        textset = TextEmbVec(pickle.load(f), en_vocab)
    print('textset done')

    with lz4.open(img_path + '/imgset{}.lz4'.format(idx), "rb") as f:
        imgset = pickle.load(f)
    print('imgset done')

    comb_set = ImgsWithText(textset, imgset)
    data_loader = data.DataLoader(comb_set, batch_size=batch_size, shuffle=True)
    print('loader done')

    return textset, imgset, data_loader