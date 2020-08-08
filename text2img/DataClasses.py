import torch
from torch.utils import data
import torch.nn.functional as F

import pickle
import lz4.frame as lz4

import spacy
spacy_en = spacy.load('en')

from text2img.VQVAE import VQ_VAE
from text2img.Utils import *


class TextEmb(data.Dataset):
    def __init__(self, flist):
        super(TextEmb, self).__init__()
        self.textlist = flist

    def __getitem__(self, index):
        return self.textlist[index]

    def __len__(self):
        return len(self.textlist)


class TextEmbVec(data.Dataset):
    def __init__(self, flist, en_vocab):
        self.textlist = []
        self.mxlen = 0
        self.en_vocab = en_vocab
        for x in flist:
            tokens = tokenize_en(x)
            len_sent = len(tokens)
            self.mxlen = max(self.mxlen, len_sent)

        for x in flist:
            tokens = tokenize_en(x)
            len_sent = len(tokens)
            padding = [en_vocab.pad_token] * (self.mxlen - len_sent)
            tokens = ['<sos>', *tokens, '<eos>', *padding]
            tokens = torch.LongTensor([self.en_vocab.vocab.stoi[tok] for tok in tokens])
            self.textlist.append(tokens)
        print(self.mxlen)

    def __getitem__(self, index):
        txt = self.textlist[index]
        rand = torch.randint(6, 20, []).item()
        try:
            neg = self.textlist[index + rand]
        except:
            neg = self.textlist[index - rand]

        return txt, neg

    def __len__(self):
        return len(self.textlist)


class ImageFileset(data.Dataset):
    def __init__(self, flist, transform=None, emb=False):
        self.imlist = flist
        self.transform = transform
        self.emb = emb

    def __getitem__(self, index):
        img = self.imlist[index]
        rand = torch.randint(6, 20, []).item()
        try:
            neg = self.imlist[index + rand]
        except:
            neg = self.imlist[index - rand]
        if self.emb:
            return img, neg
        return img

    def __len__(self):
        return len(self.imlist)


class ImageEncodedClass(data.Dataset):
    def __init__(self, flist, img_model):
        self.emb_list = flist
        self.img_model = img_model

    def __getitem__(self, index):
        (img, neg) = self.emb_list[index]
        return self.encode(img), self.encode(neg)

    def __len__(self):
        return self.emb_list.__len__()

    def encode(self, x):
        return self.img_model.encode(x.cuda().unsqueeze(0))[0].detach().to('cpu')


class ImageRawClass(data.Dataset):
    def __init__(self, flist):
        self.emb_list = flist

    def __getitem__(self, index):
        (img, neg) = self.emb_list[index]
        return img2seq(size_down(img)), img2seq(size_down(neg))

    def __len__(self):
        return self.emb_list.__len__()


class ImgsWithText(data.Dataset):
    def __init__(self, textset, imgset):
        self.textset = textset
        self.imgset = imgset
        if len(self.imgset) != len(self.textset):
            print("length of textset {} doesn't match length of imgset {}".format(len(self.textset), len(self.imgset)))

    def __getitem__(self, index):
        return self.textset[index], self.imgset[index]

    def __len__(self):
        return len(self.textset)


def get_data_for_train(idx, text_path, img_path, img_model, batch_size, en_vocab):
    with lz4.open(text_path + '/textset{}.lz4'.format(idx), "rb") as f:
        textset = pickle.load(f)
    textset = TextEmbVec(textset, en_vocab)
    print('textset done')

    with lz4.open(img_path + '/imgset{}.lz4'.format(idx), "rb") as f:
        imgset = pickle.load(f)
    imgset = ImageEncodedClass(imgset, img_model)
    print('imgset done')

    comb_set = ImgsWithText(textset, imgset)
    data_loader = data.DataLoader(comb_set, batch_size=batch_size, shuffle=True)
    print('loader done')

    return textset, imgset, data_loader


def get_data_VQVAE(idx, img_path, batch_size):
    with lz4.open(img_path + '/imgset{}.lz4'.format(idx), "rb") as f:
        imgset = pickle.load(f)
    print('imgset done')

    data_loader = data.DataLoader(imgset, batch_size=batch_size, shuffle=True)

    return imgset, data_loader


def get_img_trn_data(idx, text_path, img_path, batch_size, en_vocab):
    with lz4.open(text_path + '/textset{}.lz4'.format(idx), "rb") as f:
        textset = pickle.load(f)
    textset = TextEmbVec(textset, en_vocab)
    print('textset done')

    with lz4.open(img_path + '/imgset{}.lz4'.format(idx), "rb") as f:
        imgset = pickle.load(f)
    imgset = ImageRawClass(imgset)
    print('imgset done')

    comb_set = ImgsWithText(textset, imgset)
    data_loader = data.DataLoader(comb_set, batch_size=batch_size, shuffle=True)
    print('loader done')

    return textset, imgset, data_loader


def get_data_unc_img_trn(idx, img_path, batch_size):
    with lz4.open(img_path + '/imgset{}.lz4'.format(idx), "rb") as f:
        imgset = pickle.load(f)
    imgset = ImageRawClass(imgset)
    print('imgset done')

    data_loader = data.DataLoader(imgset, batch_size=batch_size, shuffle=True)

    return imgset, data_loader
