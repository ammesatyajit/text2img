import torch
from torch.utils import data
from torchvision import transforms
from text2img.Utils import tokenize_en

import pickle
import lz4.frame as lz4

import spacy
spacy_en = spacy.load('en')

from text2img.VQVAE import VQ_VAE

transform = transforms.Compose([
    transforms.Resize(size=(128,128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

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
        try:
            neg = self.textlist[index + 5]
        except:
            neg = self.textlist[index - 10]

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
        try:
            neg = self.imlist[index + 5]
        except:
            neg = self.imlist[index - 10]
        if self.emb:
            return img, neg
        return img

    def __len__(self):
        return len(self.imlist)


class ImageEncodedClass(data.Dataset):
    def __init__(self, flist, vqvae_path):
        self.emb_list = flist
        self.img_model = VQ_VAE()
        self.img_model.load_state_dict(torch.load(vqvae_path))
        self.img_model = self.img_model.cuda()
        self.img_model.eval()

    def __getitem__(self, index):
        (img, neg) = self.emb_list[index]
        return self.encode(img), self.encode(neg)

    def __len__(self):
        return self.emb_list.__len__()

    def encode(self, x):
        return self.img_model.encode(x.cuda().unsqueeze(0))[0].detach().to('cpu')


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


def get_data_for_train(idx, text_path, img_path, vqvae_path, batch_size, en_vocab):
    with lz4.open(text_path + '/textset{}.lz4'.format(idx), "rb") as f:
        textset = pickle.load(f)
    textset = TextEmbVec(textset, en_vocab)
    print('textset done')

    with lz4.open(img_path + '/imgset{}.lz4'.format(idx), "rb") as f:
        imgset = pickle.load(f)
    imgset = ImageEncodedClass(imgset, vqvae_path)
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
