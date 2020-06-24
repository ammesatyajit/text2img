import torch
from torch.utils import data
from torchvision import transforms
from text2img.Utils import tokenize_en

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
        super(TextEmbVec, self).__init__()
        self.textlist = []
        self.mxlen = 0
        for x in flist:
            tokens = tokenize_en(x)
            len_sent = len(tokens)
            self.mxlen = max(self.mxlen, len_sent)

        for x in flist:
            tokens = tokenize_en(x)
            len_sent = len(tokens)
            padding = [en_vocab.pad_token] * (self.mxlen - len_sent)
            tokens = ['<sos>', *tokens, '<eos>', *padding]
            tokens = torch.LongTensor([en_vocab.vocab.stoi[tok] for tok in tokens])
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
            return self.encode(img), self.encode(neg)
        return img

    def __len__(self):
        return len(self.imlist)

    def encode(self, x):
        return VQ_VAE.encode(x.cuda().unsqueeze(0))[0].detach().to('cpu')


class ImgsWithText(data.Dataset):
    def __init__(self, textset, imgset):
        super(ImgsWithText, self).__init__()
        self.textset = textset
        self.imgset = imgset
        if len(self.imgset) != len(self.textset):
            print("length of textset {} doesn't match length of imgset {}".format(len(self.textset), len(self.imgset)))

    def __getitem__(self, index):
        return self.textset[index], self.imgset[index]

    def __len__(self):
        return len(self.textset)