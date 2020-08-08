from torchvision.utils import save_image

from text2img.DataClasses import *
from text2img.Utils import *
from text2img.ImgTrnUnconditional import *


def inference(device, hidden, saved_ckpt):
    model = ImageTransformerUnc(hid_dim=hidden).to(device)
    if saved_ckpt:
        model.load_state_dict(torch.load(saved_ckpt))
    else:
        model.apply(init_weights)
        print('new weights.')

    model.eval()

    out, no_arg = model.sample(16, device)
    print(no_arg[0].shape)

    return out


def corrcoef_unc(device, hidden, saved_ckpt):
    model = ImageTransformerUnc(hid_dim=hidden).to(device)
    if saved_ckpt:
        model.load_state_dict(torch.load(saved_ckpt))
    else:
        model.apply(init_weights)
        print('new weights.')

    model.eval()

