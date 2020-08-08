from torchvision.utils import save_image
import numpy as np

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

    out = model.sample(24, device)

    return out


def corrcoef_unc(device, hidden, saved_ckpt, img_path):
    model = ImageTransformerUnc(hid_dim=hidden).to(device)
    if saved_ckpt:
        model.load_state_dict(torch.load(saved_ckpt))
    else:
        model.apply(init_weights)
        print('new weights.')
    model.eval()

    imgset, _ = get_data_unc_img_trn(0, img_path, 1)
    corrcoef_tot = np.zeros([3072, 3072])

    for i in tqdm(range(len(imgset))):
        out = model(imgset[i][0].unsqueeze(0).cuda())
        out = out.squeeze(0)
        out = out.permute(3, 0, 1, 2).contiguous()
        out = out.view(256, 3, 1024)
        out = out.view(256, -1).transpose(0, 1)
        out = out.detach().to('cpu').numpy()

        corrcoef = np.abs(np.corrcoef(out))
        corrcoef_tot += corrcoef

    corrcoef_tot /= len(imgset)
    return corrcoef_tot
