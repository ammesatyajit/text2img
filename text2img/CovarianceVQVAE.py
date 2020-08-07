from text2img.DataClasses import *
from text2img.Utils import *
from text2img.VQVAE import VQ_VAE

import numpy as np
from tqdm import tqdm


def cov_vqvae(device, channel, n_res_block, n_res_channel, embed_dim, n_embed, decay, saved_ckpt, img_path):
    # VQVAE Init
    img_model = VQ_VAE(channel=channel, n_res_block=n_res_block, n_res_channel=n_res_channel, embed_dim=embed_dim, n_embed=n_embed, decay=decay).to(device)
    if saved_ckpt:
        img_model.load_state_dict(torch.load(saved_ckpt))
    else:
        img_model.apply(init_weights)
        print('new weights.')
    print('model loaded')

    imgset, _ = get_data_VQVAE(0, img_path, 1)
    print('data loaded')

    covariance_total = np.zeros([16, 16])

    for i in tqdm(range(len(imgset))):
        img = imgset[i][0].unsqueeze(0).to(device)
        quant_t, _, _, _, _ = img_model.encode(img)
        quant_t = quant_t.view(16, 1024).detach()
        quant_t = quant_t.to('cpu').numpy()
        cov = np.cov(quant_t)
        corrcoef = np.corrcoef(quant_t)
        covariance_total += (cov / corrcoef)

    covariance_total /= len(imgset)
    return covariance_total