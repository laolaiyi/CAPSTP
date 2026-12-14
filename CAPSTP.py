"""Model loading and query sampling shared by the final attack runner."""
import os

import torch
import models


def get_all_models():
    model_mapping = {}
    paths = {
        'aliif': 'pre-models/edsr-baseline-aliif.pth',
        'liif': 'pre-models/edsr-baseline-liif.pth',
        'lte': 'pre-models/edsr-baseline-lte.pth',
        'lmf': 'pre-models/edsr-b_lm-liif.pth'
    }

    print(">>> Initializing and loading models to GPU...")
    for name, path in paths.items():
        if not os.path.exists(path):
            print(f"    - [Failed] Model checkpoint not found: {path}")
            continue

        try:
            model_spec = torch.load(path)['model']
            if name == 'aliif' and model_spec['args']['imnet_spec']['name'] == 'mlp_pw':
                model_spec['args']['basis_spec']['args']['state'] = 'test'
                model_spec['args']['pdn_spec']['name'] = 'ExpansionNet'
                model_spec['args']['basis_spec']['args']['path'] = path

            model = models.make(model_spec, load_sd=True).cuda()
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

            model_mapping[name] = model
            print(f"    - [OK] Loaded model: {name.upper()}")
        except Exception as e:
            print(f"    - [Error] Failed to load model {name.upper()}: {e}")

    return model_mapping

def build_random_query_coords(feat_coord, ih, iw, query_number):
    """Sample random jittered query coordinates around LR grid coordinates."""
    rx, ry = 1 / iw, 1 / ih
    coord_list = []
    for _ in range(query_number):
        c = feat_coord.clone()
        c[:, :, 0] += torch.empty_like(c[:, :, 0]).uniform_(-rx, rx)
        c[:, :, 1] += torch.empty_like(c[:, :, 1]).uniform_(-ry, ry)
        coord_list.append(c.clamp_(-1, 1))
    return torch.cat(coord_list, dim=1)
