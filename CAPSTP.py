"""STP and CAPSTP with RGB-only PSNR evaluation."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
METHODS = ['stp', 'capstp']
NAMES = ['liif', 'lte', 'aliif', 'lmf']
SCALES = [2, 3, 4, 6, 8, 12, 18, 24, 30]


def get_all_models():
    import torch
    import models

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
    import torch

    rx, ry = 1 / iw, 1 / ih
    coord_list = []
    for _ in range(query_number):
        c = feat_coord.clone()
        c[:, :, 0] += torch.empty_like(c[:, :, 0]).uniform_(-rx, rx)
        c[:, :, 1] += torch.empty_like(c[:, :, 1]).uniform_(-ry, ry)
        coord_list.append(c.clamp_(-1, 1))
    return torch.cat(coord_list, dim=1)


def atomic_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=100)
    parser.add_argument('--output', required=True)
    parser.add_argument('--chunk', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--sources', nargs='+', choices=NAMES, default=NAMES)
    parser.add_argument('--scales', nargs='+', type=int, default=SCALES)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--config', default='configs/test_attack/test-Urban100-attack.yaml')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=['capstp'])
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.chdir(ROOT)
    import torch
    import torch.nn.functional as F
    import yaml
    import datasets
    import utils

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text())
    spec = config['test_dataset']
    base = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': base})
    setting = config['attack_setting']
    epsilon = float(setting['alpha'])
    flow_epsilon = float(setting['flow_alpha'])
    steps = int(setting['num_iters'])
    query_number = int(setting['query_number'])
    if query_number != 4 or steps != 50:
        raise ValueError('This protocol requires 4 queries per LR pixel and 50 steps')
    if not 0 <= args.start < args.end <= len(dataset):
        raise ValueError('Invalid shard')
    networks = get_all_models()
    if set(networks) != set(NAMES):
        raise RuntimeError('All four models must load')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(args=vars(args), config=config, methods=args.methods, targets=NAMES,
                    initialization='Full-budget random AP box and uniform physical flow disk; paired seeds',
                    objective='Maximize normalized clean/adversarial query RGB MSE, no transfer/CCD term',
                    schedules='Cosine decay for both modes',
                    flow_update='Native normalized-grid sign step flow_epsilon*cosine; physical L2 projection',
                    mask='Native CAPSTP Adam lr=0.1, betas=(0.5,0.999), eps=1e-8; N(0,0.01^2) logits',
                    queries='Fresh original CAPSTP jittered coordinates each iteration; identical across modes and sources',
                    epsilon_normalized=epsilon, epsilon_rgb=epsilon/2, flow_epsilon=flow_epsilon,
                    lr_psnr='Float RGB [0,1], all pixels, versus clean LR',
                    sr_psnr='Float RGB [0,1], shave=scale, versus same-target clean SR; NO Y conversion',
                    no_distortion_matching=True, input_hashes={},
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    capstp_sha256=hashlib.sha256(Path('CAPSTP.py').read_bytes()).hexdigest())
    for p in sorted(Path('pre-models').glob('*.pth')):
        protocol['input_hashes'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text()) != protocol:
        raise RuntimeError('Output has a different protocol')
    atomic_json(out/'protocol.json', protocol)

    def queries(h, w, seed):
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed)
            coord = build_random_query_coords(utils.make_coord([h, w]).cuda().unsqueeze(0), h, w, query_number)
        cell = torch.ones_like(coord)
        cell[..., 0] /= h
        cell[..., 1] /= w
        return coord, cell

    def prepare(model, name, inp, cell):
        if name == 'lmf':
            feat, rich = model.gen_feats(inp)
            mod = model.gen_modulations(rich, cell)
            if model.mod_input:
                feat = mod[:, model.mod_dim:]
            return dict(feat=feat, mod=mod, inp=inp)
        model.gen_feat(inp)
        if name == 'lte':
            return dict(feat=model.feat, coeff=model.coeff, freqq=model.freqq, inp=inp)
        return dict(feat=model.feat)

    def decode(model, name, state, coord, cell):
        for key, value in state.items():
            setattr(model, key, value)
        if name == 'lmf':
            return model.query_rgb_fast(state['feat'], state['mod'], coord, cell)
        return model.query_rgb(coord, cell)

    def gradient(model, name, image, coord, cell, clean_state):
        inp = image.detach().requires_grad_(True)
        state = prepare(model, name, inp, cell)
        keys = ['coeff', 'freqq', 'inp'] if name == 'lte' else list(state)
        leaves = {k: state[k].detach().requires_grad_(True) for k in keys}
        leaf_state = {k: leaves.get(k, v.detach()) for k, v in state.items()}
        sums = [torch.zeros_like(leaves[k]) for k in keys]
        value = 0.0
        for q in range(0, coord.shape[1], args.chunk):
            c, ce = coord[:, q:q+args.chunk], cell[:, q:q+args.chunk]
            with torch.no_grad():
                clean_pred = decode(model, name, clean_state, c, ce)
            pred = decode(model, name, leaf_state, c, ce)
            loss = (pred-clean_pred).square().sum()/(coord.shape[1]*3)
            partials = torch.autograd.grad(loss, [leaves[k] for k in keys], allow_unused=True)
            for total, partial in zip(sums, partials):
                if partial is not None:
                    total.add_(partial)
            value += float(loss.detach())
        grad = torch.autograd.grad([state[k] for k in keys], inp, grad_outputs=sums)[0]
        return value, grad.detach()

    @torch.no_grad()
    def predict(inp, name, scale):
        model = networks[name]
        h, w = inp.shape[-2:]
        hh, ww = h*scale, w*scale
        coord = utils.make_coord([hh, ww]).cuda().unsqueeze(0)
        cell = torch.ones_like(coord)
        cell[..., 0] *= 2/hh
        cell[..., 1] *= 2/ww
        if name == 'lmf':
            pred = model(inp, coord, cell, bsize=args.chunk)
        else:
            model.gen_feat(inp)
            pred = torch.cat([model.query_rgb(coord[:, q:q+args.chunk], cell[:, q:q+args.chunk])
                              for q in range(0, coord.shape[1], args.chunk)], 1)
        return ((pred.clamp(-1, 1)+1)/2).view(1, hh, ww, 3).permute(0, 3, 1, 2).contiguous()

    def validate():
        reports = []
        x0 = dataset[0]['inp'].unsqueeze(0).cuda()[:, :, :8, :10]*2-1
        c, ce = queries(8, 10, args.seed)
        for name in NAMES:
            model = networks[name]
            if name == 'lmf' and model.cmsr and c.shape[1] > model.max_scale**2*80:
                raise RuntimeError('LMF attack queries would trigger CMSR')
            with torch.no_grad():
                clean = {k:v.detach() for k,v in prepare(model, name, x0, ce).items()}
                reference = model(x0, c, ce)
                adapter = decode(model, name, clean, c, ce)
                forward_error = float((reference-adapter).abs().max())
            image = (x0 + torch.randn_like(x0)*0.01).clamp(-1, 1).requires_grad_(True)
            native_pred = model(image, c, ce)
            loss = (native_pred-reference).square().mean()
            native_grad = torch.autograd.grad(loss, image)[0]
            original_chunk = args.chunk
            args.chunk = 37
            chunk_loss, split_grad = gradient(model, name, image, c, ce, clean)
            args.chunk = original_chunk
            relative = float((native_grad-split_grad).norm()/native_grad.norm().clamp_min(1e-12))
            if forward_error > 1e-5 or relative > 0.002 or abs(float(loss)-chunk_loss)>1e-6:
                raise RuntimeError('Gradient validation failed: '+name)
            reports.append(dict(source=name, forward_max_error=forward_error,
                                relative_gradient_error=relative, native_loss=float(loss), split_loss=chunk_loss))
            print('VALIDATED', reports[-1], flush=True)
        atomic_json(out/'validation.json', reports)

    validate()
    if args.validate_only:
        return

    def collect():
        rows = []
        for path in sorted(out.glob('case_*.json')):
            case = json.loads(path.read_text())
            rows.extend(dict(image=case['image'], source=case['source'], **r) for r in case['metrics'])
        if not rows:
            return
        with (out/'per_image_metrics.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        groups = {}
        for r in rows:
            groups.setdefault((r['source'], r['method'], r['target'], r['scale']), []).append(r)
        with (out/'summary.csv').open('w', newline='') as f:
            fields = ['source','method','target','scale','n','lr_psnr_rgb','sr_psnr_rgb','attack_seconds']
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for key, group in sorted(groups.items()):
                row = dict(zip(fields[:4], key), n=len(group))
                row.update({k: sum(r[k] for r in group)/len(group) for k in fields[5:]})
                writer.writerow(row)

    for i in range(args.start, args.end):
        x0 = dataset[i]['inp'].unsqueeze(0).cuda()*2-1
        h, w = x0.shape[-2:]
        seed = args.seed + i*10000
        scale_wh = x0.new_tensor([w/2, h/2]).view(1,2,1,1)
        yy, xx = torch.meshgrid(torch.linspace(-1,1,h,device='cuda'),
                                torch.linspace(-1,1,w,device='cuda'), indexing='ij')
        grid = torch.stack([xx,yy], -1).unsqueeze(0)
        for name in args.sources:
            path = out/('case_%03d_%s.json' % (i,name))
            if path.exists():
                continue
            source = networks[name]
            coord, cell = queries(h,w,seed+100)
            if name == 'lmf' and source.cmsr and coord.shape[1] > source.max_scale**2*h*w:
                raise RuntimeError('Unexpected LMF CMSR attack branch')
            with torch.no_grad():
                clean_state = {k:v.detach() for k,v in prepare(source,name,x0,cell).items()}
            outputs, audits, traces, times, parameters = {}, {}, {}, {}, {}
            for method in args.methods:
                gen = torch.Generator(device='cuda').manual_seed(seed)
                ap = torch.nn.Parameter(torch.rand(x0.shape, generator=gen, device='cuda')*2-1) if method == 'capstp' else None
                gen.manual_seed(seed)
                rand = torch.rand((1,2,h,w), generator=gen, device='cuda')
                angle, radius = rand[:,0]*2*math.pi-math.pi, rand[:,1].sqrt()
                flow = torch.nn.Parameter(torch.stack([radius*angle.cos(), radius*angle.sin()],1))
                mask_gen = torch.Generator(device='cuda').manual_seed(seed+9001)
                mask = torch.nn.Parameter(torch.randn((1,1,h,w),generator=mask_gen,device='cuda')*.01) if method == 'capstp' else None
                active = [flow] if method == 'stp' else [ap,flow,mask]
                mask_opt = torch.optim.Adam([mask],lr=.1,betas=(.5,.999)) if method == 'capstp' else None

                def construct():
                    warped = F.grid_sample(x0,grid+(flow_epsilon*flow/scale_wh).permute(0,2,3,1),
                                           padding_mode='reflection',align_corners=True)
                    if method == 'stp':
                        return warped.clamp(-1,1)
                    m = mask.sigmoid()
                    return (m*warped+(1-m)*(x0+epsilon*ap)).clamp(-1,1)

                torch.cuda.synchronize()
                started = time.perf_counter()
                trace = []
                for t in range(steps):
                    for p in active:
                        p.grad = None
                    coord,cell = queries(h,w,seed+100+t)
                    image = construct()
                    loss, image_grad = gradient(source,name,image,coord,cell,clean_state)
                    image.backward(-image_grad)
                    norms = [float(p.grad.norm()) if p.grad is not None else 0 for p in active]
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in active):
                        raise RuntimeError('Invalid gradient '+name+' '+method)
                    if t == 0 and not all(n>0 for n in norms):
                        raise RuntimeError('Zero initialization gradient')
                    decay = .5*(1+math.cos(t/steps*math.pi))
                    with torch.no_grad():
                        if method != 'stp':
                            ap.add_(-decay*ap.grad.sign()).clamp_(-1,1)
                        flow.add_(-decay*scale_wh*flow.grad.sign())
                        flow.div_(flow.norm(dim=1,keepdim=True).clamp_min(1))
                    if mask_opt:
                        mask_opt.step()
                    trace.append(dict(iteration=t+1,loss=loss,gradient_norms=norms))
                torch.cuda.synchronize()
                times[method] = time.perf_counter()-started
                with torch.no_grad():
                    adv = construct().detach()
                    outputs[method] = adv
                    ap_fraction = float(ap.abs().max()) if method!='stp' else 0
                    flow_fraction = float(flow.norm(dim=1).max())
                    if max(ap_fraction,flow_fraction)>1.00001 or not torch.isfinite(adv).all():
                        raise RuntimeError('Invalid output/budget')
                    audits[method] = dict(ap_budget_fraction=ap_fraction,flow_budget_fraction=flow_fraction,
                                          mask_mean=float(mask.sigmoid().mean()) if mask_opt else None,
                                          lr_psnr_rgb=float(utils.calc_psnr((adv+1)/2,(x0+1)/2)))
                    parameters[method] = dict(flow=flow.detach().cpu())
                    if method == 'capstp':
                        parameters[method].update(ap=ap.detach().cpu(), mask_logits=mask.detach().cpu())
                traces[method]=trace
                print('OPTIMIZED image=%d source=%s method=%s seconds=%.1f LR-RGB-PSNR=%.4f' %
                      (i,name,method,times[method],audits[method]['lr_psnr_rgb']), flush=True)
            rows = []
            for target in NAMES:
                for scale in args.scales:
                    clean_sr = predict(x0,target,scale)
                    for method,adv in outputs.items():
                        adv_sr = predict(adv,target,scale)
                        if min(clean_sr.shape[-2:])<=2*scale:
                            raise RuntimeError('Image too small for benchmark shave')
                        score = float(utils.calc_psnr(adv_sr[...,scale:-scale,scale:-scale],
                                                       clean_sr[...,scale:-scale,scale:-scale]))
                        rows.append(dict(method=method,target=target,scale=scale,
                                         lr_psnr_rgb=audits[method]['lr_psnr_rgb'],sr_psnr_rgb=score,
                                         attack_seconds=times[method]))
                    del clean_sr,adv_sr
                    print('EVALUATED image=%d source=%s target=%s scale=%d RGB' % (i,name,target,scale),flush=True)
            torch.save(dict(clean=x0.cpu(),adversarial={k:v.cpu() for k,v in outputs.items()},
                            unit_parameters=parameters),out/('case_%03d_%s_inputs.pt'%(i,name)))
            atomic_json(path,dict(image=i,source=name,input_path=str(base.files[i]),shape=[h,w],
                                  query_count=query_number*h*w,metrics=rows,audits=audits,traces=traces))
            collect()
            torch.cuda.empty_cache()
            print('COMPLETED image=%d source=%s'%(i,name),flush=True)
    collect()
    (out/'COMPLETE').write_text('All assigned cases completed.\n')


if __name__ == '__main__':
    main()
