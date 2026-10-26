#!/usr/bin/env python3
"""Three-stage training for Bloom dual-branch middle-state KT.

A: Train clean KT. B: Train ability-only. C: freeze both and train only ACA.
The test_window is NEVER consulted until A/B/C are selected on validation.
Progress, checkpoints, manifest, and component diagnostics are saved.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, log_loss
from torch.optim import Adam
from torch.utils.data import DataLoader
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **kw): return x

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def _package(name, directory):
    if name not in sys.modules:
        m = types.ModuleType(name)
        m.__path__ = [str(directory)]
        m.__package__ = name
        sys.modules[name] = m


def get_pykt_dataset():
    _package('pykt', ROOT / 'pykt')
    _package('pykt.datasets', ROOT / 'pykt' / 'datasets')
    from pykt.datasets.que_data_loader import KTQueDataset
    return KTQueDataset


def import_local_module(path):
    spec = importlib.util.spec_from_file_location(path.stem + '_local', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Could not load {path}')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--dataset_name', default='xes3g5m_peiyou')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--eval_batch', type=int, default=256)
    p.add_argument('--max_epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--min_delta', type=float, default=0.001)
    p.add_argument('--lr_kt', type=float, default=0.002)
    p.add_argument('--lr_ability', type=float, default=0.001)
    p.add_argument('--lr_aca', type=float, default=0.001)
    p.add_argument('--ability_hidden_size', type=int, default=8)
    p.add_argument('--support_tau', type=float, default=16.0)
    p.add_argument('--fusion_scale', type=float, default=0.5)
    p.add_argument('--n_blocks', type=int, default=4)
    p.add_argument('--d_model', type=int, default=64)
    p.add_argument('--d_ff', type=int, default=256)
    p.add_argument('--num_attn_heads', type=int, default=8)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--bf', type=float, default=0.9)
    p.add_argument('--kq_same', type=int, default=1)
    p.add_argument('--final_fc_dim', type=int, default=512)
    p.add_argument('--final_fc_dim2', type=int, default=256)
    p.add_argument('--maxlen', type=int, default=0, help='0 means use dataset config maxlen')
    p.add_argument('--expected_test_n', type=int, default=1099197)
    p.add_argument('--tf32', type=int, default=1)
    p.add_argument('--smoke', action='store_true', help='A/B/C 2 batches per split, no test; not valid metrics')
    p.add_argument('--no_progress', action='store_true')
    return p.parse_args()


def setup_logger(root):
    logger = logging.getLogger('bloom_dualbranch_v2')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(root/'run.log', encoding='utf8')):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def seed_all(seed, tf32):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
        torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.set_num_threads(4)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def config_loaders(args):
    Dataset = get_pykt_dataset()
    cfg_file = ROOT / 'configs' / 'data_config.json'
    cfg = json.loads(cfg_file.read_text(encoding='utf8'))[args.dataset_name]
    raw_dp = Path(cfg['dpath'])
    candidates = [raw_dp] if raw_dp.is_absolute() else [HERE / raw_dp, ROOT / raw_dp, Path.cwd() / raw_dp]
    dp = next((p.resolve() for p in candidates if p.is_dir()), None)
    if dp is None:
        raise FileNotFoundError(f'Dataset dpath {raw_dp} not found; checked {candidates}')
    train_file = dp / cfg['train_valid_file_quelevel']
    test_file = dp / cfg['test_window_file_quelevel']
    for file in (train_file, test_file):
        if not file.exists():
            raise FileNotFoundError(file)
    folds = set(int(x) for x in cfg['folds'])
    if args.fold not in folds:
        raise ValueError(f'fold={args.fold} absent from {sorted(folds)}')
    basic = (cfg['input_type'], cfg['num_c'], cfg['max_concepts'])
    splits = {
        'train': Dataset(str(train_file), basic[0], folds-{args.fold}, *basic[1:]),
        'valid': Dataset(str(train_file), basic[0], {args.fold}, *basic[1:]),
        'test': Dataset(str(test_file), basic[0], {-1}, *basic[1:]),
    }
    scored = int(splits['test'].dori['smasks'].sum().item())
    if args.expected_test_n and scored != args.expected_test_n:
        raise RuntimeError(f'test_window scored count {scored}, expected {args.expected_test_n}')
    loaders = {
        name: DataLoader(ds, batch_size=args.batch if name=='train' else args.eval_batch,
                         shuffle=name=='train', num_workers=0, pin_memory=torch.cuda.is_available())
        for name, ds in splits.items()
    }
    return cfg, dp, train_file, test_file, splits, loaders, scored


def unpack(batch, device, full_mask_fn):
    q = torch.cat((batch['qseqs'][:,:1],batch['shft_qseqs']), dim=1).long().to(device)
    c = torch.cat((batch['cseqs'][:,:1],batch['shft_cseqs']), dim=1).long().to(device)
    r = torch.cat((batch['rseqs'][:,:1],batch['shft_rseqs']), dim=1).long().to(device)
    valid = batch['masks'].bool().to(device)
    scored = batch['smasks'].bool().to(device)
    y = batch['shft_rseqs'].float().to(device)
    if (scored & ~valid).any():
        raise RuntimeError('Scored positions outside pyKT valid mask')
    mask = full_mask_fn(valid,q)
    return q,c,r,scored,y,mask


def scores(y,p):
    return {'auc':float(roc_auc_score(y,p)),
            'logloss':float(log_loss(y,np.clip(p,1e-7,1-1e-7))),
            'scored_n':int(y.size)}


def count_parameters(model):
    return {'total':sum(p.numel() for p in model.parameters()),
            'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad)}


def run_epoch(stage, model, dl, device, full_mask_fn, *, optimizer=None, max_batches=0, disable_progress=False):
    training = optimizer is not None
    model.train(training)
    if stage=='C':
        # A/B remain deterministic when frozen, even though C trains its ACA.
        model.backbone.eval()
        model.ability.eval()
    total_loss = 0.0
    total_n = 0
    ys, ps = [], []
    cond_norm = 0.0
    abs_ability = np.zeros(6, dtype=np.float64)
    abs_match = np.zeros(6, dtype=np.float64)
    mean_support = np.zeros(6, dtype=np.float64)
    n_diag = 0
    start = time.monotonic()
    nb = 0
    bar = tqdm(dl, desc=f'{stage} {"train" if training else "eval"}', leave=False,
               dynamic_ncols=True, disable=disable_progress)
    for batch in bar:
        q,c,r,scored,y,ev = unpack(batch,device,full_mask_fn)
        if not bool(scored.any()):
            continue
        nb += 1
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            if stage=='A':
                logits_all = model(q,c,r)
                state = None
                condition = None
            elif stage=='B':
                logits_all,state = model(q,r,ev)
                condition = None
            else:
                logits_all,state,condition = model(q,c,r,ev)
            logits = logits_all[:,1:][scored]
            loss = F.binary_cross_entropy_with_logits(logits,y[scored])
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.0)
                optimizer.step()
        n = int(scored.sum())
        total_loss += float(loss.detach())*n
        total_n += n
        if not training:
            ys.append(y[scored].detach().cpu().numpy().astype(np.uint8))
            ps.append(torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32))
            if state is not None:
                a = state['ability'][:,1:][scored].detach().abs().sum(dim=0).cpu().numpy()
                m = state['matched'][:,1:][scored].detach().abs().sum(dim=0).cpu().numpy()
                s = state['support'][:,1:][scored].detach().sum(dim=0).cpu().numpy()
                abs_ability += a; abs_match += m; mean_support += s; n_diag += n
            if condition is not None:
                cond_norm += float(condition[:,1:][scored].detach().norm(dim=-1).sum().cpu())
        if hasattr(bar, 'set_postfix'):
            bar.set_postfix(loss=f'{loss.item():.4f}',scored=total_n)
        if max_batches and nb >= max_batches:
            break
    sec = time.monotonic()-start
    result = {'mean_loss':total_loss/max(total_n,1),'scored_n':total_n,
              'seconds':round(sec,2), 'batches_per_second':round(nb/max(sec,1e-9),3)}
    if not training and total_n:
        result.update(scores(np.concatenate(ys),np.concatenate(ps)))
        if n_diag:
            result['ability_diagnostics']={
                'mean_abs_state':(abs_ability/n_diag).tolist(),
                'mean_abs_matching':(abs_match/n_diag).tolist(),
                'mean_support':(mean_support/n_diag).tolist(),
            }
        if condition is not None:
            result['mean_condition_l2'] = cond_norm/max(total_n,1)
    return result


def fit(stage, model, loaders, device, args, out, logger, mask_fn, lr):
    folder = out / stage
    folder.mkdir()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError('No trainable parameters')
    opt = Adam(params, lr=lr)
    best = -1.0
    stop_reference = -1.0
    stale = 0
    best_epoch = 0
    history = []
    epochs = 1 if args.smoke else args.max_epochs
    for epoch in range(1,epochs+1):
        train = run_epoch(stage,model,loaders['train'],device,mask_fn,optimizer=opt,
                          max_batches=2 if args.smoke else 0,disable_progress=args.no_progress)
        valid = run_epoch(stage,model,loaders['valid'],device,mask_fn,
                          max_batches=2 if args.smoke else 0,disable_progress=args.no_progress)
        history.append({'epoch':epoch, 'train':train, 'valid':valid})
        logger.info('%s ep=%03d train_loss=%.6f valid_auc=%.6f valid_logloss=%.6f train_s=%.1f valid_s=%.1f valid_b/s=%.2f',
                    stage,epoch,train['mean_loss'],valid['auc'],valid['logloss'],train['seconds'],valid['seconds'],valid['batches_per_second'])
        if 'ability_diagnostics' in valid:
            logger.info('%s ability_diag=%s',stage,json.dumps(valid['ability_diagnostics']))
        if 'mean_condition_l2' in valid:
            logger.info('C condition_l2=%.7f',valid['mean_condition_l2'])
        if valid['auc']>best:
            best=valid['auc'];best_epoch=epoch
            torch.save({'build':'BLOOM_DUALBRANCH_MIDDLE_V2_20261020', 'stage':stage,
                        'epoch':epoch,'model':model.state_dict()},folder/'best.pt')
        if valid['auc']>stop_reference+args.min_delta:
            stop_reference=valid['auc'];stale=0
        else:
            stale+=1
        if stale>=args.patience:
            logger.info('%s early stop ep=%d',stage,epoch)
            break
    (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    obj=torch.load(folder/'best.pt',map_location=device,weights_only=True)
    if obj.get('stage')!=stage:
        raise RuntimeError(f'Checkpoint mismatch {stage}')
    model.load_state_dict(obj['model'],strict=True)
    (folder/'selection.json').write_text(json.dumps({'best_epoch':best_epoch,'best_valid_auc':best,
        'params':count_parameters(model)},indent=2),encoding='utf8')
    return model


def main():
    args=parse_args()
    out=Path(args.output)
    if not out.is_absolute():
        out=ROOT/out
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing results: {out}')
    out.mkdir(parents=True)
    logger=setup_logger(out)
    seed_all(args.seed,args.tf32)
    model_path=ROOT/'pykt'/'models'/'bloom_dualbranch_middle_v2.py'
    mod=import_local_module(model_path)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cfg,dp,train_file,test_file,datasets,loaders,test_n=config_loaders(args)
    profile_path=dp/'question_bloom6_profile.pt'
    if not profile_path.exists():
        raise FileNotFoundError(profile_path)
    nblocks=args.n_blocks
    maxlen=args.maxlen if args.maxlen>0 else int(cfg.get('maxlen',200))
    kt_args=dict(num_q=int(cfg['num_q']),num_c=int(cfg['num_c']), d_model=args.d_model,n_blocks=nblocks,
        dropout=args.dropout,d_ff=args.d_ff,seq_len=maxlen,
        kq_same=args.kq_same,num_attn_heads=args.num_attn_heads,history_focus_decay=args.bf,
        final_fc_dim=args.final_fc_dim,final_fc_dim2=args.final_fc_dim2)
    manifest={'build':mod.BUILD,'args':vars(args),'hardware':{'device':device,
        'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'torch':torch.__version__},
        'files':{'model_sha256':sha256_file(model_path),'profile_sha256':sha256_file(profile_path),
            'data_config':str(ROOT/'configs'/'data_config.json'),'train':str(train_file),'test':str(test_file)},
        'data':{'train_sequences':len(datasets['train']),'valid_sequences':len(datasets['valid']),
            'test_sequences':len(datasets['test']),'test_window_scored_n':test_n},
        'notes':['This is an independently implemented clean historical-attention KT, not exact original DenoiseKT.',
                 'Stage B ability states have no six-dimensional ground-truth supervision.',
                 'Exposure support is heuristic, not calibrated posterior certainty.',
                 'Stage C freezes A and B; only ACA is optimized.',
                 'No test result is consulted until all three validation selections finish.']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    logger.info('BUILD %s | device %s | data %s | test_window_n=%d',mod.BUILD,device,args.dataset_name,test_n)

    ref=mod.ReferenceKTModel(**kt_args).to(device)
    logger.info('A start parameters %s', count_parameters(ref))
    ref=fit('A',ref,loaders,device,args,out,logger,mod.full_event_mask,args.lr_kt)

    # Independent ability training. Re-seed without modifying the saved A model.
    seed_all(args.seed+1000,args.tf32)
    ability=mod.AbilityOnlyModel(profile_path=profile_path,num_q=int(cfg['num_q']),
                                 hidden_size=args.ability_hidden_size,support_tau=args.support_tau).to(device)
    logger.info('B start parameters %s',count_parameters(ability))
    ability=fit('B',ability,loaders,device,args,out,logger,mod.full_event_mask,args.lr_ability)

    # C: EXACT Stage A & B state restoration, no second KT training.
    seed_all(args.seed+2000,args.tf32)
    fusion=mod.DualBranchMiddleFusionKT(profile_path=profile_path,num_q=int(cfg['num_q']),
        hidden_size=args.ability_hidden_size,support_tau=args.support_tau,
        fusion_scale=args.fusion_scale,**{k:v for k,v in kt_args.items() if k!='num_q'}).to(device)
    fusion.backbone.load_state_dict(ref.backbone.state_dict(), strict=True)
    fusion.ability.load_state_dict(ability.tracker.state_dict(), strict=True)
    for module in (fusion.backbone,fusion.ability):
        module.requires_grad_(False)
        module.eval()
    logger.info('C start parameters %s (frozen A+B, ACA only)',count_parameters(fusion))
    fusion=fit('C',fusion,loaders,device,args,out,logger,mod.full_event_mask,args.lr_aca)

    if args.smoke:
        (out/'SMOKE_ONLY').write_text('A/B/C two-batch synthetic-protocol check; no test_window result.\n')
        logger.info('SMOKE COMPLETE. No test evaluated.')
        return

    # Only now: evaluate the held-out test split exactly once per selected model.
    logger.info('FINAL TEST begins: A, B, C checkpoints already validation-selected')
    test_results={}
    for stage,model in [('A',ref),('B',ability),('C',fusion)]:
        result=run_epoch(stage,model,loaders['test'],device,mod.full_event_mask,
                         disable_progress=args.no_progress)
        if result['scored_n']!=test_n:
            raise RuntimeError(f'{stage} test scored {result["scored_n"]} != {test_n}')
        test_results[stage]=result
        (out/stage/'test_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        logger.info('TEST %s auc=%.9f logloss=%.9f scored=%d',stage,result['auc'],result['logloss'],result['scored_n'])
    comparison={'test_window':test_results,
                'delta_C_minus_A_auc':test_results['C']['auc']-test_results['A']['auc'],
                'delta_C_minus_A_logloss':test_results['C']['logloss']-test_results['A']['logloss'],
                'selection':'validation only'}
    (out/'comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf8')
    (out/'COMPLETE').write_text('All stages and held-out test complete.\n',encoding='utf8')
    logger.info('COMPLETE delta AUC %.9f delta logloss %.9f',comparison['delta_C_minus_A_auc'],comparison['delta_C_minus_A_logloss'])


if __name__=='__main__':
    main()