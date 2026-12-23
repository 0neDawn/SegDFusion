# coding: utf-8
import os
import sys
import torch
from time import time
from tensorboardX import SummaryWriter
from datetime import datetime, timedelta
from dino.dino_net import DinoFeaturizer
from model.net import Restormer_Encoder, Restormer_Decoder
import torch.optim as optim
import itertools
from tqdm import tqdm
from util import (
    fusion_loss,
    create_lr_scheduler,
    RGB2YCrCb)
import torch.nn as nn
from device import device
from TaskFusion_dataset import Fusion_dataset
from torch.utils.data import DataLoader
from ablation import seed_all, checkpoint_variant

class TeVTrain:
    def __init__(self, args):
        self.args = args
        self.variant = getattr(args, "variant", "full")
        self.seed = getattr(args, "seed", 42)
        seed_all(self.seed)
        self.DIDF_Encoder = Restormer_Encoder().to(device) 
        self.DIDF_Decoder = Restormer_Decoder().to(device)
        self.net = DinoFeaturizer().to(device)

        self.net.eval()

        self.Fusionloss = fusion_loss()

    def train_step(self, optimizer, lr_scheduler, image_vi, image_ir, region_prior, depth_prior):
        self.DIDF_Encoder.train()
        self.DIDF_Decoder.train()
        l_g_total = 0
        optimizer.zero_grad()

        feature, feature_dino, *_ = self.DIDF_Encoder(
            image_vi, image_ir, region_prior, depth_prior, self.net, variant=self.variant
        )
        data_Fuse, feature_F = self.DIDF_Decoder(feature, feature_dino)

        Y_vi, Cb_vi, Cr_vi = RGB2YCrCb(image_vi)
        loss_ssim, loss_Grad, loss_int = self.Fusionloss(Y_vi, image_ir[:, :1, ...], data_Fuse)
        
        l_g_total = loss_ssim + 10 * loss_Grad + loss_int

        l_g_total.backward()
        lr_fusion = optimizer.param_groups[0]["lr"]
        
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()

        return l_g_total, loss_ssim, loss_Grad, loss_int, lr_fusion
    
    def train(self):
        train_dataset = Fusion_dataset(
            'train',
            ir_path=os.path.join(self.args.data_root, self.args.ir_dir),
            vi_path=os.path.join(self.args.data_root, self.args.vis_dir),
            prior_cache=self.args.prior_cache,
            patch_size=self.args.patch_size,
            require_confidence=self.variant == "mean_depth",
        )
        print("the training dataset is length:{}".format(len(train_dataset)))
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=self.args.workers,
            pin_memory=True,
            drop_last=True)
        ep_iter = len(train_loader)
        if ep_iter == 0:
            raise ValueError("Dataset smaller than one batch with drop_last=True")
        run_config = {k: str(getattr(self.args, k)) for k in
                      ("epoch", "batch_size", "patch_size", "workers", "data_root",
                       "ir_dir", "vis_dir", "prior_cache")}
        run_config["pairs"] = len(train_dataset)
        max_iter = self.args.epoch * ep_iter
        print("Training...iter: {}".format(max_iter))
        optimizer = optim.AdamW(
            [
                {"params": [p for p in self.DIDF_Encoder.parameters() if p.requires_grad], "lr": 1e-4, "name": "enc"},
                {"params": [p for p in self.DIDF_Decoder.parameters() if p.requires_grad], "lr": 1e-4, "name": "dec"},
            ],
            weight_decay=5e-2
        )
        lr_scheduler = create_lr_scheduler(optimizer, ep_iter, self.args.epoch, warmup=True)

        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_dir = os.path.join(self.args.summary_dir, 'Train_Fusion' + current_time)
        with SummaryWriter(summary_dir) as writer:    
            min_l_g_total = float('inf')  
            Allepochs = self.args.epoch
            global_step = 0
            start_epoch = 1
            checkpoint_dir = self.args.savePTH
            if os.path.exists(checkpoint_dir):
                files = os.listdir(checkpoint_dir)
                epochs = [int(f[5:]) for f in files if f.startswith('epoch') and f[5:].isdigit()]
                if epochs:
                    model_save_path = os.path.join(checkpoint_dir, 'epoch{}'.format(max(epochs)), 'best_model.pth')
                    checkpoint = torch.load(model_save_path, map_location='cpu')
                    checkpoint_variant(checkpoint, self.variant)
                    if checkpoint.get("seed") != self.seed or checkpoint.get("run_config") != run_config:
                        raise ValueError("Resume settings differ or metadata missing. Use a fresh --savePTH.")
                    
                    
                    if all(k in checkpoint for k in ["DIDF_Encoder", "DIDF_Decoder"]):
                        self._safe_load_into(self.DIDF_Encoder, checkpoint["DIDF_Encoder"], name="DIDF_Encoder")
                        self._safe_load_into(self.DIDF_Decoder, checkpoint["DIDF_Decoder"], name="DIDF_Decoder")
                    
                    elif "DIDF_Encoder" in checkpoint:
                        print("[resume] 检测到旧 ckpt（包含 'DIDF_Encoder'）。")
                    else:
                        print("[resume] 未找到可识别的模型权重键，跳过模型恢复。")

                    
                    if "optimizer" in checkpoint:
                        optimizer.load_state_dict(checkpoint["optimizer"])
                        
                        for state in optimizer.state.values():
                            for k, v in state.items():
                                if torch.is_tensor(v):
                                    state[k] = v.to(device)

                    if "lr_scheduler" in checkpoint:
                        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])

                    start_epoch   = checkpoint.get("ep", 0) + 1
                    global_step   = checkpoint.get("total_it", 0)
                    min_l_g_total = checkpoint.get("min_l_g_total", min_l_g_total)

                    
                    lr = optimizer.param_groups[0]['lr']
                    print(f'lr_fusion= {lr:.10f}')
                    print('Resuming training from epoch {}'.format(start_epoch))
            
            start = glob_st = time()
            for epoch in range(start_epoch, Allepochs + 1):
                # Align shuffling, worker RNG, crops and augmentation across variants and resumes.
                seed_all(self.seed + epoch)
                data_loader = tqdm(train_loader, file=sys.stdout)
                epoch_loss_sum = 0.0
                epoch_iter_cnt = 0

                for it, (image_vis, image_ir, region_prior, depth_prior, names) in enumerate(data_loader):
                    global_step += 1
                    batch_images_vi = image_vis.to(device)
                    batch_images_ir = image_ir.to(device)

                    total_loss, loss_ssim, loss_Grad, loss_int, lr_fusion = \
                        self.train_step(
                            optimizer, lr_scheduler, batch_images_vi, batch_images_ir,
                            region_prior.to(device), depth_prior.to(device),
                        )


                    tl = float(total_loss.item() if hasattr(total_loss, "item") else total_loss)
                    epoch_loss_sum += tl
                    epoch_iter_cnt += 1

                    data_loader.desc = (
                        "[train epoch {}] loss: {:.3f} loss_ssim: {:.3f}  grad loss: {:.3f} loss_int: {:.3f} "
                        "lr: {:.6f}"
                    ).format(epoch, total_loss, loss_ssim, loss_Grad, loss_int, lr_fusion)


                end = time()
                training_time, glob_t_intv = end - start, end - glob_st
                eta = int((Allepochs * len(train_loader) - global_step) * (glob_t_intv / max(global_step, 1)))
                eta = str(timedelta(seconds=eta))
                print(f'Still need {eta}')
                start = time()

                
                epoch_loss_avg = epoch_loss_sum / max(epoch_iter_cnt, 1)

                
                if epoch_loss_avg < 0:
                    print(f'[epoch {epoch}] Invalid loss, skipping update and model save.')
                    improved = False
                else:
                    improved = epoch_loss_avg < min_l_g_total
                    if improved:
                        min_l_g_total = epoch_loss_avg

                print(f'[epoch {epoch}] avg_total_loss={epoch_loss_avg:.6f} | best(min_l_g_total)={min_l_g_total:.6f} | improved={improved}')


                if epoch > 90:
                    if improved or epoch == Allepochs:
                        print('Saving improved or final epoch...')
                        epoch_folder = os.path.join(self.args.savePTH, f'epoch{epoch}')
                        os.makedirs(epoch_folder, exist_ok=True)
                        save_file = {
                            "variant": self.variant, "seed": self.seed, "run_config": run_config,
                            "DIDF_Encoder": self.DIDF_Encoder.state_dict(),
                            "DIDF_Decoder": self.DIDF_Decoder.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "lr_scheduler": lr_scheduler.state_dict(),
                            "ep": epoch,
                            "total_it": global_step,
                            "min_l_g_total": min_l_g_total
                        }
                        torch.save(save_file, os.path.join(epoch_folder, "best_model.pth"))
                        print(f'Epoch {epoch}/{Allepochs}, Model saved at {epoch_folder}, min_l_g_total: {min_l_g_total:.6f}')
                    else:
                        print(f'Model not saved (epoch>{90}). epoch_avg_loss: {epoch_loss_avg:.6f}, best: {min_l_g_total:.6f}')
                else:
                    print(f'Skip saving before or at epoch 90. (epoch={epoch})')
                    if epoch == Allepochs and Allepochs <= 90:
                        print('Saving final epoch...')
                        epoch_folder = os.path.join(self.args.savePTH, f'epoch{epoch}')
                        os.makedirs(epoch_folder, exist_ok=True)
                        save_file = {
                            "variant": self.variant, "seed": self.seed, "run_config": run_config,
                            "DIDF_Encoder": self.DIDF_Encoder.state_dict(),
                            "DIDF_Decoder": self.DIDF_Decoder.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "lr_scheduler": lr_scheduler.state_dict(),
                            "ep": epoch,
                            "total_it": global_step,
                            "min_l_g_total": min_l_g_total
                        }
                        torch.save(save_file, os.path.join(epoch_folder, "best_model.pth"))
                        print(f'Epoch {epoch}/{Allepochs}, Model saved at {epoch_folder}, min_l_g_total: {min_l_g_total:.6f}')

                       
    def _safe_load_into(self, model, src_sd, name="model"):
        dst_sd = model.state_dict()

        model_has_module = any(k.startswith("module.") for k in dst_sd.keys())
        ckpt_has_module  = any(k.startswith("module.") for k in src_sd.keys())
        if model_has_module and not ckpt_has_module:
            src_sd = {f"module.{k}": v for k, v in src_sd.items()}
        elif (not model_has_module) and ckpt_has_module:
            src_sd = {k.replace("module.", "", 1): v for k, v in src_sd.items()}

        loaded, skipped = 0, []
        for k, v in src_sd.items():
            if k in dst_sd:
                if dst_sd[k].shape == v.shape:
                    dst_sd[k].copy_(v)
                    loaded += 1
                else:
                    skipped.append((k, tuple(dst_sd[k].shape), tuple(v.shape)))

        model.load_state_dict(dst_sd)
        print(f"[resume] {name}: loaded={loaded}, skipped={len(skipped)}")
        if skipped:
            print("  shape-mismatch keys (first 8):",
                [f"{k}: model{ms} <- ckpt{cs}" for k, ms, cs in skipped[:8]])


