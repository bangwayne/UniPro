import copy
import json
import logging
import os
import sys
from datetime import datetime, timedelta

import hydra
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf
from tensorboardX import SummaryWriter
from tqdm import tqdm

from unipro.Trainwrapper import UniProTrainWrapper
from unipro.data_mapper.propagation_data_utils import get_propagation_loader
from unipro.data_mapper.train_data_utils import get_loader
from utils.lr_scheduler import LinearWarmupCosineAnnealingLR


def set_seed(seed):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cleanup():
    try:
        torch.distributed.destroy_process_group()
    except Exception:
        pass
    sys.exit(0)


def setup_logger(name="train_logger", save_dir=None, filename=None, level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        if filename is None:
            filename = f"train_{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
        file_path = os.path.join(save_dir, filename)
        file_handler = logging.FileHandler(file_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    root = logging.getLogger()
    if root.hasHandlers():
        root.handlers.clear()
    root.setLevel(level)
    root.addHandler(console_handler)
    if save_dir is not None:
        root.addHandler(file_handler)
    logger.propagate = False

    return logger


def build_aux_2d_loader(cfg):
    aux_cfg = copy.deepcopy(cfg)
    aux_cfg.training.batch_size = int(
        getattr(cfg.training, "stage2_aux_batch_size", max(1, int(cfg.training.stage2_batch_size)))
    )
    return get_loader(aux_cfg)


def build_prop_loader(cfg):
    return get_propagation_loader(
        cfg,
        mode="train",
        batch_size=int(getattr(cfg.training, "stage2_batch_size", 1)),
        num_workers=int(getattr(cfg.training, "num_workers", 2)),
        pin_memory=True,
    )


def _set_epoch_if_possible(loader, epoch):
    sampler = getattr(loader, "sampler", None)
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)


def muti_gpu_train_epoch(
    cfg,
    model,
    aux_loader,
    prop_loader,
    optimizer,
    scheduler,
    scaler,
    writer,
    epoch,
    rank,
    gpu,
    train_iter_num,
):
    logger = logging.getLogger(f"rank{rank}_logger")
    epoch_loss = 0.0
    loss_sums = {}
    use_amp = bool(getattr(cfg.training, "use_amp", False))
    debug_mode = bool(getattr(cfg.training, "debug_mode", False))
    use_aux = bool(getattr(cfg.training, "stage2_enable_aux_2d", True))
    aux_every = max(1, int(getattr(cfg.training, "stage2_aux_every_n_steps", 1)))
    total_steps = len(prop_loader)

    _set_epoch_if_possible(prop_loader, epoch)
    if use_aux and aux_loader is not None:
        _set_epoch_if_possible(aux_loader, epoch)
        aux_iter = iter(aux_loader)
    else:
        aux_iter = None

    if rank == 0:
        epoch_iterator = tqdm(prop_loader, desc=f"[RANK {rank}: GPU {gpu}]", dynamic_ncols=True)
    else:
        epoch_iterator = prop_loader

    logger.info(f"[EPOCH {epoch} START] rank={rank} gpu={gpu} total_steps={total_steps} time={datetime.now().strftime('%H:%M:%S')}")
    model.train()

    for step, prop_batch in enumerate(epoch_iterator):
        if isinstance(prop_batch, dict):
            prop_batch = dict(prop_batch)
            prop_batch["epoch"] = epoch

        aux_batch = None
        if use_aux and aux_iter is not None and step % aux_every == 0:
            try:
                aux_batch = next(aux_iter)
            except StopIteration:
                aux_iter = iter(aux_loader)
                aux_batch = next(aux_iter)
            if isinstance(aux_batch, (list, tuple)):
                for batch_data in aux_batch:
                    if isinstance(batch_data, dict):
                        batch_data["epoch"] = epoch

        batch = {
            "stage2_mode": "mixed",
            "epoch": epoch,
            "propagation_batch": prop_batch,
            "aux_2d_batch": aux_batch,
        }

        optimizer.zero_grad()
        nan_detected = False

        try:
            if use_amp:
                with torch.cuda.amp.autocast():
                    loss_dict = model(batch)
                losses = sum(loss_dict.values())
                nan_keys = [k for k, v in loss_dict.items() if torch.isnan(v).any() or torch.isinf(v).any()]
                nan_detected = bool(nan_keys) or bool(torch.isnan(losses).any()) or bool(torch.isinf(losses).any())
                if nan_detected:
                    logger.warning(f"[NaN skip] epoch={epoch} step={train_iter_num} keys={nan_keys or 'total'}; zeroing for DDP sync")
                    losses = torch.nan_to_num(losses, nan=0.0, posinf=0.0, neginf=0.0)
                zero_keys = [k for k, v in loss_dict.items() if float(v.detach().item()) == 0.0]
                if zero_keys:
                    loss_detail = {k: f"{float(v.detach().item()):.6f}" for k, v in loss_dict.items()}
                    logger.warning(f"[ZERO LOSS] epoch={epoch} step={train_iter_num} zero_keys={zero_keys} all={loss_detail}")
                scaler.scale(losses).backward()
                if not nan_detected:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
            else:
                loss_dict = model(batch)
                losses = sum(loss_dict.values())
                nan_keys = [k for k, v in loss_dict.items() if torch.isnan(v).any() or torch.isinf(v).any()]
                nan_detected = bool(nan_keys) or bool(torch.isnan(losses).any()) or bool(torch.isinf(losses).any())
                if nan_detected:
                    logger.warning(f"[NaN skip] epoch={epoch} step={train_iter_num} keys={nan_keys or 'total'}; zeroing for DDP sync")
                    losses = torch.nan_to_num(losses, nan=0.0, posinf=0.0, neginf=0.0)
                zero_keys = [k for k, v in loss_dict.items() if float(v.detach().item()) == 0.0]
                if zero_keys:
                    loss_detail = {k: f"{float(v.detach().item()):.6f}" for k, v in loss_dict.items()}
                    logger.warning(f"[ZERO LOSS] epoch={epoch} step={train_iter_num} zero_keys={zero_keys} all={loss_detail}")
                losses.backward()
                if not nan_detected:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
        except RuntimeError as e:
            err_msg = str(e)[:300]
            if debug_mode and prop_batch is not None:
                data_names = prop_batch.get("data_names", "?") if isinstance(prop_batch, dict) else "?"
                file_names = prop_batch.get("file_names", "?") if isinstance(prop_batch, dict) else "?"
                logger.error(f"[step error] epoch={epoch} step={train_iter_num} data={data_names} files={file_names}: {err_msg}")
            else:
                logger.error(f"[step error] epoch={epoch} step={train_iter_num}: {err_msg}")
            optimizer.zero_grad()
            train_iter_num += 1
            continue

        if not nan_detected:
            for key, value in loss_dict.items():
                loss_sums[key] = loss_sums.get(key, 0.0) + float(value.detach().item())

        if train_iter_num % 200 == 0 and not nan_detected:
            groups = {}
            for key, val in sorted(loss_dict.items()):
                prefix = key.rsplit("_loss_", 1)[0] if "_loss_" in key else "other"
                groups.setdefault(prefix, []).append(f"{key}={val.item():.4f}")
            lines = [f"[EPOCH {epoch}] [RANK {rank}] [ITER {train_iter_num}/{total_steps}] total={losses.item():.6f} time={datetime.now().strftime('%H:%M:%S')}"]
            for prefix, entries in sorted(groups.items()):
                lines.append(f"  [{prefix}] {' | '.join(entries)}")
            logger.info("\n".join(lines))
            if rank == 0:
                print("\n".join(lines))

        train_iter_num += 1
        if not nan_detected:
            epoch_loss += losses.item()

    scheduler.step()
    logger.info(f"[EPOCH {epoch} DONE] rank={rank} gpu={gpu} local_loss={epoch_loss/(total_steps+1e-12):.6f} time={datetime.now().strftime('%H:%M:%S')}")

    try:
        epoch_loss_tensor = torch.tensor(epoch_loss).to(gpu)
        dist.all_reduce(epoch_loss_tensor, op=dist.ReduceOp.SUM)
        epoch_loss = epoch_loss_tensor.item() / dist.get_world_size()
    except Exception as e:
        logger.warning(f"[all_reduce] epoch_loss failed: {str(e)[:200]}; using local value")

    logger.info(f"[LOSS KEYS] epoch={epoch} rank={rank} keys={sorted(loss_sums.keys())}")
    loss_avgs = {}
    try:
        all_keys_list = [None] * dist.get_world_size()
        dist.all_gather_object(all_keys_list, set(loss_sums.keys()))
        union_keys = sorted(set().union(*all_keys_list))
    except Exception:
        union_keys = sorted(loss_sums.keys())
    for key in union_keys:
        total = loss_sums.get(key, 0.0)
        try:
            total_tensor = torch.tensor(total).to(gpu)
            dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
            avg = total_tensor.item() / dist.get_world_size()
        except Exception:
            avg = total
        loss_avgs[key] = avg / (len(prop_loader) + 1e-12)

    epoch_loss /= len(prop_loader) + 1e-12

    logger.info(f"[EPOCH {epoch} REDUCED] rank={rank} gpu={gpu} avg_loss={epoch_loss:.6f} lr={scheduler.get_lr()[0]:.2e}")

    if rank == 0:
        writer.add_scalar("train/loss", epoch_loss, epoch)
        writer.add_scalar("train/lr", scheduler.get_lr(), epoch)
        for key, avg in loss_avgs.items():
            writer.add_scalar(f"train/{key}", avg, epoch)
            logger.info(f"[EPOCH {epoch}] {key}: {avg:.6f}")

    return epoch_loss, train_iter_num


def muti_gpu_main_worker(gpu, ngpus_per_node, cfg):
    node_rank = int(cfg.training.node_rank)
    rank = node_rank * ngpus_per_node + gpu
    world_size = ngpus_per_node * cfg.training.num_nodes

    torch.cuda.set_device(gpu)
    log_dir = os.path.join(cfg.training.model_save_path, "logs")
    logger = setup_logger(name=f"rank{rank}_logger", save_dir=log_dir, filename=f"train_rank{rank}.log", level=logging.DEBUG)

    torch.distributed.init_process_group(
        backend="nccl",
        init_method=cfg.training.init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=1800),
    )

    model = UniProTrainWrapper(cfg).to(gpu)
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[gpu],
        output_device=gpu,
        gradient_as_bucket_view=True,
        find_unused_parameters=True,
        bucket_cap_mb=cfg.training.bucket_cap_md,
        broadcast_buffers=False,
    )

    cfg_solver = cfg.stage2_solver
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg_solver.base_lr,
        weight_decay=cfg_solver.weight_decay,
    )
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer,
        warmup_epochs=cfg_solver.warmup_epochs,
        max_epochs=cfg.training.stage2_epochs,
        eta_min=cfg_solver.end_lr_ratio * cfg_solver.base_lr,
    )

    use_amp = bool(getattr(cfg.training, "use_amp", False))
    scaler = torch.cuda.amp.GradScaler(init_scale=2**13) if use_amp else None

    aux_loader = build_aux_2d_loader(cfg) if getattr(cfg.training, "stage2_enable_aux_2d", True) else None
    prop_loader = build_prop_loader(cfg)

    start_epoch = 0
    train_iter_num = 0

    stage2_resume = getattr(cfg.training, "stage2_resume", None)
    stage1_pretrained = getattr(cfg.training, "stage1_pretrained", None) or getattr(cfg.training, "resume", None)

    if stage2_resume and os.path.isfile(stage2_resume):
        if rank == 0:
            logger.info(f"=> loading stage2 checkpoint '{stage2_resume}'")
        loc = f"cuda:{gpu}"
        checkpoint = torch.load(stage2_resume, map_location=loc)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        train_iter_num = checkpoint.get("iter_num", 0)
        del checkpoint
    elif stage1_pretrained and os.path.isfile(stage1_pretrained):
        if rank == 0:
            logger.info(f"=> loading stage1 weights '{stage1_pretrained}'")
        loc = f"cuda:{gpu}"
        checkpoint = torch.load(stage1_pretrained, map_location=loc)
        state_dict = checkpoint.get("model", checkpoint)
        model.load_state_dict(state_dict, strict=False)
        del checkpoint, state_dict

    if rank == 0:
        writer = SummaryWriter(log_dir="./tb_log/" + cfg.training.run_id)
    else:
        writer = None

    os.makedirs(cfg.training.model_save_path, exist_ok=True)

    for epoch in range(start_epoch, int(cfg.training.stage2_epochs)):
        try:
            epoch_loss, train_iter_num = muti_gpu_train_epoch(
                cfg,
                model,
                aux_loader,
                prop_loader,
                optimizer,
                scheduler,
                scaler,
                writer,
                epoch,
                rank,
                gpu,
                train_iter_num,
            )
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            logger.error(f"[epoch {epoch}] fatal error on rank {rank}: {str(e)[:500]}\n{tb[:2000]}")
            cleanup()
            return

        logger.info(f"Time: {datetime.now().strftime('%Y%m%d-%H%M')}, Epoch: {epoch}, Loss: {epoch_loss}")

        if rank == 0 and epoch == 2:
            cfg_save_path = os.path.join(cfg.training.model_save_path, "config.json")
            with open(cfg_save_path, "w") as cfg_file:
                json.dump(OmegaConf.to_container(cfg, resolve=True), cfg_file, indent=4)

        if rank == 0 and epoch >= 0:
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "scheduler": scheduler.state_dict(),
                "iter_num": train_iter_num,
            }
            if scaler is not None:
                checkpoint["scaler"] = scaler.state_dict()
            torch.save(checkpoint, os.path.join(cfg.training.model_save_path, "latest_moe_model.pth"))
            logger.info(f"[CHECKPOINT] epoch={epoch} saved to {cfg.training.model_save_path}")

        if rank == 0 and epoch % 5 == 0 and epoch > 0:
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "scheduler": scheduler.state_dict(),
                "iter_num": train_iter_num,
            }
            if scaler is not None:
                checkpoint["scaler"] = scaler.state_dict()
            torch.save(checkpoint, os.path.join(cfg.training.model_save_path, f"epoch_{epoch}_moe_model.pth"))

        logger.info(f"[BARRIER] epoch={epoch} rank={rank} waiting at barrier time={datetime.now().strftime('%H:%M:%S')}")
        try:
            torch.distributed.barrier()
            logger.info(f"[BARRIER] epoch={epoch} rank={rank} passed barrier time={datetime.now().strftime('%H:%M:%S')}")
        except Exception as e:
            logger.warning(f"[BARRIER ERROR] epoch {epoch} rank {rank}: {str(e)[:200]}")


@hydra.main(
    config_path="unipro/config",
    config_name="train_config.yaml",
    version_base="1.3",
)
def main(cfg: DictConfig):
    set_seed(2025)

    cfg.training.run_id = datetime.now().strftime("%Y%m%d-%H%M")
    cfg.training.model_save_path = os.path.join(
        cfg.training.work_dir, cfg.training.run_id + "_stage2"
    )

    log_dir = os.path.join(cfg.training.model_save_path, "logs")
    logger = setup_logger(save_dir=log_dir)
    logger.info("Stage 2 mixed logger initialized.")

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(cfg.training.port)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, cfg.training.gpus))
    ngpus_per_node = len(cfg.training.gpus)
    cfg.training.ngpus = ngpus_per_node

    print(f"Spawning {ngpus_per_node} processes for Stage 2 mixed training")
    mp.set_start_method("spawn", force=True)
    mp.spawn(muti_gpu_main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, cfg))


if __name__ == "__main__":
    main()
    sys.exit(0)
