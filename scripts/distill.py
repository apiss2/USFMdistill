"""Distillation entrypoint: uv run python scripts/distill.py student=resnet50 ..."""
import sys
import time
from pathlib import Path

import lightning as L
from hydra import compose, initialize_config_dir
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from usfmdistill.data.masking import BlockMaskGenerator
from usfmdistill.data.multicrop import DistillCollate, MultiCropTransform
from usfmdistill.data.transforms import train_transform
from usfmdistill.data.unlabeled import UnlabeledManifestDataset, make_loader
from usfmdistill.distill.module import DistillModule, batch_size
from usfmdistill.utils.seed import seed_everything


class Throughput(L.Callback):
    """Prints img/s (after 10 warmup steps) and peak GPU memory at the end of training."""

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        import torch
        if trainer.global_step == 10:
            torch.cuda.synchronize()
            self.t0, self.n = time.time(), 0
        elif trainer.global_step > 10:
            self.n += batch_size(batch)

    def on_train_end(self, trainer, pl_module):
        import torch
        torch.cuda.synchronize()
        if hasattr(self, "t0") and self.n:
            print(f"[perf] {self.n / (time.time() - self.t0):.1f} img/s  peak_mem={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def main():
    # NOTE: hydra.main's CLI parser is broken on Python 3.14 (argparse help check), so use the
    # compose API; overrides are the usual Hydra syntax: `student=resnet18 lr=5e-4`.
    cfg_dir = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg = compose(config_name="distill", overrides=sys.argv[1:])
    seed_everything(cfg.seed)
    out = Path(cfg.output_dir or f"outputs/distill/{cfg.student.name}/{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    d = cfg.data
    lc = cfg.distill_loss
    vg, vl = lc.views["global"], lc.views["local"]
    if vg == 1 and vl == 0:
        transform = train_transform(d.img_size, tuple(d.scale))  # baseline single view
    else:
        transform = MultiCropTransform(vg, vl, d.img_size, d.local_size, tuple(d.global_scale), tuple(d.local_scale))
    mc = lc.masking
    maskgen = BlockMaskGenerator(ratio=tuple(mc.ratio), prob=mc.prob) if mc.enabled else None
    ds = UnlabeledManifestDataset(d.root, d.manifest, d.exclude_splits, d.exclude_sources, transform, d.limit,
                                  d.get("exclude_benchmark_overlap", True))
    print(f"[data] {len(ds)} training images ({d.manifest}); views global={vg} local={vl} masking={bool(mc.enabled)}; "
          f"per orig_split: {ds.kept_by_split}")
    loader = make_loader(ds, d.batch_size, d.num_workers, collate_fn=DistillCollate(maskgen))
    steps_per_epoch = max(1, len(loader))
    max_steps = cfg.max_steps if cfg.max_steps > 0 else cfg.epochs * steps_per_epoch
    model = DistillModule(
        student=cfg.student.name, pretrained=cfg.student.pretrained, teacher_ckpt=cfg.teacher.ckpt_path,
        teacher_blocks=tuple(cfg.layer_mapping.teacher_blocks), student_stages=tuple(cfg.layer_mapping.student_stages),
        lr=cfg.lr, weight_decay=cfg.weight_decay, warmup_steps=cfg.warmup_steps, max_steps=max_steps,
        global_weight=lc.global_weight, dense_weights=tuple(lc.dense_weights), dense_kind=lc.dense_kind,
        dense_cosine_weight=lc.dense_cosine_weight, relation_weight=lc.relation_weight,
        backbone_lr_mult=cfg.backbone_lr_mult, freeze_backbone_steps=cfg.freeze_backbone_steps,
        global_target=cfg.global_target, terms=OmegaConf.to_container(lc.terms, resolve=True),
        masking=OmegaConf.to_container(lc.masking, resolve=True),
        weighting=OmegaConf.to_container(lc.weighting, resolve=True))
    OmegaConf.save(cfg, out / "config.yaml")
    trainer = L.Trainer(
        max_steps=max_steps, precision=cfg.precision, accelerator="auto", devices=1,
        default_root_dir=str(out), log_every_n_steps=cfg.log_every_n_steps,
        logger=[TensorBoardLogger(str(out), name="tb", version=""), CSVLogger(str(out), name="csv", version="")],
        callbacks=[Throughput(), LearningRateMonitor(), ModelCheckpoint(dirpath=out / "ckpt", filename="last", save_last=False,
                   every_n_train_steps=max(1, steps_per_epoch), save_top_k=1, monitor="step", mode="max")],
        enable_checkpointing=True, gradient_clip_val=3.0)
    trainer.fit(model, loader)
    trainer.save_checkpoint(out / "ckpt" / "final.ckpt")


if __name__ == "__main__":
    main()
