"""Fine-tune any backbone on a downstream task with shared heads/training code.

uv run python scripts/finetune.py task=cls downstream=fetal_planes backbone=usfm epochs=10
uv run python scripts/finetune.py task=seg downstream=tn3k backbone=convnext_tiny_dinov3
"""
import json
import sys
import time
from pathlib import Path

import lightning as L
from hydra import compose, initialize_config_dir
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from usfmdistill.data.cls import ClsFolderDataset, make_loader
from usfmdistill.data.seg import SegFolderDataset
from usfmdistill.finetune import ClsModule, SegModule
from usfmdistill.utils.seed import seed_everything


def backbone_dict(b):
    d = OmegaConf.to_container(b, resolve=True)
    if d["kind"] == "student":
        d["name"] = d.pop("student")
    return d


def main():
    # hydra.main's CLI parser is broken on Python 3.14: use the compose API (same override syntax).
    cfg_dir = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg = compose(config_name="finetune", overrides=sys.argv[1:])
    t, ds_cfg, bb = cfg.task, cfg.downstream, cfg.backbone
    if ds_cfg.task != t.name:
        raise SystemExit(f"downstream={ds_cfg.name} is a {ds_cfg.task} dataset; pass task={ds_cfg.task}")
    seed_everything(cfg.seed)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(cfg.output_dir or f"outputs/finetune/{t.name}/{ds_cfg.name}/{bb.name}/{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    epochs = cfg.epochs or t.epochs
    lr = bb.lr or t.lr

    D = ClsFolderDataset if t.name == "cls" else SegFolderDataset
    sets = {s: D(ds_cfg.root, s, size=ds_cfg.img_size) for s in ("train", "val", "test")}
    nw = cfg.num_workers
    loaders = {s: make_loader(d, t.batch_size, nw, shuffle=(s == "train"), drop_last=(s == "train")) for s, d in sets.items()}
    print(f"[data] {ds_cfg.name}: " + ", ".join(f"{s}={len(d)}" for s, d in sets.items()))
    common = dict(backbone_cfg=backbone_dict(bb), num_classes=ds_cfg.num_classes, lr=lr, weight_decay=t.weight_decay,
                  layer_decay=bb.layer_decay, warmup_steps=t.warmup_steps)
    if t.name == "cls":
        model = ClsModule(**common, head_hidden=t.head.hidden, head_dropout=t.head.dropout,
                          label_smoothing=t.label_smoothing)
    else:
        model = SegModule(**common, decoder=t.decoder, decoder_channels=t.decoder_channels, dice_weight=t.dice_weight)
    OmegaConf.save(cfg, out / "config.yaml")
    ckpt = ModelCheckpoint(dirpath=out / "ckpt", filename="best", monitor=model.monitor, mode="max",
                           save_top_k=1, save_weights_only=True)
    trainer = L.Trainer(
        max_epochs=epochs, max_steps=cfg.max_steps, precision=cfg.precision, accelerator="auto", devices=1,
        default_root_dir=str(out), logger=CSVLogger(str(out), name="csv", version=""),
        callbacks=[ckpt, LearningRateMonitor()], log_every_n_steps=20, enable_progress_bar=True,
        num_sanity_val_steps=0, gradient_clip_val=1.0)
    t0 = time.time()
    trainer.fit(model, loaders["train"], loaders["val"])
    train_time = time.time() - t0
    trainer.test(model, loaders["test"], ckpt_path="best", weights_only=False)
    res = {"task": t.name, "dataset": ds_cfg.name, "backbone": bb.name, "lr": lr, "epochs_run": trainer.current_epoch,
           "global_steps": trainer.global_step, "train_time_s": round(train_time, 1),
           "best_val": model.best_val, "test": model.test_result, "best_ckpt": str(ckpt.best_model_path)}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print("[result]", json.dumps(res))


if __name__ == "__main__":
    main()
