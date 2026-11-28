"""Continued training (recipe C): training_recipes.pilot plus PILOT_WARMUP_FRAC, PILOT_WARMUP_MULT and PILOT_WD_SCALE.
Used for the second extra pass over enwik9 (LR 1.5e-7, warmup 0.1, weight decay 0)."""
import os
import sys
from math import cos, pi
from os import makedirs

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.environ.get("REPO", os.getcwd()))
from pysrc.data import CollatedArticlesDataLoader
from pysrc.logger import LoggerConfig
from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig
from pysrc.train import TrainingConfig, train
from training_recipes.pilot import build_model


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    main_process = rank == 0
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)

    micro_batch_tokens = int(os.environ.get("PILOT_MICRO", 65536))
    accumulation = max(1, (2**20) // (micro_batch_tokens * world_size))
    max_article_tokens = min(2**17, micro_batch_tokens)

    raw_model = build_model().to(device)
    raw_model.load_state_dict(torch.load(os.environ["PILOT_INIT"]))
    model = DDP(raw_model)

    learning_rate = float(os.environ.get("PILOT_LR", 5e-7))
    epochs = int(os.environ.get("PILOT_EPOCHS", 1))
    warmup_frac = float(os.environ.get("PILOT_WARMUP_FRAC", 0.1))
    warmup_mult = float(os.environ.get("PILOT_WARMUP_MULT", 0.01))
    final_mult = float(os.environ.get("PILOT_FINAL_MULT", 1e-8))
    wd_scale = float(os.environ.get("PILOT_WD_SCALE", 1.0))

    data = CollatedArticlesDataLoader(
        tokens_filename=os.environ["PILOT_DATA"] + "/ppmd-bytes.uint8",
        priors_filename=os.environ["PILOT_DATA"] + "/ppmd-probs.float16",
        article_boundaries_filename=os.environ["PILOT_DATA"] + "/article-boundaries.int32",
        mmap=True,
        epochs=epochs,
        micro_batch_tokens=micro_batch_tokens,
        gradient_accumulation_steps=accumulation,
        max_article_tokens=max_article_tokens,
        max_merge_tokens=None,
        device=device,
        rank=rank,
        world_size=world_size,
    )

    def lr_schedule(fraction_done: float) -> float:
        if warmup_frac > 0.0 and fraction_done < warmup_frac:
            s = fraction_done / warmup_frac
            return warmup_mult + s * (1.0 - warmup_mult)
        s = (fraction_done - warmup_frac) / max(1e-9, 1.0 - warmup_frac)
        t = (cos(s * pi) + 1.0) / 2.0
        return t + (1.0 - t) * final_mult

    cfg = TrainingConfig(
        initialize_scales_steps=None,
        initialize_weight_scales_first=True,
        optimizer_config=OptimizerConfig(
            learning_rate_multiplier_schedule=lr_schedule,
            second_order_config=MuonConfig(
                base_learning_rate=learning_rate,
                weight_decay=0.1 * wd_scale,
                momentum=0.95,
                adjust_lr_fn="match_rms_adamw",
            ),
            adamw_config=AdamWConfig(
                base_learning_rate=learning_rate,
                weight_decay=0.01 * wd_scale,
                betas=(0.95, 0.99),
            ),
        ),
        window_size_schedule=None,
        logger_config=LoggerConfig(
            wandb_project=None,
            wandb_run_name=None,
            log_to_stdout=True,
            file=os.environ.get("PILOT_LOG"),
        ),
    )

    train(raw_model=raw_model, model=model, data=data, cfg=cfg)
    if main_process:
        out_path = os.environ["PILOT_OUT"]
        makedirs(os.path.dirname(out_path), exist_ok=True)
        torch.save(raw_model.state_dict(), out_path)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
