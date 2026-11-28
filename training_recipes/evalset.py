import json
import os
import sys
import time

import torch

from pysrc.data import CollatedArticlesDataLoader
from pysrc.entropy import hard_weight_bits
from training_recipes.pilot import build_model


@torch.no_grad()
def evaluate(model, data_dir: str, device, max_tokens: int | None) -> tuple[float, int]:
    data = CollatedArticlesDataLoader(
        tokens_filename=data_dir + "/ppmd-bytes.uint8",
        priors_filename=data_dir + "/ppmd-probs.float16",
        article_boundaries_filename=data_dir + "/article-boundaries.int32",
        mmap=True, epochs=1, micro_batch_tokens=2**17, gradient_accumulation_steps=1,
        max_article_tokens=2**17, max_merge_tokens=None, device=device, rank=0, world_size=1,
    )
    total, count = 0.0, 0
    for _, mb in data.iter_ordered_micro_batches():
        loss = model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                     output_tokens=mb.output_tokens,
                     cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                     override_window_size=None)
        total += float(loss)
        count += int(mb.loss_mask.sum())
        if max_tokens and count >= max_tokens:
            break
    return total / count, count


def main() -> None:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    out = sys.argv[1]
    sets = sys.argv[2].split(",")
    models = sys.argv[3:]
    max_tokens = int(os.environ.get("EVAL_MAX_TOKENS", 0)) or None
    model = build_model().to(device)
    for m in models:
        model.load_state_dict(torch.load(m))
        bits, n = hard_weight_bits(model)
        for s in sets:
            t = time.time()
            loss, count = evaluate(model, s, device, max_tokens)
            rec = dict(model=m, set=s, loss=loss, tokens=count, weight_bits=bits, n_weights=n,
                       seconds=round(time.time() - t, 1))
            print(json.dumps(rec), flush=True)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
