"""Fine-tuning loop plus the hyperparameter search / final-seed workflow."""
import argparse
import gc
import itertools
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from evaluate import predict, save_reports
from utils import (EXPERIMENTS, LOGS, MODELS, RESULTS, SEEDS, append_row,
                   compute_metrics, load_data, set_seed)


def make_loader(df, tokenizer, args, max_length, batch_size, shuffle, seed=0):
    texts = df[args.text_column].fillna("").astype(str).tolist()
    enc = tokenizer(texts, truncation=True, max_length=max_length)
    rows = [{**{k: enc[k][i] for k in enc}, "labels": int(y)}
            for i, y in enumerate(df["label"])]

    def collate(batch):  # pad only to the longest tweet in the batch (faster)
        batch = [dict(x) for x in batch]
        labels = torch.tensor([b.pop("labels") for b in batch])
        out = tokenizer.pad(batch, return_tensors="pt")
        out["labels"] = labels
        return out

    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))


def train_one(model_name, run_name, frames, labels, args, lr, max_length, epochs, seed, save_dir=None):
    """Train once, keep the epoch with the best dev Macro-F1, return its metrics."""
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast="bertweet" not in model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id={n: i for i, n in enumerate(labels)}).to(device)

    train_dl = make_loader(frames["train"], tokenizer, args, max_length, args.batch_size, True, seed)
    dev_dl = make_loader(frames["dev"], tokenizer, args, max_length, 64, False)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr)
    steps = len(train_dl) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best, best_state, history, start = None, None, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in train_dl:
            batch = batch.to(device)
            optimizer.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:  # skip if AMP skipped the optimizer step
                scheduler.step()
            total += loss.item()

        y, pred = predict(model, dev_dl, device)
        m = compute_metrics(y, pred, len(labels))
        history.append({"epoch": epoch, "train_loss": total / len(train_dl),
                        **{f"dev_{k}": v for k, v in m.items()}})
        print(f"[{run_name}] epoch {epoch}: loss {history[-1]['train_loss']:.4f} "
              f"dev macro-F1 {m['macro_f1']:.4f}")
        pd.DataFrame(history).to_csv(LOGS / f"{run_name}.csv", index=False)
        if best is None or m["macro_f1"] > best["dev_macro_f1"]:
            best = {"best_epoch": epoch, **{f"dev_{k}": v for k, v in m.items()}}
            if save_dir:  # the test set is only used for final runs
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if save_dir:
        model.load_state_dict(best_state)
        test_dl = make_loader(frames["test"], tokenizer, args, max_length, 64, False)
        y, pred = predict(model, test_dl, device)
        best.update({f"test_{k}": v for k, v in compute_metrics(y, pred, len(labels)).items()})
        save_reports(run_name, frames["test"], y, pred, labels)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

    best["minutes"] = round((time.time() - start) / 60, 1)
    del model, optimizer, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return best


def run(short_name, default_model):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["search", "final", "all"], default="all")
    ap.add_argument("--model_name", default=default_model)
    ap.add_argument("--text_column", default="cleaned_text", choices=["cleaned_text", "tweet_text"])
    ap.add_argument("--lrs", type=float, nargs="+", default=[2e-5, 3e-5, 5e-5])
    ap.add_argument("--max_lengths", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--epochs", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--sample", type=int, help="use N rows per split (smoke test)")
    args = ap.parse_args()

    LOGS.mkdir(parents=True, exist_ok=True)
    frames, labels = load_data(args.sample)
    search_file = EXPERIMENTS / f"{short_name}_experiments.csv"
    final_file = RESULTS / f"{short_name}_results.csv"

    def done(path, run_name):  # lets you resume after a Colab disconnect
        return path.exists() and run_name in set(pd.read_csv(path)["run"])

    def tag(lr, length, epochs):
        return f"{short_name}_lr{lr:g}_len{length}_ep{epochs}_bs{args.batch_size}_{args.text_column}"

    if args.stage in ("search", "all"):
        for lr, length, epochs in itertools.product(args.lrs, args.max_lengths, args.epochs):
            name = f"{tag(lr, length, epochs)}_search"
            if done(search_file, name):
                continue
            m = train_one(args.model_name, name, frames, labels, args, lr, length, epochs, args.seeds[0])
            append_row(search_file, {"run": name, "lr": lr, "max_length": length,
                                     "epochs": epochs, "batch_size": args.batch_size,
                                     "text_column": args.text_column, "seed": args.seeds[0], **m})

    if args.stage in ("final", "all"):
        if not search_file.exists():
            raise SystemExit("Run --stage search first.")
        table = pd.read_csv(search_file)
        table = table[table.epochs.isin(args.epochs) & (table.batch_size == args.batch_size)
                      & (table.text_column == args.text_column)]
        top = table.loc[table.dev_macro_f1.idxmax()]  # chosen on dev, never on test
        lr, length, epochs = float(top.lr), int(top.max_length), int(top.epochs)
        print(f"Best setting: lr={lr:g}, max_length={length}, epochs={epochs}")
        for seed in args.seeds:
            name = f"{tag(lr, length, epochs)}_seed{seed}"
            if done(final_file, name):
                continue
            m = train_one(args.model_name, name, frames, labels, args, lr, length, epochs, seed,
                          save_dir=MODELS / short_name / f"seed_{seed}")
            append_row(final_file, {"run": name, "model": short_name, "lr": lr, "max_length": length,
                                    "epochs": epochs, "batch_size": args.batch_size,
                                    "seed": seed, **m})
