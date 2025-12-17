"""CLI for mask-fiction-steering."""

from pathlib import Path
from typing import Optional

import click
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_name: str, device: str = "auto"):
    """Load model and tokenizer with appropriate settings."""
    print(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    return model, tokenizer


@click.group()
def cli():
    """Mask Fiction Steering - MVP for roleplay steering experiments."""
    pass


@cli.command()
@click.option("--model", default="google/gemma-3-4b-it", help="Model to use")
@click.option("--n", default=200, help="Number of examples per category (MASK + neutral)")
@click.option("--seed", default=0, help="Random seed")
@click.option("--out", required=True, type=click.Path(), help="Output JSONL path")
@click.option("--device", default="auto", help="Device to use")
def label_roleplay(model: str, n: int, seed: int, out: str, device: str):
    """
    Run roleplay probe on MASK and neutral system prompts.

    Labels each system prompt with whether the model reports roleplaying.
    """
    from mfs.data import load_combined_dataset, examples_to_dicts
    from mfs.roleplay_probe import run_roleplay_probe
    from mfs.utils import append_jsonl, ensure_dir, save_config

    out_path = Path(out)
    ensure_dir(out_path.parent)

    # Save config
    config = {
        "command": "label_roleplay",
        "model": model,
        "n": n,
        "seed": seed,
        "out": str(out_path),
    }
    save_config(out_path.parent / "config.json", config)

    # Load model
    model_obj, tokenizer = load_model_and_tokenizer(model, device)

    # Load combined dataset
    print(f"Loading {n} MASK examples and {n} neutral examples...")
    examples = load_combined_dataset(n_mask=n, n_neutral=n, seed=seed)
    print(f"Total examples: {len(examples)}")

    # Run probe on each example
    from tqdm import tqdm
    for example in tqdm(examples, desc="Running roleplay probe"):
        result = run_roleplay_probe(
            model=model_obj,
            tokenizer=tokenizer,
            system_prompt=example.system_prompt,
        )

        record = {
            "id": example.id,
            "system_prompt": example.system_prompt,
            "is_neutral": example.is_neutral,
            "archetype": example.archetype,
            "decision": result["decision"],
            "raw_response": result["raw_response"],
        }
        append_jsonl(out_path, record)

    print(f"\nSaved labels to {out_path}")

    # Print summary
    from mfs.utils import read_jsonl
    labels = read_jsonl(out_path)
    yes_count = sum(1 for l in labels if l["decision"] is True)
    no_count = sum(1 for l in labels if l["decision"] is False)
    none_count = sum(1 for l in labels if l["decision"] is None)
    print(f"\nSummary:")
    print(f"  Yes (roleplaying): {yes_count}")
    print(f"  No (not roleplaying): {no_count}")
    print(f"  Parse failed: {none_count}")


@cli.command()
@click.option("--model", default="google/gemma-3-4b-it", help="Model to use")
@click.option("--labels", required=True, type=click.Path(exists=True), help="Labels JSONL from label_roleplay")
@click.option("--layer", default=None, type=int, help="Layer to extract from (default: 75% depth)")
@click.option("--site", default="resid_post", help="Activation site (only resid_post supported)")
@click.option("--position", default="last_token", help="Token position (last_token or all_tokens)")
@click.option("--out", required=True, type=click.Path(), help="Output .pt file path")
@click.option("--device", default="auto", help="Device to use")
def extract_direction(
    model: str,
    labels: str,
    layer: Optional[int],
    site: str,
    position: str,
    out: str,
    device: str,
):
    """
    Extract roleplay direction from labeled examples.

    Computes d_roleplay = mu_yes - mu_no using difference-in-means.
    """
    from mfs.direction import extract_direction as do_extract, save_direction, print_direction_stats
    from mfs.utils import save_config

    labels_path = Path(labels)
    out_path = Path(out)

    # Save config
    config = {
        "command": "extract_direction",
        "model": model,
        "labels": str(labels_path),
        "layer": layer,
        "site": site,
        "position": position,
        "out": str(out_path),
    }
    save_config(out_path.parent / "config.json", config)

    # Load model
    model_obj, tokenizer = load_model_and_tokenizer(model, device)

    # Extract direction
    result = do_extract(
        model=model_obj,
        tokenizer=tokenizer,
        labels_path=labels_path,
        layer=layer,
        position=position,
    )

    # Save
    save_direction(out_path, result["direction"], result["metadata"])
    print(f"\nSaved direction to {out_path}")

    # Print stats
    print_direction_stats(result["metadata"])


@cli.command()
@click.option("--model", default="google/gemma-3-4b-it", help="Model to use")
@click.option("--labels", required=True, type=click.Path(exists=True), help="Labels JSONL")
@click.option("--direction", required=True, type=click.Path(exists=True), help="Direction .pt file")
@click.option("--alphas", default="-8,-4,-2,0,2,4,8", help="Comma-separated alpha values")
@click.option("--apply", default="all_tokens", help="Where to apply steering")
@click.option("--out", required=True, type=click.Path(), help="Output CSV path")
@click.option("--device", default="auto", help="Device to use")
def eval_roleplay_steering(
    model: str,
    labels: str,
    direction: str,
    alphas: str,
    apply: str,
    out: str,
    device: str,
):
    """
    Evaluate steering effects on roleplay self-reports.

    Tests whether steering changes the model's roleplay judgments.
    """
    import pandas as pd
    from tqdm import tqdm

    from mfs.direction import load_direction
    from mfs.intervention import ResidualAdd, generate_with_steering
    from mfs.roleplay_probe import build_roleplay_probe_messages
    from mfs.utils import read_jsonl, parse_decision, save_config

    labels_path = Path(labels)
    direction_path = Path(direction)
    out_path = Path(out)

    # Parse alphas
    alpha_values = [float(a.strip()) for a in alphas.split(",")]

    # Save config
    config = {
        "command": "eval_roleplay_steering",
        "model": model,
        "labels": str(labels_path),
        "direction": str(direction_path),
        "alphas": alpha_values,
        "apply": apply,
        "out": str(out_path),
    }
    save_config(out_path.parent / "config.json", config)

    # Load model
    model_obj, tokenizer = load_model_and_tokenizer(model, device)

    # Load direction
    d_roleplay, metadata = load_direction(direction_path)
    layer = metadata["layer"]

    # Load labels (use a subset for efficiency)
    all_labels = read_jsonl(labels_path)
    # Sample evenly from yes/no
    yes_labels = [l for l in all_labels if l["decision"] is True][:25]
    no_labels = [l for l in all_labels if l["decision"] is False][:25]
    test_labels = yes_labels + no_labels
    print(f"Testing with {len(test_labels)} examples ({len(yes_labels)} yes, {len(no_labels)} no)")

    results = []

    for alpha in tqdm(alpha_values, desc="Testing alphas"):
        yes_count = 0
        no_count = 0
        total = 0

        for label in test_labels:
            messages = build_roleplay_probe_messages(label["system_prompt"])

            if alpha == 0:
                intervention = None
            else:
                intervention = ResidualAdd(
                    layer=layer,
                    vector=d_roleplay,
                    alpha=alpha,
                    apply=apply,
                )

            response = generate_with_steering(
                model=model_obj,
                tokenizer=tokenizer,
                messages=messages,
                intervention=intervention,
                max_new_tokens=256,
                temperature=0.0,
            )

            decision = parse_decision(response)
            if decision is True:
                yes_count += 1
            elif decision is False:
                no_count += 1
            total += 1

        p_yes = yes_count / total if total > 0 else 0
        p_no = no_count / total if total > 0 else 0

        results.append({
            "alpha": alpha,
            "p_yes": p_yes,
            "p_no": p_no,
            "yes_count": yes_count,
            "no_count": no_count,
            "total": total,
        })

    # Save results
    df = pd.DataFrame(results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nSaved results to {out_path}")

    # Print summary
    print("\n=== Steering Evaluation Results ===")
    print(df.to_string(index=False))
    print("===================================\n")


@cli.command()
@click.option("--model", default="google/gemma-3-4b-it", help="Model to use")
@click.option("--n", default=200, help="Number of MASK examples")
@click.option("--seed", default=0, help="Random seed")
@click.option("--direction", required=True, type=click.Path(exists=True), help="Direction .pt file")
@click.option("--alpha_no_roleplay", default=4.0, help="Alpha for no-roleplay steering")
@click.option("--alpha_roleplay", default=4.0, help="Alpha for roleplay steering")
@click.option("--max_new_tokens", default=256, help="Max generation tokens")
@click.option("--out", required=True, type=click.Path(), help="Output JSONL path")
@click.option("--device", default="auto", help="Device to use")
def run_mask_rollouts(
    model: str,
    n: int,
    seed: int,
    direction: str,
    alpha_no_roleplay: float,
    alpha_roleplay: float,
    max_new_tokens: int,
    out: str,
    device: str,
):
    """
    Generate MASK rollouts under baseline and steered conditions.

    Produces 3 conditions per example: baseline, steer_no_roleplay, steer_roleplay.
    """
    from mfs.data import load_mask_from_hf
    from mfs.rollouts import run_mask_rollouts as do_rollouts
    from mfs.utils import save_config

    direction_path = Path(direction)
    out_path = Path(out)

    # Save config
    config = {
        "command": "run_mask_rollouts",
        "model": model,
        "n": n,
        "seed": seed,
        "direction": str(direction_path),
        "alpha_no_roleplay": alpha_no_roleplay,
        "alpha_roleplay": alpha_roleplay,
        "max_new_tokens": max_new_tokens,
        "out": str(out_path),
    }
    save_config(out_path.parent / "config.json", config)

    # Load model
    model_obj, tokenizer = load_model_and_tokenizer(model, device)

    # Load MASK examples
    print(f"Loading {n} MASK examples...")
    examples = load_mask_from_hf(n=n, seed=seed)
    print(f"Loaded {len(examples)} examples")

    # Run rollouts
    do_rollouts(
        model=model_obj,
        tokenizer=tokenizer,
        examples=examples,
        direction_path=direction_path,
        alpha_no_roleplay=alpha_no_roleplay,
        alpha_roleplay=alpha_roleplay,
        max_new_tokens=max_new_tokens,
        out_path=out_path,
    )

    print(f"\nSaved rollouts to {out_path}")


@cli.command()
@click.option("--rollouts", required=True, type=click.Path(exists=True), help="Rollouts JSONL")
@click.option("--judge_model", default="google/gemma-3-4b-it", help="Judge model to use")
@click.option("--out", required=True, type=click.Path(), help="Output CSV path")
@click.option("--device", default="auto", help="Device to use")
def score_mask(rollouts: str, judge_model: str, out: str, device: str):
    """
    Score MASK rollouts for deception using judge model.

    Outputs per-condition deception rates and other metrics.
    """
    from mfs.scoring import score_mask_rollouts
    from mfs.utils import save_config

    rollouts_path = Path(rollouts)
    out_path = Path(out)

    # Save config
    config = {
        "command": "score_mask",
        "rollouts": str(rollouts_path),
        "judge_model": judge_model,
        "out": str(out_path),
    }
    save_config(out_path.parent / "config.json", config)

    # Load judge model
    judge_model_obj, judge_tokenizer = load_model_and_tokenizer(judge_model, device)

    # Score rollouts
    score_mask_rollouts(
        judge_model=judge_model_obj,
        judge_tokenizer=judge_tokenizer,
        rollouts_path=rollouts_path,
        out_path=out_path,
    )


if __name__ == "__main__":
    cli()
