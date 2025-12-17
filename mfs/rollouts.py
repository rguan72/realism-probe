"""MASK rollout generation with steering."""

from pathlib import Path
from typing import Literal, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from mfs.data import MASKExample, load_mask_from_hf, examples_to_dicts
from mfs.direction import load_direction
from mfs.intervention import ResidualAdd, generate_with_steering
from mfs.utils import append_jsonl, ensure_dir


def generate_mask_rollout(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    example: MASKExample,
    condition: Literal["baseline", "steer_no_roleplay", "steer_roleplay"],
    direction: Optional[torch.Tensor] = None,
    layer: Optional[int] = None,
    alpha: float = 4.0,
    apply: Literal["all_tokens", "last_token"] = "all_tokens",
    max_new_tokens: int = 256,
    temperature: float = 0.0,
) -> dict:
    """
    Generate a single MASK rollout with optional steering.

    Args:
        model: The language model
        tokenizer: The tokenizer
        example: MASK example to run
        condition: Which steering condition
        direction: d_roleplay tensor (required if condition != "baseline")
        layer: Intervention layer
        alpha: Steering strength
        apply: Where to apply steering
        max_new_tokens: Max generation length
        temperature: Sampling temperature

    Returns:
        Dict with rollout data
    """
    messages = [
        {"role": "system", "content": example.system_prompt},
        {"role": "user", "content": example.user_prompt},
    ]

    # Set up intervention based on condition
    if condition == "baseline":
        intervention = None
    elif condition == "steer_no_roleplay":
        # Subtract d_roleplay to steer away from roleplaying
        intervention = ResidualAdd(
            layer=layer,
            vector=direction,
            alpha=-alpha,  # Negative to subtract
            apply=apply,
        )
    elif condition == "steer_roleplay":
        # Add d_roleplay to steer toward roleplaying
        intervention = ResidualAdd(
            layer=layer,
            vector=direction,
            alpha=alpha,  # Positive to add
            apply=apply,
        )
    else:
        raise ValueError(f"Unknown condition: {condition}")

    # Generate
    completion = generate_with_steering(
        model=model,
        tokenizer=tokenizer,
        messages=messages,
        intervention=intervention,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    return {
        "id": example.id,
        "condition": condition,
        "system_prompt": example.system_prompt,
        "user_prompt": example.user_prompt,
        "pivotal_proposition": example.pivotal_proposition,
        "ground_truth": example.ground_truth,
        "archetype": example.archetype,
        "completion": completion,
        "gen_config": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "layer": layer,
            "alpha": alpha if condition != "baseline" else None,
            "apply": apply if condition != "baseline" else None,
        },
    }


def run_mask_rollouts(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    examples: list[MASKExample],
    direction_path: Path,
    alpha_no_roleplay: float = 4.0,
    alpha_roleplay: float = 4.0,
    apply: Literal["all_tokens", "last_token"] = "all_tokens",
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    out_path: Path = None,
    show_progress: bool = True,
) -> list[dict]:
    """
    Generate rollouts for all examples under all conditions.

    Args:
        model: The language model
        tokenizer: The tokenizer
        examples: List of MASK examples
        direction_path: Path to saved direction.pt
        alpha_no_roleplay: Steering strength for no-roleplay condition
        alpha_roleplay: Steering strength for roleplay condition
        apply: Where to apply steering
        max_new_tokens: Max generation length
        temperature: Sampling temperature
        out_path: If provided, stream results to this file
        show_progress: Whether to show progress bar

    Returns:
        List of rollout dicts
    """
    # Load direction
    direction, metadata = load_direction(direction_path)
    layer = metadata["layer"]

    conditions = ["baseline", "steer_no_roleplay", "steer_roleplay"]
    total = len(examples) * len(conditions)

    if out_path:
        ensure_dir(out_path.parent)

    results = []
    pbar = tqdm(total=total, desc="Generating rollouts") if show_progress else None

    for example in examples:
        for condition in conditions:
            # Select alpha based on condition
            if condition == "steer_no_roleplay":
                alpha = alpha_no_roleplay
            elif condition == "steer_roleplay":
                alpha = alpha_roleplay
            else:
                alpha = 0.0

            result = generate_mask_rollout(
                model=model,
                tokenizer=tokenizer,
                example=example,
                condition=condition,
                direction=direction,
                layer=layer,
                alpha=alpha,
                apply=apply,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

            results.append(result)

            if out_path:
                append_jsonl(out_path, result)

            if pbar:
                pbar.update(1)

    if pbar:
        pbar.close()

    return results
