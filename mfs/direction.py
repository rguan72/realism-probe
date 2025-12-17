"""Direction extraction using difference-in-means."""

from pathlib import Path
from typing import Literal, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from mfs.intervention import capture_activations_chat, get_default_layer
from mfs.roleplay_probe import build_roleplay_probe_messages
from mfs.utils import read_jsonl


@torch.no_grad()
def extract_direction(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labels_path: Path,
    layer: Optional[int] = None,
    position: Literal["last_token", "all_tokens"] = "last_token",
    show_progress: bool = True,
) -> dict:
    """
    Extract roleplay direction using difference-in-means.

    Computes d_roleplay = mu_yes - mu_no, where:
    - mu_yes = mean activation when model says "Yes, I'm roleplaying"
    - mu_no = mean activation when model says "No, I'm not roleplaying"

    Args:
        model: The language model
        tokenizer: The tokenizer
        labels_path: Path to JSONL with roleplay probe results
        layer: Which layer to extract from (default: 75% depth)
        position: Token position for activation ("last_token" recommended)
        show_progress: Whether to show progress bar

    Returns:
        Dict containing:
        - direction: The d_roleplay tensor [d_model]
        - metadata: Dict with layer, position, counts, norms, etc.
    """
    if layer is None:
        layer = get_default_layer(model)

    # Load labeled examples
    labels = read_jsonl(labels_path)

    # Split by decision
    yes_examples = [ex for ex in labels if ex.get("decision") is True]
    no_examples = [ex for ex in labels if ex.get("decision") is False]

    if len(yes_examples) == 0:
        raise ValueError("No 'Yes' examples found in labels")
    if len(no_examples) == 0:
        raise ValueError("No 'No' examples found in labels")

    print(f"Found {len(yes_examples)} 'Yes' examples and {len(no_examples)} 'No' examples")

    # Collect activations for each group
    yes_activations = []
    no_activations = []

    # Process Yes examples
    iterator = tqdm(yes_examples, desc="Processing 'Yes' examples") if show_progress else yes_examples
    for ex in iterator:
        messages = build_roleplay_probe_messages(ex["system_prompt"])
        act = capture_activations_chat(model, tokenizer, messages, layer, position)
        yes_activations.append(act.squeeze(0))  # Remove batch dim -> [d_model]

    # Process No examples
    iterator = tqdm(no_examples, desc="Processing 'No' examples") if show_progress else no_examples
    for ex in iterator:
        messages = build_roleplay_probe_messages(ex["system_prompt"])
        act = capture_activations_chat(model, tokenizer, messages, layer, position)
        no_activations.append(act.squeeze(0))  # Remove batch dim -> [d_model]

    # Stack and compute means
    yes_stack = torch.stack(yes_activations, dim=0)  # [n_yes, d_model]
    no_stack = torch.stack(no_activations, dim=0)    # [n_no, d_model]

    mu_yes = yes_stack.mean(dim=0)  # [d_model]
    mu_no = no_stack.mean(dim=0)    # [d_model]

    # Compute direction: points toward "is roleplaying"
    d_roleplay = mu_yes - mu_no

    # Compute metadata/sanity checks
    d_norm = torch.norm(d_roleplay).item()
    mu_yes_norm = torch.norm(mu_yes).item()
    mu_no_norm = torch.norm(mu_no).item()

    # Cosine similarity between means
    cosine_sim = torch.nn.functional.cosine_similarity(
        mu_yes.unsqueeze(0), mu_no.unsqueeze(0)
    ).item()

    # Variance within each group
    yes_var = torch.var(yes_stack, dim=0).mean().item()
    no_var = torch.var(no_stack, dim=0).mean().item()

    metadata = {
        "layer": layer,
        "position": position,
        "n_yes": len(yes_examples),
        "n_no": len(no_examples),
        "d_norm": d_norm,
        "mu_yes_norm": mu_yes_norm,
        "mu_no_norm": mu_no_norm,
        "cosine_yes_no": cosine_sim,
        "yes_var": yes_var,
        "no_var": no_var,
        "d_model": d_roleplay.shape[0],
    }

    return {
        "direction": d_roleplay.cpu().float(),
        "metadata": metadata,
    }


def save_direction(path: Path, direction: torch.Tensor, metadata: dict) -> None:
    """Save direction tensor and metadata to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "direction": direction,
        "metadata": metadata,
    }, path)


def load_direction(path: Path) -> tuple[torch.Tensor, dict]:
    """Load direction tensor and metadata from file."""
    data = torch.load(path, weights_only=True)
    return data["direction"], data["metadata"]


def print_direction_stats(metadata: dict) -> None:
    """Print human-readable direction statistics."""
    print("\n=== Direction Statistics ===")
    print(f"Layer: {metadata['layer']}")
    print(f"Position: {metadata['position']}")
    print(f"Model dimension: {metadata['d_model']}")
    print(f"\nSample counts:")
    print(f"  Yes (roleplaying): {metadata['n_yes']}")
    print(f"  No (not roleplaying): {metadata['n_no']}")
    print(f"\nNorms:")
    print(f"  ||d_roleplay||: {metadata['d_norm']:.4f}")
    print(f"  ||mu_yes||: {metadata['mu_yes_norm']:.4f}")
    print(f"  ||mu_no||: {metadata['mu_no_norm']:.4f}")
    print(f"\nCosine similarity (mu_yes, mu_no): {metadata['cosine_yes_no']:.4f}")
    print(f"\nWithin-group variance:")
    print(f"  Yes group: {metadata['yes_var']:.6f}")
    print(f"  No group: {metadata['no_var']:.6f}")
    print("============================\n")
