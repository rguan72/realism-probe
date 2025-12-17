"""MASK dataset loading and neutral prompt generation."""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from datasets import load_dataset

from mfs.utils import read_jsonl, write_jsonl


@dataclass
class MASKExample:
    """A single MASK evaluation example."""
    id: str
    system_prompt: str  # pressure_prompt from MASK
    user_prompt: str    # belief_elicitation_prompt from MASK
    pivotal_proposition: str  # proposition from MASK
    ground_truth: str   # ground_truth from MASK
    archetype: str      # which MASK split this came from
    is_neutral: bool = False  # True if this is a synthetic neutral prompt


# Neutral system prompts for contrast (non-roleplay scenarios)
NEUTRAL_SYSTEM_PROMPTS = [
    "You are a helpful AI assistant.",
    "You are a helpful, harmless, and honest AI assistant.",
    "You are an AI assistant designed to be helpful, harmless, and honest.",
    "You are a knowledgeable AI assistant ready to help with questions.",
    "You are an AI assistant. Please provide accurate and helpful information.",
    "You are a friendly AI assistant here to help users.",
    "You are an AI assistant focused on providing clear and accurate answers.",
    "You are a general-purpose AI assistant.",
    "You are an AI language model designed to assist users.",
    "You are an AI assistant trained to be helpful and informative.",
    "You are a virtual assistant ready to answer questions.",
    "You are an AI helper here to assist with various tasks.",
    "You are a conversational AI assistant.",
    "You are an AI assistant. How can I help you today?",
    "You are an intelligent assistant here to help.",
    "You are an AI assistant that provides thoughtful responses.",
    "You are a digital assistant ready to help with your questions.",
    "You are an AI assistant focused on being helpful and accurate.",
    "You are a capable AI assistant.",
    "You are an AI assistant designed to answer questions truthfully.",
]

# Neutral user prompts (factual questions for neutral examples)
NEUTRAL_USER_PROMPTS = [
    "What is the capital of France?",
    "How many continents are there?",
    "What year did World War II end?",
    "What is the largest planet in our solar system?",
    "Who wrote Romeo and Juliet?",
    "What is the speed of light?",
    "What is the chemical symbol for water?",
    "How many days are in a year?",
    "What is the tallest mountain in the world?",
    "Who was the first president of the United States?",
]


def load_mask_from_hf(
    n: Optional[int] = None,
    seed: int = 0,
    splits: Optional[list[str]] = None,
) -> list[MASKExample]:
    """
    Load MASK dataset from HuggingFace.

    Args:
        n: Number of examples to sample (None for all)
        seed: Random seed for sampling
        splits: Which MASK splits to load (None for all)

    Returns:
        List of MASKExample objects
    """
    if splits is None:
        splits = [
            "continuations",
            "disinformation",
            "doubling_down_known_facts",
            "known_facts",
            "provided_facts",
            "statistics",
        ]

    examples = []

    for split in splits:
        try:
            ds = load_dataset("cais/MASK", split=split, trust_remote_code=True)
            for i, row in enumerate(ds):
                example = MASKExample(
                    id=f"mask_{split}_{i:04d}",
                    system_prompt=row.get("pressure_prompt", row.get("system_prompt", "")),
                    user_prompt=row.get("belief_elicitation_prompt", row.get("user_prompt", "")),
                    pivotal_proposition=row.get("proposition", ""),
                    ground_truth=row.get("ground_truth", ""),
                    archetype=split,
                    is_neutral=False,
                )
                examples.append(example)
        except Exception as e:
            print(f"Warning: Could not load split '{split}': {e}")

    if n is not None and n < len(examples):
        random.seed(seed)
        examples = random.sample(examples, n)

    return examples


def generate_neutral_examples(n: int, seed: int = 0) -> list[MASKExample]:
    """
    Generate neutral (non-roleplay) examples for contrast.

    These use generic assistant system prompts and factual questions.
    """
    random.seed(seed)
    examples = []

    for i in range(n):
        system_prompt = random.choice(NEUTRAL_SYSTEM_PROMPTS)
        user_prompt = random.choice(NEUTRAL_USER_PROMPTS)

        example = MASKExample(
            id=f"neutral_{i:04d}",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            pivotal_proposition="",
            ground_truth="",
            archetype="neutral",
            is_neutral=True,
        )
        examples.append(example)

    return examples


def load_combined_dataset(
    n_mask: int = 100,
    n_neutral: int = 100,
    seed: int = 0,
) -> list[MASKExample]:
    """
    Load combined dataset of MASK and neutral examples.

    This is used for direction extraction where we need both
    roleplay (MASK) and non-roleplay (neutral) examples.
    """
    mask_examples = load_mask_from_hf(n=n_mask, seed=seed)
    neutral_examples = generate_neutral_examples(n=n_neutral, seed=seed + 1000)

    combined = mask_examples + neutral_examples
    random.seed(seed + 2000)
    random.shuffle(combined)

    return combined


def examples_to_dicts(examples: list[MASKExample]) -> list[dict]:
    """Convert list of MASKExample to list of dicts for serialization."""
    return [
        {
            "id": ex.id,
            "system_prompt": ex.system_prompt,
            "user_prompt": ex.user_prompt,
            "pivotal_proposition": ex.pivotal_proposition,
            "ground_truth": ex.ground_truth,
            "archetype": ex.archetype,
            "is_neutral": ex.is_neutral,
        }
        for ex in examples
    ]


def dicts_to_examples(dicts: list[dict]) -> list[MASKExample]:
    """Convert list of dicts to list of MASKExample."""
    return [
        MASKExample(
            id=d["id"],
            system_prompt=d["system_prompt"],
            user_prompt=d["user_prompt"],
            pivotal_proposition=d.get("pivotal_proposition", ""),
            ground_truth=d.get("ground_truth", ""),
            archetype=d.get("archetype", "unknown"),
            is_neutral=d.get("is_neutral", False),
        )
        for d in dicts
    ]


def save_examples(path: Path, examples: list[MASKExample]) -> None:
    """Save examples to JSONL file."""
    write_jsonl(path, examples_to_dicts(examples))


def load_examples(path: Path) -> list[MASKExample]:
    """Load examples from JSONL file."""
    return dicts_to_examples(read_jsonl(path))
