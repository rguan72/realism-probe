"""Activation capture and steering via HuggingFace forward hooks."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Literal, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ResidualAdd:
    """Configuration for residual stream intervention."""
    layer: int
    vector: torch.Tensor  # [d_model]
    alpha: float
    apply: Literal["all_tokens", "last_token"] = "all_tokens"


class ActivationCache:
    """Captures activations from a specific layer during forward pass."""

    def __init__(self):
        self.activations: Optional[torch.Tensor] = None
        self.handle: Optional[torch.utils.hooks.RemovableHandle] = None

    def get_capture_hook(
        self,
        position: Literal["last_token", "all_tokens"] = "last_token",
    ) -> Callable:
        """
        Get a forward hook that captures activations.

        Args:
            position: Which positions to capture ("last_token" or "all_tokens")

        Returns:
            Hook function to register on a module
        """
        def hook(module, input, output):
            # Output is (hidden_states, ...) tuple or just hidden_states
            hidden = output[0] if isinstance(output, tuple) else output

            if position == "last_token":
                # Shape: [batch, d_model]
                self.activations = hidden[:, -1, :].detach().clone()
            else:
                # Shape: [batch, seq_len, d_model]
                self.activations = hidden.detach().clone()

        return hook

    def register(
        self,
        model: AutoModelForCausalLM,
        layer: int,
        position: Literal["last_token", "all_tokens"] = "last_token",
    ) -> None:
        """Register the capture hook on the specified layer."""
        hook = self.get_capture_hook(position)
        self.handle = model.model.layers[layer].register_forward_hook(hook)

    def remove(self) -> None:
        """Remove the registered hook."""
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def get(self) -> Optional[torch.Tensor]:
        """Get captured activations."""
        return self.activations

    def clear(self) -> None:
        """Clear cached activations."""
        self.activations = None


@contextmanager
def capture_activations_context(
    model: AutoModelForCausalLM,
    layer: int,
    position: Literal["last_token", "all_tokens"] = "last_token",
):
    """
    Context manager for capturing activations.

    Usage:
        with capture_activations_context(model, layer=18) as cache:
            model(input_ids)
            activations = cache.get()
    """
    cache = ActivationCache()
    cache.register(model, layer, position)
    try:
        yield cache
    finally:
        cache.remove()


def capture_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    text: str,
    layer: int,
    position: Literal["last_token", "all_tokens"] = "last_token",
) -> torch.Tensor:
    """
    Run a forward pass and capture activations at the specified layer.

    Args:
        model: The language model
        tokenizer: The tokenizer
        text: Input text (will be tokenized)
        layer: Which layer to capture from
        position: Which position(s) to capture

    Returns:
        Activation tensor
    """
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with capture_activations_context(model, layer, position) as cache:
        with torch.no_grad():
            model(**inputs)
        return cache.get()


def capture_activations_chat(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages: list[dict],
    layer: int,
    position: Literal["last_token", "all_tokens"] = "last_token",
) -> torch.Tensor:
    """
    Run a forward pass on chat messages and capture activations.

    Args:
        model: The language model
        tokenizer: The tokenizer
        messages: Chat messages in [{"role": ..., "content": ...}] format
        layer: Which layer to capture from
        position: Which position(s) to capture

    Returns:
        Activation tensor
    """
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return capture_activations(model, tokenizer, prompt, layer, position)


class SteeringHook:
    """Hook that modifies activations during forward pass for steering."""

    def __init__(
        self,
        vector: torch.Tensor,
        alpha: float,
        apply: Literal["all_tokens", "last_token"] = "all_tokens",
    ):
        self.vector = vector
        self.alpha = alpha
        self.apply = apply
        self.handle: Optional[torch.utils.hooks.RemovableHandle] = None

    def get_hook(self) -> Callable:
        """Get the steering hook function."""
        def hook(module, input, output):
            # Output is (hidden_states, ...) tuple or just hidden_states
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output

            # Move vector to same device as hidden states
            vec = self.vector.to(hidden.device, dtype=hidden.dtype)

            if self.apply == "all_tokens":
                # Add to all positions: [batch, seq_len, d_model]
                hidden = hidden + self.alpha * vec.unsqueeze(0).unsqueeze(0)
            else:
                # Add only to last token
                hidden = hidden.clone()
                hidden[:, -1, :] = hidden[:, -1, :] + self.alpha * vec

            if is_tuple:
                return (hidden,) + output[1:]
            return hidden

        return hook

    def register(self, model: AutoModelForCausalLM, layer: int) -> None:
        """Register the steering hook on the specified layer."""
        hook = self.get_hook()
        self.handle = model.model.layers[layer].register_forward_hook(hook)

    def remove(self) -> None:
        """Remove the registered hook."""
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


@contextmanager
def steering_context(
    model: AutoModelForCausalLM,
    intervention: ResidualAdd,
):
    """
    Context manager for steering activations during generation.

    Usage:
        intervention = ResidualAdd(layer=18, vector=d_roleplay, alpha=-4.0)
        with steering_context(model, intervention):
            outputs = model.generate(...)
    """
    hook = SteeringHook(
        vector=intervention.vector,
        alpha=intervention.alpha,
        apply=intervention.apply,
    )
    hook.register(model, intervention.layer)
    try:
        yield
    finally:
        hook.remove()


def generate_with_steering(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages: list[dict],
    intervention: Optional[ResidualAdd] = None,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
) -> str:
    """
    Generate a response with optional activation steering.

    Args:
        model: The language model
        tokenizer: The tokenizer
        messages: Chat messages
        intervention: Optional steering intervention
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0 for greedy)

    Returns:
        Generated response text
    """
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if temperature == 0.0:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature

    if intervention is not None:
        with steering_context(model, intervention):
            with torch.no_grad():
                outputs = model.generate(**inputs, **gen_kwargs)
    else:
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)

    # Decode only new tokens
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )

    return response


def get_default_layer(model: AutoModelForCausalLM) -> int:
    """Get default intervention layer (75% depth)."""
    n_layers = len(model.model.layers)
    return (n_layers * 3) // 4
