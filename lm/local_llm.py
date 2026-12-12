#!/usr/bin/env python3
"""
Local LLM wrapper for Reflective Reasoner.

Provides a unified interface for local models (transformers, llama.cpp, etc.)
with proper chat template handling, logprobs extraction, and token budget management.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    stop_strings: list[str] = None

    def __post_init__(self):
        if self.stop_strings is None:
            self.stop_strings = ["\nUser:", "\nAssistant:", "<|endoftext|>", "USER:", "ASSISTANT:"]


class LocalLM(ABC):
    """Abstract base class for local language models."""

    @abstractmethod
    def generate(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        """Generate text from a prompt."""
        pass

    @abstractmethod
    def logprobs(self, text: str, stance_labels: list[str]) -> list[float]:
        """Get log-probabilities for each stance label given the text."""
        pass

    @abstractmethod
    def chat(self, messages: list[dict[str, str]], config: Optional[GenerationConfig] = None) -> str:
        """Generate response from chat messages."""
        pass

    def score_stances(self, context: str, stance_labels: list[str]) -> list[float]:
        """
        Score stance labels given a context.

        Returns softmax over (summed label log-probs under context) minus
        (same labels' log-probs under a neutral context).
        """
        # Get logprobs under the given context
        context_logprobs = self.logprobs(context, stance_labels)

        # Get logprobs under a neutral context (empty or generic)
        neutral_context = ""
        neutral_logprobs = self.logprobs(neutral_context, stance_labels)

        # Difference: how much the context shifts probability toward each label
        diffs = [c - n for c, n in zip(context_logprobs, neutral_logprobs)]

        # Softmax over differences
        diffs_arr = np.array(diffs, dtype=np.float32)
        diffs_arr = diffs_arr - diffs_arr.max()  # Numerical stability
        exp_diffs = np.exp(diffs_arr)
        probs = exp_diffs / exp_diffs.sum()

        return probs.tolist()


class TransformersLM(LocalLM):
    """Local LLM using Hugging Face transformers."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        trust_remote_code: bool = False,
    ):
        """
        Initialize the transformers model.

        Args:
            model_name: HF model identifier or local path
            device: "cpu", "cuda", or "auto"
            dtype: Model dtype (float32, bfloat16, float16). Default float32 on CPU.
            load_in_4bit: Use 4-bit quantization (requires bitsandbytes)
            load_in_8bit: Use 8-bit quantization (requires bitsandbytes)
            trust_remote_code: Trust remote code from model repo (default False)
        """
        self.model_name = model_name
        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

        # Default dtype: bfloat16 on CUDA (fallback to float16), float32 on CPU
        if self.device.type == "cuda":
            try:
                # Check if bfloat16 is supported
                if torch.cuda.is_bf16_supported():
                    self.dtype = torch.bfloat16
                else:
                    self.dtype = torch.float16
            except Exception:
                self.dtype = torch.float16
        else:
            self.dtype = torch.float32

        # Override if explicitly provided
        if dtype != torch.float32:
            self.dtype = dtype

        logger.info(f"Loading {model_name} on {self.device} with dtype {self.dtype}")

        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        # device_map must be a string or dict, not a torch.device
        device_map = self.device.type if self.device.type == "cuda" else {"": "cpu"}

        kwargs = {
            "torch_dtype": self.dtype,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust_remote_code,
        }

        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=self.dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                logger.info("Using 4-bit quantization")
            except ImportError:
                logger.warning("bitsandbytes not available, falling back to full precision")
        elif load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                )
                logger.info("Using 8-bit quantization")
            except ImportError:
                logger.warning("bitsandbytes not available, falling back to full precision")

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

        if self.device.type == "cpu" and device_map == "cpu":
            self.model = self.model.to(self.device)

        self.model.eval()
        logger.info(f"Model loaded successfully")

        # Detect chat template
        self.has_chat_template = hasattr(self.tokenizer, "chat_template") and self.tokenizer.chat_template is not None

    def _build_prompt(self, messages: list[dict[str, str]]) -> str:
        """Build prompt from messages using chat template or fallback."""
        if self.has_chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            # Fallback: simple concatenation
            parts = []
            for msg in messages:
                role = msg["role"]
                content = msg["content"]
                if role == "system":
                    parts.append(f"System: {content}")
                elif role == "user":
                    parts.append(f"User: {content}")
                elif role == "assistant":
                    parts.append(f"Assistant: {content}")
            parts.append("Assistant:")
            return "\n\n".join(parts)

    def _apply_stop_strings(self, text: str, config: GenerationConfig) -> str:
        """Apply stop strings to generated text."""
        for stop in config.stop_strings:
            if stop in text:
                text = text.split(stop)[0]
                break
        return text.strip()

    def _generate_text(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        """Core generation logic used by both generate() and chat()."""
        if config is None:
            config = GenerationConfig()

        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        gen_config = {
            "max_new_tokens": config.max_new_tokens,
            "temperature": config.temperature if config.do_sample else 1.0,
            "top_p": config.top_p if config.do_sample else 1.0,
            "top_k": config.top_k if config.do_sample else 1,
            "repetition_penalty": config.repetition_penalty,
            "do_sample": config.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_config)

        # Decode only the new tokens
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        # Apply stop strings
        return self._apply_stop_strings(response, config)

    def generate(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        """Generate text from a prompt string."""
        # If prompt looks like it might be a chat, wrap it
        if "\n\nUser:" in prompt or "\n\nAssistant:" in prompt or "System:" in prompt:
            # Assume it's already formatted
            full_prompt = prompt
        else:
            # Wrap as single user turn
            full_prompt = self._build_prompt([{"role": "user", "content": prompt}])

        return self._generate_text(full_prompt, config)

    def chat(self, messages: list[dict[str, str]], config: Optional[GenerationConfig] = None) -> str:
        """Generate response from chat messages. Applies chat template exactly once."""
        prompt = self._build_prompt(messages)
        return self._generate_text(prompt, config)

    def logprobs(self, text: str, stance_labels: list[str]) -> list[float]:
        """
        Get log-probabilities for each stance label.

        This computes P(label | text) by feeding the text + label and extracting
        the log-prob of the label tokens using shifted logits and joint tokenization.
        Returns SUMMED log-prob over all label tokens (not averaged).
        """
        logprobs = []

        # Tokenize the context once
        context_tokens = self.tokenizer(text, add_special_tokens=False).input_ids
        context_len = len(context_tokens)

        for label in stance_labels:
            # Joint tokenization of context + label (with leading space for natural continuation)
            label_text = f" {label}"
            full_text = text + label_text
            full_tokens = self.tokenizer(full_text, add_special_tokens=False).input_ids

            # Label span is the difference
            label_token_ids = full_tokens[context_len:]
            if not label_token_ids:
                logprobs.append(-10.0)
                continue

            # Get logits for the full sequence
            inputs = self.tokenizer(full_text, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits[0]  # (seq_len, vocab)

            # Use shifted logits: logits at position i predict token at i+1
            # We want log-probs of label tokens given previous tokens
            label_logprob = 0.0
            valid = True
            for i, tok_id in enumerate(label_token_ids):
                pos = context_len + i - 1  # Shifted: predict token at pos+1 using logits at pos
                if pos < 0 or pos >= logits.shape[0]:
                    valid = False
                    break
                logprob = torch.log_softmax(logits[pos], dim=-1)[tok_id].item()
                label_logprob += logprob  # SUM logprobs (not average)

            if not valid:
                logprobs.append(-10.0)
            else:
                logprobs.append(label_logprob)  # Return SUMMED logprob

        return logprobs


class LlamaCppLM(LocalLM):
    """Local LLM using llama.cpp (best for CPU inference). EXPERIMENTAL."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_threads: int = 4,
        n_gpu_layers: int = 0,
        verbose: bool = False,
    ):
        """
        Initialize llama.cpp model.

        Args:
            model_path: Path to .gguf model file
            n_ctx: Context window size
            n_threads: Number of CPU threads (default 4)
            n_gpu_layers: Number of layers to offload to GPU (0 = CPU only)
            verbose: Print llama.cpp logs
        """
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError("llama-cpp-python not installed. Run: pip install llama-cpp-python")

        logger.info(f"Loading {model_path} with llama.cpp (n_ctx={n_ctx}, n_threads={n_threads}) [EXPERIMENTAL]")

        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            use_mlock=True,  # Keep in RAM
            use_mmap=True,
        )
        logger.info("llama.cpp model loaded successfully")

    def _apply_stop_strings(self, text: str, config: GenerationConfig) -> str:
        """Apply stop strings to generated text."""
        for stop in config.stop_strings:
            if stop in text:
                text = text.split(stop)[0]
                break
        return text.strip()

    def _generate_text(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        """Core generation logic."""
        if config is None:
            config = GenerationConfig()

        output = self.model(
            prompt,
            max_tokens=config.max_new_tokens,
            temperature=config.temperature if config.do_sample else 0.0,
            top_p=config.top_p,
            top_k=config.top_k,
            repeat_penalty=config.repetition_penalty,
            stop=config.stop_strings,
            echo=False,
        )

        text = output["choices"][0]["text"]
        return self._apply_stop_strings(text, config)

    def generate(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        """Generate text from a prompt."""
        return self._generate_text(prompt, config)

    def chat(self, messages: list[dict[str, str]], config: Optional[GenerationConfig] = None) -> str:
        """Generate response from chat messages using llama.cpp chat format."""
        if config is None:
            config = GenerationConfig()

        # For greedy decoding, temperature must be 0.0
        temp = 0.0 if not config.do_sample else config.temperature

        output = self.model.create_chat_completion(
            messages=messages,
            max_tokens=config.max_new_tokens,
            temperature=temp,
            top_p=config.top_p,
            top_k=config.top_k,
            repeat_penalty=config.repetition_penalty,
            stop=config.stop_strings,
        )
        return output["choices"][0]["message"]["content"].strip()

    def logprobs(self, text: str, stance_labels: list[str]) -> list[float]:
        """
        Get log-probabilities using llama.cpp token logprobs.

        Returns SUMMED log-prob over all label tokens (not averaged).
        Uses logprobs=1 (int) for proper handling.
        """
        logprobs = []

        for label in stance_labels:
            input_text = f"{text} {label}"
            output = self.model(
                input_text,
                max_tokens=0,  # Just score the input
                logprobs=1,    # Pass int, not bool
                echo=True,
            )

            # Extract logprobs for the label portion
            tokens_logprobs = output["choices"][0].get("logprobs", {}).get("token_logprobs", [])
            if not tokens_logprobs:
                logprobs.append(-10.0)
                continue

            # Tokenize the label to know how many tokens it has
            label_tokens = self.model.tokenize(f" {label}".encode())
            n_label = len(label_tokens)

            # First token may have None logprob (no previous context), skip it
            if tokens_logprobs[0] is None:
                tokens_logprobs = tokens_logprobs[1:]

            if n_label > 0 and len(tokens_logprobs) >= n_label:
                # Sum logprobs over label tokens (not average)
                label_logprob = sum(tokens_logprobs[-n_label:])
                logprobs.append(label_logprob)
            else:
                logprobs.append(-10.0)

        return logprobs


# -----------------------------------------------------------------------------
# Factory
# -----------------------------------------------------------------------------

def create_local_lm(
    backend: str = "transformers",
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    model_path: str = None,
    **kwargs,
) -> LocalLM:
    """
    Factory function to create a local LM.

    Args:
        backend: "transformers" or "llama.cpp"
        model_name: HF model ID (for transformers)
        model_path: Local .gguf path (for llama.cpp)
        **kwargs: Backend-specific arguments

    Returns:
        LocalLM instance
    """
    if backend == "transformers":
        return TransformersLM(model_name=model_name, **kwargs)
    elif backend == "llama.cpp":
        if model_path is None:
            raise ValueError("model_path required for llama.cpp backend")
        return LlamaCppLM(model_path=model_path, **kwargs)
    else:
        raise ValueError(f"Unknown backend: {backend}")


# -----------------------------------------------------------------------------
# Fallback: Deterministic FakeLM (for testing without model)
# -----------------------------------------------------------------------------

class FakeLM(LocalLM):
    """Deterministic fake LM for testing without a real model."""

    def __init__(self, responses: dict[str, str] = None, seed: int = 42):
        self.responses = responses or {}
        self.seed = seed
        self.call_count = 0
        # Use hashlib for deterministic hashing across processes

    def _deterministic_hash(self, text: str) -> int:
        """Deterministic hash using hashlib (consistent across processes)."""
        return int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**32)

    def _make_rng(self, seed: int) -> np.random.Generator:
        """Create a new deterministic RNG with the given seed."""
        return np.random.default_rng(seed)

    def generate(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        self.call_count += 1
        key = str(self._deterministic_hash(prompt) % 1000)
        if key in self.responses:
            return self.responses[key]

        # Use numpy RNG for deterministic random - create new RNG each call with derived seed
        rng = self._make_rng(self.seed + self.call_count)
        templates = [
            "I understand the argument. It makes me lean more toward stance {}.",
            "That's a good point. My confidence in stance {} increases.",
            "Interesting perspective. I'm now more uncertain but still favor stance {}.",
        ]
        stance = int(rng.integers(0, 3))
        return rng.choice(templates).format(stance)

    def chat(self, messages: list[dict[str, str]], config: Optional[GenerationConfig] = None) -> str:
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return self.generate(prompt, config)

    def logprobs(self, text: str, stance_labels: list[str]) -> list[float]:
        # Deterministic logprobs using hashlib + numpy RNG
        seed = self.seed + self._deterministic_hash(text)
        rng = self._make_rng(seed)
        probs = rng.dirichlet([1.0] * len(stance_labels))
        return np.log(probs).tolist()


# -----------------------------------------------------------------------------
# Main for testing
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Test with FakeLM
    print("=== Testing FakeLM ===")
    fake = FakeLM(seed=42)
    resp = fake.generate("Test prompt")
    print(f"Generate: {resp}")
    logprobs = fake.logprobs("Test text", ["A", "B", "C"])
    print(f"Logprobs: {logprobs}")

    # Test deterministic across processes
    fake2 = FakeLM(seed=42)
    resp2 = fake2.generate("Test prompt")
    print(f"Generate (2nd instance): {resp2}")
    assert resp == resp2, "FakeLM not deterministic across instances!"
    print("Deterministic check: PASSED")

    # Test score_stances
    scores = fake.score_stances("Some context about philosophy", ["compatibilism", "libertarianism", "hard determinism"])
    print(f"Score stances: {scores}")
    assert abs(sum(scores) - 1.0) < 1e-6, "Scores should sum to 1"

    # Test with real model if available
    if len(sys.argv) > 1 and sys.argv[1] == "--real":
        print("\n=== Testing TransformersLM ===")
        try:
            lm = TransformersLM(
                model_name="Qwen/Qwen2.5-1.5B-Instruct",
                device="cpu",
                load_in_4bit=False,
            )
            resp = lm.generate("What is 2+2?")
            print(f"Generate: {resp}")
            logprobs = lm.logprobs("The answer is", ["4", "5", "other"])
            print(f"Logprobs: {logprobs}")
        except Exception as e:
            print(f"Error: {e}")