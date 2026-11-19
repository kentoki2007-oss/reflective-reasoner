#!/usr/bin/env python3
"""
Local LLM wrapper for Reflective Reasoner.

Provides a unified interface for local models (transformers, llama.cpp, etc.)
with proper chat template handling, logprobs extraction, and token budget management.
"""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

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
            self.stop_strings = ["</s>", "<|endoftext|>", "<|im_end|>"]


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


class TransformersLM(LocalLM):
    """Local LLM using Hugging Face transformers."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "cpu",
        dtype: torch.dtype = torch.float16,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
    ):
        """
        Initialize the transformers model.

        Args:
            model_name: HF model identifier or local path
            device: "cpu", "cuda", or "auto"
            dtype: Model dtype (float16, bfloat16, float32)
            load_in_4bit: Use 4-bit quantization (requires bitsandbytes)
            load_in_8bit: Use 8-bit quantization (requires bitsandbytes)
        """
        self.model_name = model_name
        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype

        logger.info(f"Loading {model_name} on {self.device} with dtype {dtype}")

        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        kwargs = {
            "torch_dtype": dtype,
            "device_map": self.device if self.device.type == "cuda" else None,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }

        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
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

        if self.device.type == "cpu" and "device_map" not in kwargs:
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

    def generate(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        """Generate text from a prompt string."""
        if config is None:
            config = GenerationConfig()

        # If prompt looks like it might be a chat, wrap it
        if "\n\nUser:" in prompt or "\n\nAssistant:" in prompt:
            # Assume it's already formatted
            full_prompt = prompt
        else:
            # Wrap as single user turn
            full_prompt = self._build_prompt([{"role": "user", "content": prompt}])

        inputs = self.tokenizer(full_prompt, return_tensors="pt", padding=True)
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

        # Stop at stop strings
        for stop in config.stop_strings:
            if stop in response:
                response = response.split(stop)[0]
                break

        return response.strip()

    def chat(self, messages: list[dict[str, str]], config: Optional[GenerationConfig] = None) -> str:
        """Generate response from chat messages."""
        prompt = self._build_prompt(messages)
        return self.generate(prompt, config)

    def logprobs(self, text: str, stance_labels: list[str]) -> list[float]:
        """
        Get log-probabilities for each stance label.

        This computes P(label | text) by feeding the text + label and extracting
        the log-prob of the label tokens.
        """
        # For each label, compute log-prob of the label given the text
        logprobs = []

        for label in stance_labels:
            # Build input: text + label
            input_text = f"{text} {label}"
            inputs = self.tokenizer(input_text, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits[0]  # (seq_len, vocab)

            # Get log-probs for the label tokens
            label_tokens = self.tokenizer(label, add_special_tokens=False).input_ids
            if not label_tokens:
                logprobs.append(-10.0)
                continue

            # Log-prob of the label sequence (last len(label_tokens) positions)
            # We want the log-prob of generating the label after the text
            text_tokens = self.tokenizer(text, add_special_tokens=False).input_ids
            text_len = len(text_tokens)

            if text_len >= logits.shape[0]:
                logprobs.append(-10.0)
                continue

            # Sum log-probs for label tokens
            label_logprob = 0.0
            for i, tok_id in enumerate(label_tokens):
                pos = text_len + i
                if pos < logits.shape[0]:
                    logprob = torch.log_softmax(logits[pos], dim=-1)[tok_id].item()
                    label_logprob += logprob
                else:
                    label_logprob = -10.0
                    break

            logprobs.append(label_logprob / max(1, len(label_tokens)))  # Average per token

        return logprobs


class LlamaCppLM(LocalLM):
    """Local LLM using llama.cpp (best for CPU inference)."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_threads: int = 16,
        n_gpu_layers: int = 0,
        verbose: bool = False,
    ):
        """
        Initialize llama.cpp model.

        Args:
            model_path: Path to .gguf model file
            n_ctx: Context window size
            n_threads: Number of CPU threads
            n_gpu_layers: Number of layers to offload to GPU (0 = CPU only)
            verbose: Print llama.cpp logs
        """
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError("llama-cpp-python not installed. Run: pip install llama-cpp-python")

        logger.info(f"Loading {model_path} with llama.cpp (n_ctx={n_ctx}, n_threads={n_threads})")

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

    def generate(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        """Generate text from a prompt."""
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
        for stop in config.stop_strings:
            if stop in text:
                text = text.split(stop)[0]
                break
        return text.strip()

    def chat(self, messages: list[dict[str, str]], config: Optional[GenerationConfig] = None) -> str:
        """Generate response from chat messages using llama.cpp chat format."""
        # llama.cpp handles chat formatting internally
        output = self.model.create_chat_completion(
            messages=messages,
            max_tokens=config.max_new_tokens if config else 256,
            temperature=config.temperature if config and config.do_sample else 0.7,
            top_p=config.top_p if config else 0.9,
            top_k=config.top_k if config else 50,
            repeat_penalty=config.repetition_penalty if config else 1.1,
            stop=config.stop_strings if config else ["</s>", "<|endoftext|>"],
        )
        return output["choices"][0]["message"]["content"].strip()

    def logprobs(self, text: str, stance_labels: list[str]) -> list[float]:
        """
        Get log-probabilities using llama.cpp token logprobs.

        Note: llama.cpp logprobs are per-token, we average over label tokens.
        """
        logprobs = []

        for label in stance_labels:
            input_text = f"{text} {label}"
            output = self.model(
                input_text,
                max_tokens=0,  # Just score the input
                logprobs=True,
                echo=True,
            )

            # Extract logprobs for the label portion
            # This is approximate - llama.cpp returns logprobs for all tokens
            tokens_logprobs = output["choices"][0].get("logprobs", {}).get("token_logprobs", [])
            if not tokens_logprobs:
                logprobs.append(-10.0)
                continue

            # Approximate: use the last few token logprobs (the label portion)
            label_tokens = self.model.tokenize(label.encode())
            n_label = len(label_tokens)
            if n_label > 0 and len(tokens_logprobs) >= n_label:
                avg_logprob = sum(tokens_logprobs[-n_label:]) / n_label
                logprobs.append(avg_logprob)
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

    def generate(self, prompt: str, config: Optional[GenerationConfig] = None) -> str:
        self.call_count += 1
        key = str(hash(prompt) % 1000)
        if key in self.responses:
            return self.responses[key]

        import random
        random.seed(self.seed + self.call_count)
        templates = [
            "I understand the argument. It makes me lean more toward stance {}.",
            "That's a good point. My confidence in stance {} increases.",
            "Interesting perspective. I'm now more uncertain but still favor stance {}.",
        ]
        stance = random.randint(0, 2)
        return random.choice(templates).format(stance)

    def chat(self, messages: list[dict[str, str]], config: Optional[GenerationConfig] = None) -> str:
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return self.generate(prompt, config)

    def logprobs(self, text: str, stance_labels: list[str]) -> list[float]:
        import random
        import numpy as np
        random.seed(self.seed + hash(text))
        probs = np.random.dirichlet([1.0] * len(stance_labels))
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