"""Inference-only vLLM implementation of BosonAI Higgs Audio v3 STT.

The audio path deliberately mirrors the pinned Transformers implementation:
Whisper-large-v3 features, contiguous four-second chunks, eager Whisper
encoder attention, average-pooling by two, and the depthwise-convolution MLP
projector.  The text decoder is vLLM's native Qwen3 implementation.
"""

from __future__ import annotations

import copy
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature
from transformers.models.whisper import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer

from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict, PromptType, TokensPrompt
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsPP,
    SupportsTranscription,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    NestedTensors,
)
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
)
from vllm.renderers import TokenizeParams
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import cached_tokenizer_from_config


DEFAULT_PROMPT = (
    "Transcribe the speech. Output only the spoken words in lowercase "
    "with no punctuation."
)
AUDIO_PLACEHOLDER = "<|AUDIO|>"
AUDIO_TOKEN_ID = 151672
SAMPLE_RATE = 16_000
CHUNK_SECONDS = 4.0
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_SECONDS)


def _processor_path(model_id: str) -> str:
    override = os.getenv("HIGGS_AUDIO_WHISPER_PROCESSOR")
    if override:
        path = Path(override).expanduser().resolve()
        if not (path / "preprocessor_config.json").is_file():
            raise FileNotFoundError(
                "HIGGS_AUDIO_WHISPER_PROCESSOR does not contain "
                f"preprocessor_config.json: {path}"
            )
        return str(path)

    model_path = Path(model_id).expanduser()
    candidates = (
        model_path / "whisper-large-v3-processor",
        model_path.parent / "whisper-large-v3-processor",
    )
    for path in candidates:
        if (path / "preprocessor_config.json").is_file():
            return str(path.resolve())

    raise FileNotFoundError(
        "Could not locate the pinned Whisper feature extractor. Set "
        "HIGGS_AUDIO_WHISPER_PROCESSOR to its local directory."
    )


@lru_cache(maxsize=8)
def _load_feature_extractor(path: str) -> WhisperFeatureExtractor:
    return WhisperFeatureExtractor.from_pretrained(path, local_files_only=True)


def _ceil_to_nearest(n: int, multiple: int) -> int:
    return (n + multiple - 1) // multiple * multiple


def _fix_and_round_time_dim(
    audio_features: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    round_to: int = 16,
    pad_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact inference subset of the checkpoint's collator helper."""
    if audio_features.ndim != 3:
        raise ValueError("audio_features must have shape (batch, mel, time)")

    batch, _, feature_time = audio_features.shape
    if attention_mask is None:
        attention_mask = (audio_features != pad_value).any(dim=1).to(torch.int32)
    if attention_mask.ndim != 2 or attention_mask.shape[0] != batch:
        raise ValueError("attention_mask must have shape (batch, time)")

    mask_time = attention_mask.shape[-1]
    if mask_time == feature_time + 1:
        if bool((attention_mask[:, -1] == 0).all()):
            attention_mask = attention_mask[:, :-1]
            mask_time -= 1
        else:
            audio_features = F.pad(audio_features, (0, 1), value=pad_value)
            feature_time += 1
    elif feature_time == mask_time + 1:
        if bool((audio_features[:, :, -1] == pad_value).all()):
            audio_features = audio_features[:, :, :-1]
            feature_time -= 1
        else:
            attention_mask = F.pad(attention_mask, (0, 1), value=0)
            mask_time += 1

    target = max(feature_time, mask_time)
    if feature_time < target:
        audio_features = F.pad(
            audio_features, (0, target - feature_time), value=pad_value
        )
    if mask_time < target:
        attention_mask = F.pad(attention_mask, (0, target - mask_time), value=0)

    rounded = _ceil_to_nearest(target, round_to)
    if rounded != target:
        audio_features = F.pad(
            audio_features, (0, rounded - target), value=pad_value
        )
        attention_mask = F.pad(attention_mask, (0, rounded - target), value=0)

    return audio_features, attention_mask.to(torch.int32)


def _audio_token_lengths(mel_lengths: torch.Tensor) -> torch.Tensor:
    """Whisper conv -> avg-pool -> projector length arithmetic."""
    after_conv = (mel_lengths - 1) // 2 + 1
    after_pool = (after_conv - 2) // 2 + 1
    after_projector = (after_pool - 1) // 2 + 1
    return after_projector.clamp_min(0).to(torch.long)


class HiggsAudio3ProcessingInfo(BaseProcessingInfo):
    def get_default_tok_params(self) -> TokenizeParams:
        return super().get_default_tok_params().with_kwargs(
            add_special_tokens=False
        )

    def get_feature_extractor(self, **_: object) -> WhisperFeatureExtractor:
        return _load_feature_extractor(_processor_path(self.model_id))

    def get_hf_processor(self, **kwargs: object) -> WhisperFeatureExtractor:
        return self.get_feature_extractor(**kwargs)

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(
            target_sr=SAMPLE_RATE,
            target_channels=1,
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}


class HiggsAudio3DummyInputsBuilder(
    BaseDummyInputsBuilder[HiggsAudio3ProcessingInfo]
):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return AUDIO_PLACEHOLDER * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        count = mm_counts.get("audio", 0)
        return {
            "audio": self._get_dummy_audios(
                length=CHUNK_SAMPLES,
                num_audios=count,
                overrides=mm_options.get("audio"),
            )
        }


class HiggsAudio3MultiModalProcessor(
    BaseMultiModalProcessor[HiggsAudio3ProcessingInfo]
):
    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        prompt_ids = self.info.get_tokenizer().encode(
            prompt, add_special_tokens=False
        )
        audios = mm_data.get("audios", [])
        if not audios:
            return BatchFeature({"input_ids": [prompt_ids]})
        if not isinstance(audios, list):
            raise TypeError("Expected parsed audio inputs as a list")

        flat_chunks: list[np.ndarray] = []
        chunk_counts: list[int] = []
        for audio in audios:
            waveform = np.asarray(audio, dtype=np.float32).reshape(-1)
            if waveform.size == 0:
                raise ValueError("Empty audio inputs are not supported")
            chunks = [
                np.ascontiguousarray(waveform[start : start + CHUNK_SAMPLES])
                for start in range(0, waveform.size, CHUNK_SAMPLES)
            ]
            chunk_counts.append(len(chunks))
            flat_chunks.extend(chunks)

        feature_extractor = self.info.get_feature_extractor(**mm_kwargs)
        feature_output = feature_extractor(
            flat_chunks,
            sampling_rate=SAMPLE_RATE,
            return_attention_mask=True,
            padding="longest",
            return_tensors="pt",
        )
        features, feature_mask = _fix_and_round_time_dim(
            feature_output["input_features"],
            feature_output.get("attention_mask"),
            round_to=16,
            pad_value=0.0,
        )
        token_lengths = _audio_token_lengths(feature_mask.sum(dim=-1))

        return BatchFeature(
            {
                "input_ids": [prompt_ids],
                "audio_features": features,
                "audio_feature_attention_mask": feature_mask,
                "audio_token_lengths": token_lengths,
                "audio_chunk_counts": torch.tensor(
                    chunk_counts, dtype=torch.long
                ),
            }
        )

    def _hf_processor_applies_updates(
        self,
        prompt_text: str,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        tokenization_kwargs: Mapping[str, object],
    ) -> bool:
        return False

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        chunk_counts = hf_inputs.get(
            "audio_chunk_counts", torch.empty(0, dtype=torch.long)
        )
        return {
            "audio_features": MultiModalFieldConfig.flat_from_sizes(
                "audio", chunk_counts
            ),
            "audio_feature_attention_mask": (
                MultiModalFieldConfig.flat_from_sizes("audio", chunk_counts)
            ),
            "audio_token_lengths": MultiModalFieldConfig.flat_from_sizes(
                "audio", chunk_counts
            ),
            "audio_chunk_counts": MultiModalFieldConfig.batched("audio"),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        data = out_mm_kwargs.get_data()
        chunk_counts = data.get(
            "audio_chunk_counts", torch.empty(0, dtype=torch.long)
        )
        chunk_ends = torch.cumsum(chunk_counts, dim=0, dtype=torch.long)
        chunk_starts = torch.cat(
            (torch.zeros(1, dtype=torch.long), chunk_ends)
        )
        token_lengths = data.get(
            "audio_token_lengths", torch.empty(0, dtype=torch.long)
        )

        def replacement(item_idx: int) -> list[int]:
            start = int(chunk_starts[item_idx])
            end = int(chunk_starts[item_idx + 1])
            count = int(token_lengths[start:end].sum())
            if count <= 0:
                raise ValueError("Audio is too short to produce an embedding")
            return [AUDIO_TOKEN_ID] * count

        return [
            PromptReplacement(
                modality="audio",
                target=AUDIO_PLACEHOLDER,
                replacement=replacement,
            )
        ]


class HiggsWhisperEncoder(nn.Module):
    """Pinned Higgs Whisper encoder, using Transformers eager attention."""

    def __init__(self, config: object):
        super().__init__()
        # Build from the encoder fields only. Passing the composite config's
        # serialized generation fields through is invalid in Transformers 5
        # (several are explicitly null in the pinned checkpoint).
        whisper_config = WhisperConfig(
            num_mel_bins=config.num_mel_bins,
            encoder_layers=config.encoder_layers,
            encoder_attention_heads=config.encoder_attention_heads,
            encoder_ffn_dim=config.encoder_ffn_dim,
            encoder_layerdrop=config.encoder_layerdrop,
            d_model=config.d_model,
            dropout=config.dropout,
            attention_dropout=config.attention_dropout,
            activation_function=config.activation_function,
            activation_dropout=config.activation_dropout,
            scale_embedding=config.scale_embedding,
            init_std=config.init_std,
            max_source_positions=config.max_source_positions,
            pad_token_id=config.pad_token_id,
        )
        # The model card explicitly pins eager attention. The checkpoint's
        # bool 4-D padding mask is passed through exactly as in remote code.
        whisper_config._attn_implementation = "eager"
        self.config = whisper_config
        self.num_mel_bins = whisper_config.num_mel_bins
        self.max_source_positions = whisper_config.max_source_positions
        dim = whisper_config.d_model
        self.conv1 = nn.Conv1d(
            self.num_mel_bins, dim, kernel_size=3, padding=1
        )
        self.conv2 = nn.Conv1d(
            dim, dim, kernel_size=3, stride=2, padding=1
        )
        self.embed_positions = nn.Embedding(self.max_source_positions, dim)
        self.embed_positions.requires_grad_(False)
        self.layers = nn.ModuleList(
            [
                WhisperEncoderLayer(whisper_config)
                for _ in range(whisper_config.encoder_layers)
            ]
        )
        self.avg_pooler = nn.AvgPool1d(2, stride=2)
        self.layer_norm = nn.LayerNorm(dim)

    @property
    def dtype(self) -> torch.dtype:
        return self.conv1.weight.dtype

    def forward(
        self,
        input_features: torch.Tensor,
        feature_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        input_features = input_features.to(
            device=self.conv1.weight.device, dtype=self.conv1.weight.dtype
        )
        hidden = F.gelu(self.conv1(input_features))
        hidden = F.gelu(self.conv2(hidden)).transpose(1, 2)
        seq_len = hidden.shape[1]
        if seq_len > self.max_source_positions:
            raise ValueError(
                f"Audio feature sequence {seq_len} exceeds Whisper limit "
                f"{self.max_source_positions}"
            )
        hidden = hidden + self.embed_positions.weight[:seq_len].unsqueeze(0)

        valid_conv_lengths = (
            (feature_attention_mask.sum(dim=-1) - 1) // 2 + 1
        )
        key_mask = torch.arange(seq_len, device=hidden.device).unsqueeze(0) < (
            valid_conv_lengths.to(hidden.device).unsqueeze(1)
        )
        attention_mask = key_mask[:, None, None, :].expand(
            hidden.shape[0], 1, seq_len, seq_len
        )

        for layer in self.layers:
            hidden = layer(hidden, attention_mask=attention_mask)

        hidden = self.avg_pooler(hidden.transpose(1, 2)).transpose(1, 2)
        return self.layer_norm(hidden)


class HiggsAudioFeatureProjector(nn.Module):
    def __init__(self, config: object):
        super().__init__()
        audio_dim = config.audio_encoder_config.d_model
        text_dim = config.text_config.hidden_size
        stride = int(config.projector_temporal_downsample)
        projector_type = config.projector_type
        if projector_type != "mlp" or stride != 2:
            raise ValueError(
                "This bridge is pinned to the published v3 STT "
                f"projector (mlp, stride=2), got {projector_type!r}, {stride}"
            )
        self.temporal = nn.Conv1d(
            audio_dim,
            audio_dim,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=audio_dim,
            bias=True,
        )
        self.linear1 = nn.Linear(audio_dim, 2048, bias=True)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(2048, text_dim, bias=True)

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        hidden = self.temporal(audio_features.transpose(1, 2)).transpose(1, 2)
        return self.linear2(self.relu(self.linear1(hidden)))


def _pad_concat_3d(
    values: torch.Tensor | list[torch.Tensor] | list[list[torch.Tensor]],
) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        if values.ndim > 3:
            # Flatten every batch/item axis while keeping (mel, time).
            values = values.flatten(0, -3)
        return values
    flattened = [_pad_concat_3d(value) for value in values]
    max_time = max(value.shape[-1] for value in flattened)
    flattened = [value.reshape(-1, *value.shape[-2:]) for value in flattened]
    return torch.cat(
        [F.pad(value, (0, max_time - value.shape[-1])) for value in flattened]
    )


def _pad_concat_2d(
    values: torch.Tensor | list[torch.Tensor] | list[list[torch.Tensor]],
) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        if values.ndim > 2:
            # Flatten every batch/item axis while keeping the time axis.
            values = values.flatten(0, -2)
        return values
    flattened = [_pad_concat_2d(value) for value in values]
    max_time = max(value.shape[-1] for value in flattened)
    flattened = [value.reshape(-1, value.shape[-1]) for value in flattened]
    return torch.cat(
        [F.pad(value, (0, max_time - value.shape[-1])) for value in flattened]
    )


@MULTIMODAL_REGISTRY.register_processor(
    HiggsAudio3MultiModalProcessor,
    info=HiggsAudio3ProcessingInfo,
    dummy_inputs=HiggsAudio3DummyInputsBuilder,
)
class HiggsAudio3Model(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsTranscription,
):
    """Higgs Audio v3 STT with a native vLLM Qwen3 decoder."""

    supported_languages = {"en": "English"}
    supports_transcription_only = True
    packed_modules_mapping = Qwen3ForCausalLM.packed_modules_mapping

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "embed_tokens.": "language_model.model.embed_tokens.",
            "layers.": "language_model.model.layers.",
            "norm.": "language_model.model.norm.",
            "audio_decoder_proj.text_lm_head.": "language_model.lm_head.",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return "<|audio_bos|><|AUDIO|><|audio_eos|>"
        raise ValueError("Only audio is supported")

    @classmethod
    def get_speech_to_text_config(
        cls,
        model_config: ModelConfig,
        task_type: Literal["transcribe", "translate"],
    ) -> SpeechToTextConfig:
        return SpeechToTextConfig(
            sample_rate=SAMPLE_RATE,
            # Keep the complete recording in one decoder context. Four-second
            # encoder chunking happens inside the multimodal processor.
            max_audio_clip_s=None,
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        samples = max(1, math.ceil(audio_duration_s * SAMPLE_RATE))
        full_chunks, final_samples = divmod(samples, CHUNK_SAMPLES)
        chunk_sizes = [CHUNK_SAMPLES] * full_chunks
        if final_samples:
            chunk_sizes.append(final_samples)
        total = 0
        for size in chunk_sizes:
            mel = size // 160
            mel = max(1, mel)
            total += int(_audio_token_lengths(torch.tensor([mel]))[0])
        return total

    @classmethod
    def get_generation_prompt(
        cls,
        audio: np.ndarray,
        model_config: ModelConfig,
        stt_config: SpeechToTextConfig,
        language: str | None,
        task_type: Literal["transcribe", "translate"],
        request_prompt: str,
        to_language: str | None,
    ) -> PromptType:
        if task_type != "transcribe":
            raise ValueError("Higgs Audio v3 STT supports transcription only")
        tokenizer = cached_tokenizer_from_config(model_config)
        instruction = request_prompt.strip() if request_prompt else DEFAULT_PROMPT
        prompt = (
            f"<|im_start|>user\n{instruction}"
            f"{cls.get_placeholder_str('audio', 0)}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        return TokensPrompt(
            prompt_token_ids=tokenizer.encode(
                prompt, add_special_tokens=False
            ),
            multi_modal_data={"audio": audio},
        )

    @classmethod
    def post_process_output(cls, text: str) -> str:
        if not text:
            return ""
        parts = text.split("assistant\n")
        result = parts[-1] if len(parts) > 1 else text
        result = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL)
        if "<think>" in result:
            result = result[result.index("<think>") + len("<think>") :]
        result = re.sub(r"<\|.*?\|>", "", result).strip()
        return _fix_repetition_loops(result)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config
        self.multimodal_config = vllm_config.model_config.multimodal_config
        if self.multimodal_config is None:
            raise ValueError("Higgs Audio v3 requires multimodal processing")

        self.configure_mm_token_handling(
            self.config.text_config.vocab_size,
            [self.config.audio_in_token_idx],
        )

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = HiggsWhisperEncoder(
                self.config.audio_encoder_config
            )
            self.audio_encoder_proj = HiggsAudioFeatureProjector(self.config)

        text_config = copy.deepcopy(self.config.text_config)
        # The checkpoint contains a distinct text_lm_head tensor even though
        # its serialized config incorrectly says that embeddings are tied.
        text_config.tie_word_embeddings = False
        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3ForCausalLM(
                vllm_config=vllm_config.with_hf_config(
                    text_config, architectures=["Qwen3ForCausalLM"]
                ),
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model.",
            connector="audio_encoder_proj.",
            tower_model="audio_tower.",
        )

    def _process_audio(
        self,
        audio_features: NestedTensors,
        feature_mask: NestedTensors,
        token_lengths: torch.Tensor,
        chunk_counts: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        features = _pad_concat_3d(audio_features)
        masks = _pad_concat_2d(feature_mask)
        token_lengths = token_lengths.reshape(-1).to(torch.long)
        chunk_counts = chunk_counts.reshape(-1).to(torch.long)

        encoder_batch = int(os.getenv("HIGGS_AUDIO_ENCODER_BATCH_SIZE", "16"))
        projected: list[torch.Tensor] = []
        for start in range(0, features.shape[0], encoder_batch):
            end = min(start + encoder_batch, features.shape[0])
            encoded = self.audio_tower(features[start:end], masks[start:end])
            projected.append(self.audio_encoder_proj(encoded))
        embeddings = torch.cat(projected, dim=0)

        max_tokens = embeddings.shape[1]
        valid = torch.arange(max_tokens, device=embeddings.device)[None, :] < (
            token_lengths.to(embeddings.device)[:, None]
        )
        flat_embeddings = embeddings[valid]
        original_lengths = [
            int(lengths.sum())
            for lengths in token_lengths.split(chunk_counts.tolist())
        ]
        return flat_embeddings.split(original_lengths)

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_features = kwargs.pop("audio_features", None)
        if audio_features is None:
            return []
        return self._process_audio(
            audio_features=audio_features,
            feature_mask=kwargs.pop("audio_feature_attention_mask"),
            token_lengths=kwargs.pop("audio_token_lengths"),
            chunk_counts=kwargs.pop("audio_chunk_counts"),
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if not multimodal_embeddings:
            return inputs_embeds
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=[
                "audio_decoder_proj.audio_lm_head.",
                "audio_codebook_embeddings.",
            ],
        )
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


def _cap_consecutive_words(text: str, max_repeat: int = 3) -> str:
    words = text.split()
    result: list[str] = []
    for word in words:
        if result and result[-1] == word:
            count = 1
            for previous in reversed(result):
                if previous == word:
                    count += 1
                else:
                    break
            if count < max_repeat:
                result.append(word)
        else:
            result.append(word)
    return " ".join(result)


def _collapse_ngram(words: list[str], n: int, max_rep: int) -> list[str]:
    output: list[str] = []
    i = 0
    while i < len(words):
        if len(output) >= n and i + n <= len(words) and words[i : i + n] == output[-n:]:
            repetitions = 1
            while (
                len(output) >= n * (repetitions + 1)
                and output[
                    -n * (repetitions + 1) : len(output) - n * repetitions
                ]
                == output[-n:]
            ):
                repetitions += 1
            if repetitions >= max_rep:
                i += n
                continue
        output.append(words[i])
        i += 1
    return output


def _fix_repetition_loops(text: str) -> str:
    text = _cap_consecutive_words(text, max_repeat=3)
    words = text.split()
    for n in range(16, 0, -1):
        words = _collapse_ngram(words, n, 3 if n == 1 else 2)
    return " ".join(words)
