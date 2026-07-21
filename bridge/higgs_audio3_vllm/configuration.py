"""Importable Hugging Face configs for the pinned Higgs Audio v3 checkpoint.

The model repository ships equivalent remote-code configs. Keeping these
classes in the installed vLLM plugin makes ModelConfig safely serializable to
the API server's spawned EngineCore process, so serving does not require
``trust_remote_code``.
"""

from __future__ import annotations

from typing import Any

from transformers import LlamaConfig, PretrainedConfig, Qwen3Config


class HiggsAudioEncoderConfig(PretrainedConfig):
    model_type = "higgs_audio_encoder"

    def __init__(
        self,
        num_mel_bins: int = 128,
        encoder_layers: int = 32,
        encoder_attention_heads: int = 20,
        encoder_ffn_dim: int = 5120,
        encoder_layerdrop: float = 0.0,
        d_model: int = 1280,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        activation_function: str = "gelu",
        activation_dropout: float = 0.0,
        scale_embedding: bool = False,
        init_std: float = 0.02,
        max_source_positions: int = 1500,
        pad_token_id: int = 128001,
        frame_rate: int = 25,
        **kwargs: Any,
    ) -> None:
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.num_mel_bins = num_mel_bins
        self.d_model = d_model
        self.encoder_layers = encoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_function = activation_function
        self.activation_dropout = activation_dropout
        self.encoder_layerdrop = encoder_layerdrop
        self.num_hidden_layers = encoder_layers
        self.init_std = init_std
        self.scale_embedding = scale_embedding
        self.max_source_positions = max_source_positions
        self.frame_rate = frame_rate


class HiggsAudio3Config(PretrainedConfig):
    model_type = "higgs_audio_3"
    is_composition = True

    def __init__(
        self,
        text_config: PretrainedConfig | dict[str, Any] | None = None,
        audio_encoder_config: PretrainedConfig | dict[str, Any] | None = None,
        audio_tokenizer_config: PretrainedConfig | dict[str, Any] | None = None,
        audio_adapter_type: str = "stack",
        audio_embed_avg: bool = False,
        audio_decoder_proj_num_layers: int = 0,
        encode_whisper_embed: bool = True,
        encode_audio_in_tokens: bool = False,
        use_delay_pattern: bool = False,
        skip_audio_tower: bool = False,
        use_audio_out_embed_projector: bool = False,
        use_audio_out_self_attention: bool = False,
        audio_num_codebooks: int = 12,
        audio_codebook_size: int = 1024,
        audio_stream_bos_id: int = 1024,
        audio_stream_eos_id: int = 1025,
        audio_bos_token: str = "<|audio_bos|>",
        audio_eos_token: str = "<|audio_eos|>",
        audio_out_bos_token: str = "<|audio_out_bos|>",
        audio_in_token: str = "<|AUDIO|>",
        audio_out_token: str = "<|AUDIO_OUT|>",
        audio_in_token_idx: int = 128015,
        audio_out_token_idx: int = 128016,
        pad_token_id: int = 128001,
        audio_out_bos_token_id: int = 128013,
        audio_eos_token_id: int = 128012,
        projector_temporal_downsample: int = 1,
        projector_type: str = "mlp",
        projector_kernel_size: int | None = None,
        projector_padding: int | None = None,
        chunk_size_seconds: float | None = None,
        encoder_padding_method: str | None = None,
        duplicate_audio_triplet: bool | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(audio_encoder_config, dict):
            audio_dict = dict(audio_encoder_config)
            audio_model_type = audio_dict.pop(
                "model_type", HiggsAudioEncoderConfig.model_type
            )
            if audio_model_type != HiggsAudioEncoderConfig.model_type:
                raise ValueError(
                    "The vLLM STT bridge supports only the published Whisper "
                    f"encoder, not {audio_model_type!r}"
                )
            audio_encoder_config = HiggsAudioEncoderConfig(**audio_dict)
        elif audio_encoder_config is None:
            audio_encoder_config = HiggsAudioEncoderConfig()

        if isinstance(text_config, dict):
            text_dict = dict(text_config)
            text_model_type = text_dict.pop("model_type", "qwen3")
            if text_model_type != "qwen3":
                raise ValueError(
                    "The vLLM STT bridge supports only the published Qwen3 "
                    f"decoder, not {text_model_type!r}"
                )
            text_config = Qwen3Config(**text_dict)
        elif text_config is None:
            # Matches the upstream config's fallback; the pinned checkpoint
            # always supplies its Qwen3 config explicitly.
            text_config = LlamaConfig()

        if audio_adapter_type != "stack":
            raise ValueError(
                f"Unsupported audio adapter type: {audio_adapter_type!r}"
            )

        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.text_config = text_config
        self.audio_encoder_config = audio_encoder_config
        self.audio_tokenizer_config = audio_tokenizer_config
        self.audio_adapter_type = audio_adapter_type
        self.audio_embed_avg = audio_embed_avg
        self.audio_decoder_proj_num_layers = audio_decoder_proj_num_layers
        self.encode_whisper_embed = encode_whisper_embed
        self.encode_audio_in_tokens = encode_audio_in_tokens
        self.use_delay_pattern = use_delay_pattern
        self.skip_audio_tower = skip_audio_tower
        self.use_audio_out_embed_projector = use_audio_out_embed_projector
        self.use_audio_out_self_attention = use_audio_out_self_attention
        self.audio_num_codebooks = audio_num_codebooks
        self.audio_codebook_size = audio_codebook_size
        self.audio_bos_token = audio_bos_token
        self.audio_eos_token = audio_eos_token
        self.audio_out_bos_token = audio_out_bos_token
        self.audio_in_token = audio_in_token
        self.audio_out_token = audio_out_token
        self.audio_in_token_idx = audio_in_token_idx
        self.audio_out_token_idx = audio_out_token_idx
        self.audio_stream_bos_id = audio_stream_bos_id
        self.audio_stream_eos_id = audio_stream_eos_id
        self.audio_out_bos_token_id = audio_out_bos_token_id
        self.audio_eos_token_id = audio_eos_token_id
        self.projector_temporal_downsample = projector_temporal_downsample
        self.projector_type = projector_type
        self.projector_kernel_size = projector_kernel_size
        self.projector_padding = projector_padding
        self.tps = (
            self.audio_encoder_config.frame_rate
            / self.projector_temporal_downsample
        )
        self.chunk_size_seconds = (
            30.0 if chunk_size_seconds is None else chunk_size_seconds
        )
        self.encoder_padding_method = (
            "max_length"
            if encoder_padding_method is None
            else encoder_padding_method
        )
        self.duplicate_audio_triplet = (
            True if duplicate_audio_triplet is None else duplicate_audio_triplet
        )
