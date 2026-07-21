"""vLLM plugin entry point."""


def register() -> None:
    """Register Higgs Audio v3 without importing model code in the parent."""
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    from .configuration import HiggsAudio3Config, HiggsAudioEncoderConfig

    AutoConfig.register(
        HiggsAudioEncoderConfig.model_type,
        HiggsAudioEncoderConfig,
        exist_ok=True,
    )
    AutoConfig.register(
        HiggsAudio3Config.model_type,
        HiggsAudio3Config,
        exist_ok=True,
    )
    ModelRegistry.register_model(
        "HiggsAudio3Model",
        "higgs_audio3_vllm.model:HiggsAudio3Model",
    )
