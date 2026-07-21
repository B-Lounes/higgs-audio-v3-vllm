# Validation note

The bridge was compared with the pinned Transformers inference path using two
LibriSpeech clips and greedy decoding. The generated token suffixes and the
post-processed text matched for both clips. A multipart request through the
OpenAI-compatible endpoint returned the same text.

The serving profile was tested as eight separate BF16 processes, one per AMD
MI210 GPU. The repository does not include the checkpoint, audio clips, raw
logs, endpoint addresses or scheduler records; those stay outside Git.
