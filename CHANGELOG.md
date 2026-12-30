# Changes

The middle number goes up for something new, or something that you have to change on your side; the last one for fixes, speed and texts. Before 1.0.0 anything can still change.

## 0.2.0, 2026-12-29

- The server reads pictures (PNG, JPEG, WebP, GIF, BMP), also from Pi. This needs the picture part of the model, 0.9 GB, and `pictures = "..."` in `models.toml`: see [Pictures](README.md#pictures).
  Reading and writing text is as fast as before, with the same words.
- `qwen4-marrow --version`.

## 0.1.0, 2026-12-29

The first public version: text only. A chat, a server that works like OpenAI's, conversations of up to 196,608 tokens, also kept on disk.
