# Changes

The middle number goes up for something new, or something that you have to change on your side; the last one for fixes, speed and texts. Before 1.0.0 anything can still change.

## 0.3.0, not released yet

- Conversations of up to 409,600 tokens, before 196,608. To use that in Pi, set `"contextWindow": 409600` in its `models.json`. Short conversations are as fast as before, with the same words.
- Looking at a picture is 2.7 times faster for full HD, 2.8 times for a page of 1280 x 1813.
- With a folder for conversations: a long beginning that conversations share, such as the instructions of a coding agent, is loaded instead of read again, and pictures that were looked at before are not looked at again.
  This shortens the wait in a new session, and after a program has shortened a conversation.
- A sign of life after each picture and each part of a long text, so that programs don't hang up. If they do, the engine stops looking at pictures, and the same request doesn't start over.
- Requests may be 128 MB, before 32, for many pictures.
- Conversations that 0.2.0 saved can't be loaded: they are read again once. Their files go when room is needed, or delete them.
- `check/no-card.sh` checks the programs for pictures without a graphics card.

## 0.2.0, 2026-12-29

- The server reads pictures (PNG, JPEG, WebP, GIF, BMP), also from Pi. This needs the picture part of the model, 0.9 GB, and `pictures = "..."` in `models.toml`: see [Pictures](README.md#pictures).
  Reading and writing text is as fast as before, with the same words.
- `qwen4-marrow --version`.

## 0.1.0, 2026-12-29

The first public version: text only. A chat, a server that works like OpenAI's, conversations of up to 196,608 tokens, also kept on disk.
