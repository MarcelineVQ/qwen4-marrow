# Changes

The middle number goes up for something new, or something that you have to change on your side; the last one for fixes, speed and texts. Before 1.0.0 anything can still change.

## 0.4.0, 2026-12-31

- Writing is about 11% faster in a long coding conversation: up to 7 guesses at a time, before 3, as long as the model is sure of all of them together. The scores can differ in the last digits from 0.3.0.
- Reading 65 to 2,048 tokens is about 27% faster, as the engine leaves out missing experts that hardly any word wants, up to 1% of a layer's weights. We measured no worse answers, but the same text can get a slightly
  different one another time. `leave-out = 0` in `models.toml` turns it off: see [Leaving out experts](README.md#leaving-out-experts-for-faster-short-reads).
- Reading up to 64 tokens is 16 to 46% faster.
- `"save": false` keeps a conversation off the disk, `POST /v1/chat/forget` deletes one from there, and `"prompt_cache_key"` lets it find all files of a conversation.
- Saving a conversation writes 43% less to the disk, so another one after a long one starts sooner.
- An option for computers with a second SSD: with a copy of the model there (`copy = "..."`), the first request after loading is read about a third sooner.
- Calls of tools are sent while they are written, and one that is broken can be sent back to the model.
- `check/rounds.py` shows how many words a round of guessing brings and what it costs.

## 0.3.0, 2026-12-30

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
