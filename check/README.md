# Checking a change

`check/change.py FOLDER BEFORE AFTER` does it all in one command, for two folders of the project with their builds:

- **words:** both go once through a long saved coding conversation, in the way the server writes, with guesses, but with the saved words. At each measured word they say which would be next and how likely the
  real one is. So one run shows whether the results are the same to the last digit, if not whether they got worse and at what (quoted code, new code, thinking), and the speed at each length.
- **speed:** a few answers of that conversation from saved starts, both in turns, for small gains.
- **server:** the unit tests, the server's answers and errors, and a conversation that comes back from disk.

**Words a round and the cost of a round** go with every writing speed, as the speed alone doesn't say whether guesses got better or rounds cheaper. The first part above prints them, and
`check/rounds.py LOG` makes a table by length from what the server or `--replay` wrote to its error output.

**Speed tests through the server don't save conversations:** start `--serve` without its last argument, the folder. With a folder, the engine writes the conversation before to disk before it reads a new
one, and that counts as reading. It made reads of 25,000 tokens look a third slower. Only a test of real use, such as the long coding task, gets a folder, and then a slow first read after a long conversation is that.

What it needs in `FOLDER` stands at the top of the script. The single checks:

For tests, the engine also takes tokens instead of a chat:

    build/qwen4-marrow MODEL... build/kernels.fatbin 760,6511,314 64

`64+` instead of `64` also prints the 5 best tokens with the logarithms of their chances. `qwen4-marrow MODEL --tensors` lists what is in the file, and `qwen4-marrow MODEL --tokens`
gives the tokens of the text on its input.

With a server running, `check/server.py [URL] [MODEL ...]` tries its answers, `check/long.py FOLDER TOKENS` hides facts in a long text and asks for them (`--fresh` for changes to how it reads), `check/talks.py` whether conversations come back from disk as they were, `check/speed.py` how fast it writes, `check/edit.py FILE` how fast it repeats a file with changes. `check/sizes.sh MODEL TOKENS` compares answers with and without guesses, and `check/repeat.sh MODEL TOKENS` whether the same text gives the same scores each time.

`--replay` repeats the answers of a saved conversation of 13 turns, up to 118,000 tokens, without reading it again. Each time, the same experts are on the card at the start of an answer, so
two versions can be compared. `check/replay.py make FOLDER TEXTS` makes the conversation with a running server, and the first `--replay` saves the starts (3.5 GB):

    build/qwen4-marrow MODEL.gguf build/kernels.fatbin --replay FOLDER speed 11 13    # how fast it writes answers 11 to 13
    build/qwen4-marrow MODEL.gguf build/kernels.fatbin --replay FOLDER words > AFTER  # which words it would choose
    check/replay.py look BEFORE AFTER

`check/record.sh` records what the card does while a build writes in such a conversation, and `check/programs.py BEFORE AFTER` shows what each program takes in two recordings.

`check/pictures.py PICTURE_PART.gguf PICTURE` compares what the engine makes of a picture with the same sums in NumPy. With a NumPy that has a fast library it takes seconds, otherwise minutes.

`blood test` has a state machine, a power cut at every write, and random lives for the saving code, and `check/template.py` compares its prompts with the template
in the model's file.

    build/qwen4-marrow MODEL... build/kernels.fatbin TOKENS 1 trace.bin
    python check/reference.py PART1.gguf PART2.gguf TOKENS trace.bin

Every layer should differ by about 1e-4 or less, which is what the tensor cores round off (one token at a time: 1e-6). It needs Python with `numpy` and `gguf`, takes about 5 minutes for 12 tokens, and
compares at most the first 512. Layers with full attention (3, 7, ...) may differ by 1e-2 to 9e-2 of what they add, because keys and values are kept in 8 bits: with the same rounding in the reference, 3e-4 to 8e-4 are left. With 16 bits it is about 3e-4.

Past 2,048 tokens, full attention only looks at the blocks that the model's index picks. To check that with a short text, allow fewer blocks, and
give the reference the same number; with a range of layers, several of them can run at the same time:

    build/qwen4-marrow MODEL... build/kernels.fatbin TOKENS 1 trace.bin 16 512
    python check/reference.py PART1.gguf PART2.gguf TOKENS trace.bin 16 0-3

`check/tokens.py` compares the tokenizer with the model's own, on files and on odd made-up text. All tokens should be the same.
