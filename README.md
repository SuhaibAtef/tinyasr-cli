# TinyASR CLI

An independent Rust command-line program for the [TinyASR engine](https://github.com/dkaraush/tinyasr). It transcribes local audio or video and emits timestamped JSON or plain text. It uses FFmpeg to read media and local model files during transcription.

## Install and run

From a Git checkout, install Rust and FFmpeg, then run:

```sh
cargo install --path . --locked
scripts/download-tinyasr-model.sh --list
scripts/download-tinyasr-model.sh ar
tinyasr-cli transcribe lecture.wav --model ar --language ar --threads 4 --format json
```

The download helper verifies the official model files with SHA-256. Models go in `./tinyasr-models` by default. To use another directory, pass it as the second argument to the helper and use `--model-dir` at transcription time. A model contains its language definitions. Omit `--language` to let the engine select one of the model’s languages. Use `--ffmpeg` to select a particular FFmpeg executable.

Pass multiple filenames to load the model once. Each recording is decoded into memory independently.

## GPU acceleration

The standard build uses the CPU. Build with GPU support to offload larger recognition matrix operations:

```sh
cargo install --path . --locked --features gpu
tinyasr-cli transcribe lecture.wav --model ar --language ar --device gpu
```

The GPU build uses Metal on macOS and Vulkan on Linux and Windows. Install a compatible graphics driver for your GPU. `--device auto` is the default and uses the CPU if GPU initialization fails. `--device cpu` forces the CPU, `--device gpu` requires a hardware adapter, and `--device gpu:N` selects the zero-based index, with discrete GPUs listed first. `TINYASR_DEVICE` also sets the device. Adapter selection goes to stderr and JSON stays on stdout.

FFmpeg decoding, voice activity detection, beam search, and small matrix operations run on the CPU. GPU multiplication uses floating-point activations. Words and timings can differ slightly from the CPU's quantized inference. Speed depends on the adapter, recording, and upload and readback costs.

## JSON interface

With `--format json`, stdout contains one JSON object per successful input, one per line. Times are seconds relative to the file’s start. In schema version 1, the fields are `schema_version`, `input`, `language`, `duration`, and `segments`. Each segment has `start`, `end`, `text`, and `words`. Each word has `start`, `end`, and `text`.

```json
{"schema_version":1,"input":"lecture.wav","language":"ar","duration":12.5,"segments":[{"start":0.4,"end":0.9,"text":"سلام!","words":[{"start":0.4,"end":0.9,"text":"سلام!"}]}]}
```

A record can have an empty segment list. For batch jobs, failed input files produce a diagnostic on stderr and the CLI continues with subsequent inputs. Exit status 3 means at least one recording failed, while status 1 denotes a setup or output failure. An invocation with no errors exits 0. Argument errors exit 2.

## License and source

This CLI and the vendored TinyASR engine are GPL-3.0-or-later. [LICENSE](LICENSE) contains the GPL text. The engine comes from the [pinned upstream revision](vendor/tinyasr/UPSTREAM) with a local GPU patch dated 2026-12-10. The recognition models are downloaded from the same revision under GPL-3.0-or-later. Silero VAD is [MIT-licensed](https://github.com/snakers4/silero-vad/blob/master/LICENSE). Model weights and FFmpeg are obtained separately. When redistributing a binary, make the corresponding source and required notices available under the applicable license terms.
