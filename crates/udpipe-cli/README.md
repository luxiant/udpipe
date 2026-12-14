# udpipe-resf-cli

Unified pure safe Rust command-line interface (`udpipe-resf`) and testable library (`udpipe_resf_cli`) for tokenization, tagging, lemmatization, dependency parsing, evaluation, REST serving, training, and offline model conversion.

This crate is a Layer 6 component of [`udpipe-resf`](https://github.com/luxiant/udpipe). Install it to run the `udpipe-resf` binary; enable `--features train` to include the `train` and `convert` subcommands.

## Usage

```bash
cargo install udpipe-resf-cli
udpipe-resf run --tokenize --tag --parse model.udpipe2 input.txt
```

To include neural training and legacy model conversion:

```bash
cargo install udpipe-resf-cli --features train
udpipe-resf convert --input-dir legacy_model_dir --output model.udpipe2
```

## License

Licensed under `MPL-2.0`. See the root [LICENSE](https://github.com/luxiant/udpipe/blob/main/LICENSE) for details.
