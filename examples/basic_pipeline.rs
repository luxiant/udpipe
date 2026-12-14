//! Basic inference, multi-format serialization, detokenization, and evaluation example.
//!
//! Run with: `cargo run --example basic_pipeline`

// DD:DQ-82 — Provide runnable inference, multi-format output, and evaluation example.

use udpipe_resf::{
    Detokenizer, Evaluator, METRIC_NAMES, NoopModelBackend, Pipeline, UdpipeError, UdpipeResult,
    new_input_format, new_output_format,
};

fn main() -> UdpipeResult<()> {
    let raw_text = "UDPipe runs in pure safe Rust. It outputs CoNLL-U, EPE, and Matxin!\n";

    // 1. Tokenize raw text using the built-in generic rule tokenizer.
    let mut reader = new_input_format("generic_tokenizer")?;
    reader.reset_document(Some("example-doc"));
    let mut sentences = reader.read_sentences(raw_text)?;

    // 2. Restore spacing heuristics with Detokenizer and serialize to CoNLL-U.
    let detokenizer = Detokenizer::new(raw_text);
    let mut conllu_writer = new_output_format("conllu")?;
    let mut conllu_buf = Vec::new();
    for sentence in &mut sentences {
        detokenizer.detokenize(sentence)?;
        conllu_writer.write_sentence(sentence, &mut conllu_buf)?;
    }
    conllu_writer.finish_document(&mut conllu_buf)?;
    let conllu_text =
        String::from_utf8(conllu_buf).map_err(|err| UdpipeError::Unicode(err.to_string()))?;

    println!("=== CoNLL-U Output ===\n{conllu_text}");

    // 3. Convert CoNLL-U through Pipeline into horizontal, EPE JSON, and Matxin XML.
    let backend = NoopModelBackend;
    for fmt in ["horizontal", "epe", "matxin"] {
        let pipeline = Pipeline::new(&backend, "conllu", Pipeline::NONE, Pipeline::NONE, fmt)?;
        let rendered = pipeline.process(&conllu_text)?;
        println!("=== Output format: {fmt} ===\n{rendered}");
    }

    // 4. Evaluate with the official 13-metric Universal Dependencies evaluator.
    let report = Evaluator::evaluate_conllu(&conllu_text, &conllu_text)?;
    println!(
        "=== Official {} UD Metrics ===\n{}",
        METRIC_NAMES.len(),
        report.format_table()
    );

    Ok(())
}
