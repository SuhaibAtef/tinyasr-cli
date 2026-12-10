use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use flate2::read::GzDecoder;
use serde::Serialize;
use tinyasr::{DEFAULT_BEAM, Files, Models, SAMPLE_RATE, Transcription};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Transcribe one or more recordings with a locally installed TinyASR model.
    Transcribe {
        /// Local audio or video files. JSON output contains one record per input.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Recognition model ID. Use the model downloader to list available IDs.
        #[arg(long, default_value = "ar")]
        model: String,
        /// Language code supported by the model. Omit to let the model choose.
        #[arg(long)]
        language: Option<String>,
        #[arg(long, default_value = "tinyasr-models")]
        model_dir: PathBuf,
        #[arg(long, default_value = "ffmpeg")]
        ffmpeg: PathBuf,
        #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u8).range(1..=64))]
        threads: u8,
        /// Where inference runs: auto, cpu, gpu, or gpu:N (zero-based).
        #[arg(long, env = "TINYASR_DEVICE", default_value = "auto")]
        device: Device,
        #[arg(long, value_enum, default_value = "json")]
        format: Format,
    },
}

#[derive(Clone, Copy)]
enum Device {
    Auto,
    Cpu,
    Gpu(usize),
}

impl std::str::FromStr for Device {
    type Err = &'static str;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu(0)),
            _ => value
                .strip_prefix("gpu:")
                .and_then(|index| index.parse().ok())
                .map(Self::Gpu)
                .ok_or("expected auto, cpu, gpu, or gpu:N"),
        }
    }
}

fn select_device(device: Device) -> Result<()> {
    let index = match device {
        Device::Auto if !cfg!(feature = "gpu") => return Ok(()),
        Device::Auto => 0,
        Device::Cpu => return Ok(()),
        Device::Gpu(index) => index,
    };
    #[cfg(feature = "gpu")]
    let result = tinyasr::gpu::enable(index);
    #[cfg(not(feature = "gpu"))]
    let result = Err::<String, _>(format!("GPU {index} requires a build with --features gpu"));

    match result {
        Ok(name) => eprintln!("TinyASR GPU: {name}"),
        Err(error) if matches!(device, Device::Auto) => eprintln!("TinyASR CPU: {error}"),
        Err(error) => bail!("{error}"),
    }
    Ok(())
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Json,
    Txt,
}

#[derive(Serialize)]
struct Transcript {
    schema_version: u32,
    input: String,
    language: String,
    duration: f64,
    segments: Vec<Segment>,
}

#[derive(Serialize)]
struct Segment {
    start: f32,
    end: f32,
    text: String,
    words: Vec<Word>,
}

#[derive(Serialize)]
struct Word {
    start: f32,
    end: f32,
    text: String,
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(false) => ExitCode::SUCCESS,
        Ok(true) => ExitCode::from(3),
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<bool> {
    let Action::Transcribe {
        inputs,
        model,
        language,
        model_dir,
        ffmpeg,
        threads,
        device,
        format,
    } = cli.command;
    ensure!(
        valid_id(&model),
        "expected a model ID such as ar or en-ru-uk"
    );
    select_device(device)?;
    let asr = read_model(&model_dir.join(format!("{model}.tzf.gz")))?;
    let vad = read_model(&model_dir.join("silero_vad.onnx.gz"))?;
    let mut models = Models::load(Files {
        asr: &asr,
        vad: &vad,
    })
    .map_err(anyhow::Error::msg)?;
    drop((asr, vad));
    models.set_threads(usize::from(threads));
    if let Some(code) = &language {
        let available = models.langs();
        ensure!(
            available.iter().any(|lang| lang.eq_ignore_ascii_case(code)),
            "model does not support language {code}; supported languages: {}",
            available.join(", ")
        );
    }

    let mut out = BufWriter::new(io::stdout().lock());
    let mut failed = false;
    for input in &inputs {
        let result = transcribe(&models, input, &ffmpeg, language.as_deref());
        #[cfg(feature = "gpu")]
        tinyasr::gpu::check()
            .map_err(anyhow::Error::msg)
            .context("TinyASR GPU inference failed")?;
        match result {
            Ok(result) => match format {
                Format::Json => {
                    serde_json::to_writer(&mut out, &result)?;
                    writeln!(out)?;
                }
                Format::Txt => {
                    for segment in result.segments {
                        writeln!(out, "{}", segment.text)?;
                    }
                }
            },
            Err(error) => {
                eprintln!("{}: {error:#}", input.display());
                failed = true;
            }
        }
        out.flush()?;
    }
    Ok(failed)
}

fn valid_id(model: &str) -> bool {
    !model.is_empty()
        && model
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

fn read_model(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    GzDecoder::new(File::open(path).with_context(|| {
        format!(
            "opening {}; download the models with scripts/download-tinyasr-model.sh",
            path.display()
        )
    })?)
    .read_to_end(&mut bytes)
    .with_context(|| format!("decompressing {}", path.display()))?;
    Ok(bytes)
}

fn transcribe(
    models: &Models,
    input: &Path,
    ffmpeg: &Path,
    language: Option<&str>,
) -> Result<Transcript> {
    let path = input.canonicalize().context("opening input file")?;
    ensure!(path.is_file(), "expected a local file");
    let output = Command::new(ffmpeg)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(path)
        .args([
            "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
        ])
        .output()
        .context("running FFmpeg")?;
    if !output.status.success() {
        bail!(
            "FFmpeg failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let (samples, remainder) = output.stdout.as_chunks::<2>();
    ensure!(
        remainder.is_empty(),
        "FFmpeg returned an incomplete PCM sample"
    );
    let pcm: Vec<f32> = samples
        .iter()
        .map(|&sample| f32::from(i16::from_le_bytes(sample)) / 32_768.0)
        .collect();
    drop(output);
    let mut recognition = Transcription::new(models, &pcm, language.as_slice(), DEFAULT_BEAM);
    let duration = pcm.len() as f64 / f64::from(SAMPLE_RATE);
    let segments = timed_segments(recognition.by_ref().flatten());
    Ok(Transcript {
        schema_version: 1,
        input: input.display().to_string(),
        language: recognition.lang().into(),
        duration,
        segments,
    })
}

fn timed_segments(words: impl IntoIterator<Item = tinyasr::Word>) -> Vec<Segment> {
    let mut segments: Vec<Segment> = Vec::new();
    for word in words {
        if let Some(segment) = segments.last_mut().filter(|_| word.join) {
            segment.text.push_str(&word.text);
            segment.end = segment.end.max(word.end);
            if let Some(previous) = segment.words.last_mut() {
                previous.text.push_str(&word.text);
                previous.end = segment.end;
            }
        } else {
            segments.push(Segment {
                start: word.start,
                end: word.end,
                text: word.text.clone(),
                words: vec![Word {
                    start: word.start,
                    end: word.end,
                    text: word.text,
                }],
            });
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::{timed_segments, valid_id};

    #[test]
    fn keeps_punctuation_with_the_timed_word() {
        let word = |text: &str, start, end, join| tinyasr::Word {
            text: text.into(),
            start,
            end,
            join,
        };
        let segments = timed_segments([word("سلام", 0.4, 0.8, false), word("!", 0.8, 0.9, true)]);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "سلام!");
        assert_eq!(segments[0].words[0].end, 0.9);
    }

    #[test]
    fn model_ids_cannot_select_arbitrary_files() {
        assert!(valid_id("en-es-it-pt"));
        assert!(!valid_id("../ar"));
    }
}
