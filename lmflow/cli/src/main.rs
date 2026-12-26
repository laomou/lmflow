use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::CStr;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use lmflow::config::StatsLevel;
use lmflow::config::{GraphConfig, GraphPlan};
use lmflow::kernel::{
    lookup, probe_kernel_contract, registered_names, ContractPortInfo, ContractProbeStatus,
    KernelContractInfo,
};
use lmflow::packet::type_id;
use lmflow::runtime::{set_log_callback, LOG_DEBUG, LOG_ERROR, LOG_INFO, LOG_WARN};
use lmflow::{
    register_kernel, DotView, Error, Graph, Kernel, KernelContract, KernelCtx, Packet, Result,
    RunTermination, State,
};
use serde_json::{json, Value};
use serde_yaml::Value as YamlValue;

const FILE_SOURCE: &str = "FileSource";
const FILE_SINK: &str = "FileSink";
const INTERNAL_KERNEL_PREFIX: &str = "__lmflow.";
const DEFAULT_CLI_TRACE_CAPACITY: usize = 65_536;

mod plugin;
mod plugin_store;
mod studio;
mod ui;
mod ui_preview;

fn is_user_visible_kernel(name: &str) -> bool {
    // Core execution primitives such as __lmflow.route and __lmflow.block use
    // this reserved namespace; they are not user-facing registered kernels.
    !name.starts_with(INTERNAL_KERNEL_PREFIX)
}

fn usage() -> &'static str {
    "usage: lmflow check-config <graph.yaml> [--json|--dot] [-- <key=value>...]\n       lmflow run <graph.yaml> [--json] [--trace <path>] [--diag-dot <path>] [--ui [addr]] [--ui-preview|--no-ui-preview] [--ui-keep-open] [--ui-control [--ui-control-token <token>]] [-- <key=value>...]\n       lmflow kernels [--json] [--contracts]\n       lmflow plugin <search|install|list|remove|verify> ...\n       lmflow studio [--host <addr>] [--port <port>] [--token <secret> | --no-auth] [--open] [--json]\n       lmflow --help | --version"
}

fn help() -> &'static str {
    "lmflow - dataflow graph command-line interface\n\n\
     Commands:\n  \
       check-config <graph.yaml> [--json|--dot] [-- <key=value>...]\n      \
           Parse, expand, and validate a graph without instantiating kernels or starting threads.\n  \
       run <graph.yaml> [--json] [--trace <path>] [--diag-dot <path>] [--ui [addr]] [--ui-preview|--no-ui-preview] [--ui-keep-open] [--ui-control [--ui-control-token <token>]] [-- <key=value>...]\n      \
           Build and run a self-contained graph. FileSource/FileSink read and write I64 lines.\n  \
       kernels [--json] [--contracts]\n      \
           List registered kernels and their implementation language.\n      \
           Pass --contracts to statically probe declared ports and required side packets.\n      \
           Loads plugins from kernels/ next to the executable, LMFLOW_KERNEL_PATH, and $LMFLOW_PLUGIN_HOME.\n  \
       plugin <search|install|list|remove|verify> ...\n      \
           Discover, install (SHA-256 + ABI verified), list, remove, or verify out-of-tree plugins.\n  \
       studio [--host <addr>] [--port <port>] [--token <secret> | --no-auth] [--open] [--json]\n      \
           Start a local/remote HTTP + SSE bridge for LMFlow Studio web workbenches.\n\n\
     Options:\n  \
       -h, --help                   Show this help\n  \
       -V, --version                Show the version\n  \
       --json                       Emit machine-readable JSON on stdout\n  \
       --contracts                  Include static port/side-packet contracts (kernels only)\n  \
       --dot                        Emit Graphviz DOT (check-config only)\n  \
       --trace <path>               Write Chrome Trace JSON after execution (run only)\n  \
       --diag-dot <path>            Write diagnostic Graphviz DOT after execution (run only)\n  \
       --ui [addr]                  Serve read-only live DAG & metrics inspector (default 127.0.0.1:8080, run only)\n  \
       --ui-preview                 Enable built-in live media/text preview panel (default on loopback, opt-in on non-loopback, run only)\n  \
       --no-ui-preview              Disable built-in live media/text preview endpoints in --ui (run only)\n  \
       --ui-keep-open               Keep --ui server running after graph completion until Ctrl-C (run only)\n  \
       --ui-control                 Opt-in live control panel for node options & route rules (loopback by default, run only)\n  \
       --ui-control-token <token>   Require Bearer token for --ui-control (required on non-loopback; or LMFLOW_UI_CONTROL_TOKEN)\n  \
       --                           Separate LMFlow options from task key=value parameters\n\n\
      Task parameters:\n  \
        YAML scalars may reference ${key}. A whole-value placeholder preserves the\n  \
        YAML scalar type of the parameter value; embedded placeholders insert raw text.\n  \
        Missing placeholders, duplicate keys, and unused parameters are errors.\n\n\
     Exit codes: 0 success, 1 configuration/runtime failure, 2 usage error, 130 interrupted."
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    }
    if args.len() == 1 && matches!(args[0].as_str(), "--version" | "-V") {
        println!("lmflow {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if args[0] == "plugin" {
        return plugin_store::run_plugin_command(&args[1..]);
    }
    let option_args = &args[..args
        .iter()
        .position(|arg| arg == "--")
        .unwrap_or(args.len())];
    if option_args.iter().any(|arg| arg == "--help" || arg == "-h") {
        if args[0] == "studio" {
            println!("{}", studio::studio_usage());
        } else {
            print!("{}", help());
        }
        return ExitCode::SUCCESS;
    }

    if !matches!(
        args[0].as_str(),
        "check-config" | "run" | "kernels" | "studio"
    ) {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    }
    let _plugins = match plugin::load_kernel_plugins() {
        Ok(plugins) => plugins,
        Err(error) => {
            eprintln!("lmflow: {error}");
            return ExitCode::from(1);
        }
    };

    match args[0].as_str() {
        "check-config" => check_config(&args[1..]),
        "run" => run_graph_command(&args[1..]),
        "kernels" => list_kernels(&args[1..]),
        "studio" => studio::run_studio(&args[1..]),
        _ => {
            eprintln!("{}", usage());
            ExitCode::from(2)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphCommandMode {
    CheckConfig,
    Run,
}

#[derive(Debug)]
struct GraphArgs {
    path: String,
    json_output: bool,
    dot_output: bool,
    trace_path: Option<PathBuf>,
    diag_dot_path: Option<PathBuf>,
    ui_addr: Option<String>,
    ui_control: bool,
    ui_control_token: Option<String>,
    ui_preview: Option<bool>,
    ui_keep_open: bool,
    params: BTreeMap<String, String>,
}

#[derive(Debug)]
struct UsageError(String);

impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

pub(crate) fn is_valid_parameter_key(key: &str) -> bool {
    let mut chars = key.chars();
    matches!(chars.next(), Some(ch) if ch.is_ascii_alphabetic() || ch == '_')
        && chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn set_path_option(
    slot: &mut Option<PathBuf>,
    option: &str,
    value: &str,
) -> std::result::Result<(), UsageError> {
    if slot.is_some() {
        return Err(UsageError(format!("duplicate option `{option}`")));
    }
    if value.trim().is_empty() {
        return Err(UsageError(format!(
            "option `{option}` requires a non-empty <path>"
        )));
    }
    *slot = Some(PathBuf::from(value));
    Ok(())
}

fn looks_like_ui_bind_addr(token: &str) -> bool {
    if token.starts_with('-') || token.is_empty() {
        return false;
    }
    let lower = token.to_ascii_lowercase();
    if lower.ends_with(".yaml") || lower.ends_with(".yml") {
        return false;
    }
    token.contains(':')
}

fn set_ui_option(slot: &mut Option<String>, value: &str) -> std::result::Result<(), UsageError> {
    if slot.is_some() {
        return Err(UsageError("duplicate option `--ui`".into()));
    }
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(UsageError(
            "option `--ui` requires a non-empty bind address".into(),
        ));
    }
    *slot = Some(trimmed.to_string());
    Ok(())
}

fn parse_graph_args(
    args: &[String],
    mode: GraphCommandMode,
) -> std::result::Result<GraphArgs, UsageError> {
    let separator = args.iter().position(|arg| arg == "--");
    let (options, task_args) = match separator {
        Some(index) => (&args[..index], &args[index + 1..]),
        None => (args, &[][..]),
    };
    let mut path = None;
    let mut json_output = false;
    let mut dot_output = false;
    let mut trace_path = None;
    let mut diag_dot_path = None;
    let mut ui_addr = None;
    let mut ui_control = false;
    let mut ui_control_token = None;
    let mut ui_preview: Option<bool> = None;
    let mut ui_keep_open = false;
    let mut index = 0;
    while index < options.len() {
        let arg = &options[index];
        match arg.as_str() {
            "--json" => json_output = true,
            "--dot" if mode == GraphCommandMode::CheckConfig => dot_output = true,
            "--trace" if mode == GraphCommandMode::Run => {
                let value = options
                    .get(index + 1)
                    .ok_or_else(|| UsageError("missing <path> for option `--trace`".into()))?;
                if value.starts_with('-') {
                    return Err(UsageError(
                        "missing <path> for option `--trace` (use `--trace=<path>` for paths starting with `-`)"
                            .into(),
                    ));
                }
                set_path_option(&mut trace_path, "--trace", value)?;
                index += 1;
            }
            "--diag-dot" if mode == GraphCommandMode::Run => {
                let value = options
                    .get(index + 1)
                    .ok_or_else(|| UsageError("missing <path> for option `--diag-dot`".into()))?;
                if value.starts_with('-') {
                    return Err(UsageError(
                        "missing <path> for option `--diag-dot` (use `--diag-dot=<path>` for paths starting with `-`)"
                            .into(),
                    ));
                }
                set_path_option(&mut diag_dot_path, "--diag-dot", value)?;
                index += 1;
            }
            _ if mode == GraphCommandMode::Run && arg.starts_with("--trace=") => {
                let value = &arg["--trace=".len()..];
                set_path_option(&mut trace_path, "--trace", value)?;
            }
            _ if mode == GraphCommandMode::Run && arg.starts_with("--diag-dot=") => {
                let value = &arg["--diag-dot=".len()..];
                set_path_option(&mut diag_dot_path, "--diag-dot", value)?;
            }
            "--ui" if mode == GraphCommandMode::Run => {
                if let Some(next) = options.get(index + 1) {
                    if looks_like_ui_bind_addr(next) {
                        set_ui_option(&mut ui_addr, next)?;
                        index += 1;
                    } else {
                        set_ui_option(&mut ui_addr, ui::DEFAULT_UI_ADDR)?;
                    }
                } else {
                    set_ui_option(&mut ui_addr, ui::DEFAULT_UI_ADDR)?;
                }
            }
            _ if mode == GraphCommandMode::Run && arg.starts_with("--ui=") => {
                let value = &arg["--ui=".len()..];
                set_ui_option(&mut ui_addr, value)?;
            }
            "--ui-preview" if mode == GraphCommandMode::Run => match ui_preview {
                Some(true) => {
                    return Err(UsageError("duplicate option `--ui-preview`".into()));
                }
                Some(false) => {
                    return Err(UsageError(
                        "`--ui-preview` and `--no-ui-preview` are mutually exclusive".into(),
                    ));
                }
                None => ui_preview = Some(true),
            },
            "--no-ui-preview" if mode == GraphCommandMode::Run => match ui_preview {
                Some(false) => {
                    return Err(UsageError("duplicate option `--no-ui-preview`".into()));
                }
                Some(true) => {
                    return Err(UsageError(
                        "`--ui-preview` and `--no-ui-preview` are mutually exclusive".into(),
                    ));
                }
                None => ui_preview = Some(false),
            },
            "--ui-keep-open" if mode == GraphCommandMode::Run => {
                if ui_keep_open {
                    return Err(UsageError("duplicate option `--ui-keep-open`".into()));
                }
                ui_keep_open = true;
            }
            "--ui-control" if mode == GraphCommandMode::Run => {
                if ui_control {
                    return Err(UsageError("duplicate option `--ui-control`".into()));
                }
                ui_control = true;
            }
            "--ui-control-token" if mode == GraphCommandMode::Run => {
                if ui_control_token.is_some() {
                    return Err(UsageError("duplicate option `--ui-control-token`".into()));
                }
                let value = options.get(index + 1).ok_or_else(|| {
                    UsageError("missing <token> for option `--ui-control-token`".into())
                })?;
                if value.trim().is_empty() {
                    return Err(UsageError(
                        "option `--ui-control-token` requires a non-empty token".into(),
                    ));
                }
                ui_control_token = Some(value.clone());
                index += 1;
            }
            _ if mode == GraphCommandMode::Run && arg.starts_with("--ui-control-token=") => {
                if ui_control_token.is_some() {
                    return Err(UsageError("duplicate option `--ui-control-token`".into()));
                }
                let value = &arg["--ui-control-token=".len()..];
                if value.trim().is_empty() {
                    return Err(UsageError(
                        "option `--ui-control-token` requires a non-empty token".into(),
                    ));
                }
                ui_control_token = Some(value.to_string());
            }
            _ if arg.starts_with('-') => {
                return Err(UsageError(format!("unexpected option `{arg}`")));
            }
            _ if path.is_none() => path = Some(arg.clone()),
            _ => return Err(UsageError(format!("unexpected argument `{arg}`"))),
        }
        index += 1;
    }
    let path = path.ok_or_else(|| UsageError("missing <graph.yaml>".into()))?;
    if json_output && dot_output {
        return Err(UsageError("--json and --dot are mutually exclusive".into()));
    }
    if ui_control_token.is_some() && !ui_control {
        return Err(UsageError(
            "option `--ui-control-token` requires `--ui-control`".into(),
        ));
    }
    if (ui_control || ui_preview == Some(true) || ui_keep_open) && ui_addr.is_none() {
        ui_addr = Some(ui::DEFAULT_UI_ADDR.to_string());
    }
    if ui_preview == Some(false) && ui_addr.is_none() {
        return Err(UsageError(
            "option `--no-ui-preview` requires `--ui`".into(),
        ));
    }

    let mut params = BTreeMap::new();
    for arg in task_args {
        let (key, value) = arg
            .split_once('=')
            .ok_or_else(|| UsageError(format!("task parameter `{arg}` must use key=value")))?;
        if !is_valid_parameter_key(key) {
            return Err(UsageError(format!("invalid task parameter key `{key}`")));
        }
        if params.insert(key.to_string(), value.to_string()).is_some() {
            return Err(UsageError(format!("duplicate task parameter `{key}`")));
        }
    }
    Ok(GraphArgs {
        path,
        json_output,
        dot_output,
        trace_path,
        diag_dot_path,
        ui_addr,
        ui_control,
        ui_control_token,
        ui_preview,
        ui_keep_open,
        params,
    })
}

struct ParameterSubstituter<'a> {
    params: &'a BTreeMap<String, String>,
    used: BTreeSet<String>,
}

impl<'a> ParameterSubstituter<'a> {
    fn new(params: &'a BTreeMap<String, String>) -> Self {
        Self {
            params,
            used: BTreeSet::new(),
        }
    }

    fn substitute_document(&mut self, text: &str) -> Result<String> {
        // Mask placeholders before parsing so forms such as [${port}] remain valid
        // YAML. Parameter values are inserted only after parsing, never interpolated into source.
        let (masked, prefix, keys) = mask_placeholders(text)?;
        let mut document: YamlValue = serde_yaml::from_str(&masked)
            .map_err(|error| Error::InvalidArg(format!("YAML parse failed: {error}")))?;
        self.substitute_value(&mut document, &prefix, &keys)?;
        serde_yaml::to_string(&document).map_err(|error| {
            Error::InvalidArg(format!("failed to serialize substituted YAML: {error}"))
        })
    }

    fn substitute_value(
        &mut self,
        value: &mut YamlValue,
        prefix: &str,
        keys: &[String],
    ) -> Result<()> {
        match value {
            YamlValue::String(text) => {
                if let Some(index) = whole_placeholder_index(text, prefix, keys) {
                    let raw = self.parameter(&keys[index])?;
                    *value = parse_parameter_value(raw);
                } else {
                    *text = self.substitute_string(text, prefix, keys)?;
                }
            }
            YamlValue::Sequence(items) => {
                for item in items {
                    self.substitute_value(item, prefix, keys)?;
                }
            }
            YamlValue::Mapping(map) => {
                for (key, item) in map {
                    if matches!(key, YamlValue::String(text) if text.contains(prefix)) {
                        return Err(Error::InvalidArg(
                            "task parameter placeholders are only supported in scalar values, not mapping keys".into(),
                        ));
                    }
                    self.substitute_value(item, prefix, keys)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn parameter(&mut self, key: &str) -> Result<&'a str> {
        let value = self
            .params
            .get(key)
            .ok_or_else(|| Error::InvalidArg(format!("missing task parameter `{key}`")))?;
        self.used.insert(key.to_string());
        Ok(value)
    }

    fn substitute_string(&mut self, text: &str, prefix: &str, keys: &[String]) -> Result<String> {
        let mut output = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(start) = rest.find(prefix) {
            output.push_str(&rest[..start]);
            let after = &rest[start..];
            let end = prefix.len()
                + after[prefix.len()..].find("__").ok_or_else(|| {
                    Error::InvalidArg("internal task parameter placeholder is malformed".into())
                })?;
            let index = parse_placeholder_index(&after[prefix.len()..end], keys.len())?;
            output.push_str(self.parameter(&keys[index])?);
            rest = &after[end + 2..];
        }
        output.push_str(rest);
        Ok(output)
    }

    fn ensure_all_used(&self) -> Result<()> {
        let unused: Vec<_> = self
            .params
            .keys()
            .filter(|key| !self.used.contains(*key))
            .cloned()
            .collect();
        if unused.is_empty() {
            Ok(())
        } else {
            Err(Error::InvalidArg(format!(
                "unused task parameter(s): {}",
                unused.join(", ")
            )))
        }
    }
}

pub(crate) fn mask_placeholders(text: &str) -> Result<(String, String, Vec<String>)> {
    let mut prefix = "__LMFLOW_TASK_PARAM_".to_string();
    while text.contains(&prefix) {
        prefix.push('_');
    }
    let mut masked = String::with_capacity(text.len());
    let mut keys = Vec::new();
    let mut quote = None;
    let mut block_indent = None;
    let mut flow_depth = 0usize;

    // YAML comments are not scalar values. Scan the source instead of searching
    // raw text so placeholder-like comments are ignored, while unquoted forms
    // such as [${port}] can still be masked before parsing.
    for line in text.split_inclusive('\n') {
        let indent = line.bytes().take_while(|byte| *byte == b' ').count();
        let content = line.trim_start_matches([' ', '\r', '\n']);
        if let Some(parent_indent) = block_indent {
            if content.trim().is_empty() || indent > parent_indent {
                mask_placeholder_text(line, &prefix, &mut masked, &mut keys)?;
                continue;
            }
            block_indent = None;
        }

        let bytes = line.as_bytes();
        let mut index = 0;
        let mut plain = false;
        let mut block_allowed = true;
        while index < bytes.len() {
            if let Some(delimiter) = quote {
                // A quote carried over from the previous line continues at its
                // first character; it is not a new opening delimiter.
                let start = index;
                let end = quoted_scalar_end(line, start, delimiter);
                index = end.unwrap_or(bytes.len());
                mask_placeholder_text(&line[start..index], &prefix, &mut masked, &mut keys)?;
                if end.is_none() {
                    break;
                }
                quote = None;
                plain = true;
                continue;
            }

            let byte = bytes[index];
            if byte == b'#' && (index == 0 || bytes[index - 1].is_ascii_whitespace()) {
                masked.push_str(&line[index..]);
                break;
            }
            if byte == b'$' && bytes.get(index + 1) == Some(&b'{') {
                let end = line[index + 2..]
                    .find('}')
                    .ok_or_else(|| Error::InvalidArg("unterminated `${...}` placeholder".into()))?;
                let end = index + 2 + end + 1;
                mask_placeholder_text(&line[index..end], &prefix, &mut masked, &mut keys)?;
                index = end;
                plain = true;
                block_allowed = false;
                continue;
            }
            if matches!(byte, b'\'' | b'"') && !plain {
                masked.push(byte as char);
                let start = index + 1;
                let end = quoted_scalar_end(line, start, byte);
                index = end.unwrap_or(bytes.len());
                mask_placeholder_text(&line[start..index], &prefix, &mut masked, &mut keys)?;
                if end.is_none() {
                    quote = Some(byte);
                } else {
                    plain = true;
                }
                continue;
            }
            if block_allowed && matches!(byte, b'&' | b'!') {
                let end = line[index..]
                    .find(|ch: char| ch.is_ascii_whitespace())
                    .map_or(line.len(), |offset| index + offset);
                masked.push_str(&line[index..end]);
                index = end;
                continue;
            }
            if matches!(byte, b'|' | b'>') && block_allowed {
                if let Some(header_end) = block_scalar_header_end(line, index) {
                    masked.push_str(&line[index..header_end]);
                    block_indent = Some(indent);
                    index = header_end;
                    continue;
                }
            }
            let ch = line[index..].chars().next().unwrap();
            masked.push(ch);
            if ch.is_ascii_whitespace() {
                index += ch.len_utf8();
                continue;
            }
            let next = bytes.get(index + ch.len_utf8()).copied();
            let separator = matches!(byte, b'[' | b'{' | b',')
                || (matches!(byte, b':' | b'-' | b'?')
                    && (flow_depth > 0 || next.is_none_or(|next| next.is_ascii_whitespace())));
            if matches!(byte, b'[' | b'{') && !plain {
                flow_depth += 1;
            } else if matches!(byte, b']' | b'}') && flow_depth > 0 {
                flow_depth -= 1;
            }
            plain = !separator;
            block_allowed = separator;
            index += ch.len_utf8();
        }
    }
    Ok((masked, prefix, keys))
}

fn mask_placeholder_text(
    text: &str,
    prefix: &str,
    masked: &mut String,
    keys: &mut Vec<String>,
) -> Result<()> {
    let mut rest = text;
    while let Some(start) = rest.find("${") {
        masked.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let end = after
            .find('}')
            .ok_or_else(|| Error::InvalidArg("unterminated `${...}` placeholder".into()))?;
        let key = &after[..end];
        if !is_valid_parameter_key(key) {
            return Err(Error::InvalidArg(format!(
                "invalid task parameter placeholder `${{{key}}}`"
            )));
        }
        masked.push_str(&format!("{prefix}{}__", keys.len()));
        keys.push(key.to_string());
        rest = &after[end + 1..];
    }
    masked.push_str(rest);
    Ok(())
}

fn quoted_scalar_end(text: &str, start: usize, quote: u8) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = start;
    while index < bytes.len() {
        match bytes[index] {
            b'\\' if quote == b'"' => index += 2,
            byte if byte == quote => {
                if quote == b'\'' && bytes.get(index + 1) == Some(&quote) {
                    index += 2;
                } else {
                    return Some(index + 1);
                }
            }
            _ => index += 1,
        }
    }
    None
}

fn block_scalar_header_end(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = start + 1;
    let mut saw_chomp = false;
    let mut saw_indent = false;
    while let Some(byte) = bytes.get(index).copied() {
        if matches!(byte, b'+' | b'-') && !saw_chomp {
            saw_chomp = true;
            index += 1;
        } else if matches!(byte, b'1'..=b'9') && !saw_indent {
            saw_indent = true;
            index += 1;
        } else {
            break;
        }
    }
    if index < bytes.len() && !bytes[index].is_ascii_whitespace() && bytes[index] != b'#' {
        return None;
    }
    Some(index)
}

fn whole_placeholder_index(text: &str, prefix: &str, keys: &[String]) -> Option<usize> {
    let inner = text.strip_prefix(prefix)?.strip_suffix("__")?;
    parse_placeholder_index(inner, keys.len()).ok()
}

fn parse_placeholder_index(text: &str, key_count: usize) -> Result<usize> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Error::InvalidArg(
            "internal task parameter placeholder is malformed".into(),
        ));
    }
    let index = text.parse::<usize>().map_err(|_| {
        Error::InvalidArg("internal task parameter placeholder is malformed".into())
    })?;
    if index >= key_count {
        return Err(Error::InvalidArg(
            "internal task parameter placeholder is malformed".into(),
        ));
    }
    Ok(index)
}

fn parse_parameter_value(raw: &str) -> YamlValue {
    if raw.is_empty() {
        return YamlValue::String(String::new());
    }
    if let Ok(value) = serde_yaml::from_str::<YamlValue>(raw) {
        if !matches!(&value, YamlValue::Sequence(_) | YamlValue::Mapping(_)) {
            return value;
        }
    }
    YamlValue::String(raw.to_string())
}

fn load_graph_config(path: &str, params: &BTreeMap<String, String>) -> Result<GraphConfig> {
    let mut substituter = ParameterSubstituter::new(params);
    let config = GraphConfig::from_yaml_file_with_transform(path, |_, text| {
        if !text.contains("${") && params.is_empty() {
            return Ok(text);
        }
        substituter.substitute_document(&text)
    })?;
    substituter.ensure_all_used()?;
    Ok(config)
}

fn error_json(path: Option<&str>, error: &Error) -> Value {
    json!({
        "ok": false,
        "path": path,
        "diagnostics": [{
            "message": error.to_string(),
            "code": error.code(),
        }],
    })
}

fn report_error(
    command: &str,
    path: Option<&str>,
    json_output: bool,
    error: &Error,
    exit_code: u8,
) -> ExitCode {
    match path {
        Some(path) => eprintln!("{command} {path}: [code {}] {error}", error.code()),
        None => eprintln!("{command}: [code {}] {error}", error.code()),
    }
    if json_output {
        println!("{}", error_json(path, error));
    }
    ExitCode::from(exit_code)
}

fn check_config(args: &[String]) -> ExitCode {
    let parsed = match parse_graph_args(args, GraphCommandMode::CheckConfig) {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("{}", usage());
            eprintln!("lmflow: {error}");
            return ExitCode::from(2);
        }
    };
    let GraphArgs {
        path,
        json_output,
        dot_output,
        trace_path: _,
        diag_dot_path: _,
        ui_addr: _,
        ui_control: _,
        ui_control_token: _,
        ui_preview: _,
        ui_keep_open: _,
        params,
    } = parsed;

    let plan = match load_graph_config(&path, &params).and_then(GraphPlan::build) {
        Ok(plan) => plan,
        Err(error) => {
            return report_error("check-config", Some(&path), json_output, &error, 1);
        }
    };

    if dot_output {
        print!("{}", plan.to_dot());
    } else if json_output {
        println!("{}", summary_json(&path, &plan));
    } else {
        print_summary(&path, &plan);
    }
    ExitCode::SUCCESS
}

fn contract_port_json(port: &ContractPortInfo) -> Value {
    let mut map = serde_json::Map::new();
    if let Some(index) = port.index {
        map.insert("index".into(), json!(index));
    }
    if let Some(tag) = &port.tag {
        map.insert("tag".into(), json!(tag));
    }
    if let Some(tag_index) = port.tag_index {
        map.insert("tag_index".into(), json!(tag_index));
    }
    map.insert("type".into(), json!(port.type_name));
    map.insert("type_id".into(), json!(port.type_id));
    map.insert("optional".into(), json!(port.optional));
    map.insert("variadic".into(), json!(port.variadic));
    Value::Object(map)
}

fn contract_json(contract: &KernelContractInfo) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("status".into(), json!(contract.status.as_str()));
    map.insert(
        "inputs".into(),
        Value::Array(contract.inputs.iter().map(contract_port_json).collect()),
    );
    map.insert(
        "outputs".into(),
        Value::Array(contract.outputs.iter().map(contract_port_json).collect()),
    );
    map.insert("inputs_dynamic".into(), json!(contract.inputs_dynamic));
    map.insert("outputs_dynamic".into(), json!(contract.outputs_dynamic));
    map.insert(
        "required_side_packets".into(),
        json!(contract.required_side_packets),
    );
    if let Some(error) = &contract.error {
        map.insert("error".into(), json!(error));
    }
    Value::Object(map)
}

fn format_contract_port(port: &ContractPortInfo) -> String {
    let mut label = if let Some(tag) = &port.tag {
        if port.variadic {
            format!("{tag}...")
        } else {
            format!("{tag}:{}", port.tag_index.unwrap_or(0))
        }
    } else {
        let idx = port.index.unwrap_or(0);
        if port.variadic {
            format!("{idx}...")
        } else {
            idx.to_string()
        }
    };
    if port.optional {
        label.push('?');
    }
    format!("{label}:{}", port.type_name)
}

fn format_contract_summary(contract: &KernelContractInfo) -> String {
    match contract.status {
        ContractProbeStatus::Undeclared => "[undeclared]".to_string(),
        ContractProbeStatus::Error => format!(
            "[error: {}]",
            contract
                .error
                .as_deref()
                .unwrap_or("unknown contract error")
        ),
        ContractProbeStatus::Declared | ContractProbeStatus::Dynamic => {
            let inputs: Vec<String> = contract.inputs.iter().map(format_contract_port).collect();
            let outputs: Vec<String> = contract.outputs.iter().map(format_contract_port).collect();
            let mut parts = vec![
                format!("in=[{}]", inputs.join(", ")),
                format!("out=[{}]", outputs.join(", ")),
            ];
            if !contract.required_side_packets.is_empty() {
                parts.push(format!(
                    "side=[{}]",
                    contract.required_side_packets.join(", ")
                ));
            }
            if contract.status == ContractProbeStatus::Dynamic {
                parts.push("[dynamic]".to_string());
            }
            parts.join(" ")
        }
    }
}

pub(crate) fn collect_registered_kernels(include_contracts: bool) -> Result<Vec<Value>> {
    register_file_kernels()?;
    let names: Vec<String> = registered_names()
        .into_iter()
        .filter(|name| is_user_visible_kernel(name))
        .collect();
    Ok(names
        .into_iter()
        .map(|name| {
            let language = lookup(&name)
                .map(|registration| registration.language.label().to_string())
                .unwrap_or_else(|| "unknown".to_string());
            let mut entry = serde_json::Map::new();
            entry.insert("name".into(), json!(name));
            entry.insert("language".into(), json!(language));
            if include_contracts {
                let contract = match probe_kernel_contract(&name) {
                    Ok(info) => contract_json(&info),
                    Err(error) => json!({
                        "status": "error",
                        "inputs": [],
                        "outputs": [],
                        "inputs_dynamic": false,
                        "outputs_dynamic": false,
                        "required_side_packets": [],
                        "error": error.to_string(),
                    }),
                };
                entry.insert("contract".into(), contract);
            }
            Value::Object(entry)
        })
        .collect())
}

fn list_kernels(args: &[String]) -> ExitCode {
    let mut json_output = false;
    let mut include_contracts = false;
    for arg in args {
        match arg.as_str() {
            "--json" if !json_output => json_output = true,
            "--contracts" if !include_contracts => include_contracts = true,
            _ => {
                eprintln!("{}", usage());
                return ExitCode::from(2);
            }
        }
    }
    if json_output {
        let kernels = match collect_registered_kernels(include_contracts) {
            Ok(kernels) => kernels,
            Err(error) => return report_error("kernels", None, json_output, &error, 1),
        };
        println!(
            "{}",
            json!({
                "schema_version": 1,
                "kernels": kernels,
            })
        );
    } else {
        if let Err(error) = register_file_kernels() {
            return report_error("kernels", None, json_output, &error, 1);
        }
        let names: Vec<String> = registered_names()
            .into_iter()
            .filter(|name| is_user_visible_kernel(name))
            .collect();
        for name in names {
            let language = lookup(&name)
                .map(|registration| registration.language.label())
                .unwrap_or("unknown");
            if include_contracts {
                let summary = match probe_kernel_contract(&name) {
                    Ok(info) => format_contract_summary(&info),
                    Err(error) => format!("[error: {error}]"),
                };
                println!("{name:<24} {language:<6} {summary}");
            } else {
                println!("{name:<24} {language}");
            }
        }
    }
    ExitCode::SUCCESS
}

fn run_graph_command(args: &[String]) -> ExitCode {
    let parsed = match parse_graph_args(args, GraphCommandMode::Run) {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("{}", usage());
            eprintln!("lmflow: {error}");
            return ExitCode::from(2);
        }
    };
    let ui_control_token = if parsed.ui_control {
        parsed.ui_control_token.or_else(|| {
            env::var("LMFLOW_UI_CONTROL_TOKEN")
                .ok()
                .filter(|v| !v.trim().is_empty())
        })
    } else {
        None
    };
    run_graph(
        &parsed.path,
        parsed.json_output,
        parsed.trace_path.as_deref(),
        parsed.diag_dot_path.as_deref(),
        parsed.ui_addr.as_deref(),
        ui::UiServerOptions {
            control_enabled: parsed.ui_control,
            control_token: ui_control_token,
            preview_enabled: parsed.ui_preview,
            preview_sources: Vec::new(),
        },
        parsed.ui_keep_open,
        &parsed.params,
    )
}

#[derive(Debug, Default)]
struct RunArtifacts {
    trace: Option<String>,
    diag_dot: Option<String>,
    errors: Vec<Error>,
}

impl RunArtifacts {
    fn as_json(&self) -> Value {
        json!({
            "trace": self.trace,
            "diag_dot": self.diag_dot,
        })
    }
}

fn export_run_artifacts(
    graph: &Graph,
    trace_path: Option<&Path>,
    diag_dot_path: Option<&Path>,
) -> RunArtifacts {
    let mut artifacts = RunArtifacts::default();
    if let Some(dest) = trace_path {
        let trace = graph.to_chrome_trace();
        match std::fs::write(dest, trace) {
            Ok(()) => artifacts.trace = Some(dest.to_string_lossy().into_owned()),
            Err(error) => artifacts.errors.push(Error::InvalidArg(format!(
                "cannot write trace to {}: {error}",
                dest.display()
            ))),
        }
    }
    if let Some(dest) = diag_dot_path {
        let dot = graph.to_dot_with_view(DotView::Diagnostics);
        match std::fs::write(dest, dot) {
            Ok(()) => artifacts.diag_dot = Some(dest.to_string_lossy().into_owned()),
            Err(error) => artifacts.errors.push(Error::InvalidArg(format!(
                "cannot write diagnostic DOT to {}: {error}",
                dest.display()
            ))),
        }
    }
    artifacts
}

fn collect_counters(graph: &Graph) -> BTreeMap<String, i64> {
    graph
        .counter_names()
        .into_iter()
        .map(|name| {
            let value = graph.counter_value(&name);
            (name, value)
        })
        .collect()
}

fn run_summary_json(graph: &Graph, stats_level: StatsLevel, trace_capacity: usize) -> Value {
    let mut processed_total = 0u64;
    let mut error_total = 0u64;
    let mut peak_queue_depth = 0usize;
    let mut backpressure_block_events = 0u64;
    let mut backpressure_blocked_us = 0u64;
    let mut slowest: Option<(String, String, u64, i64, i64, i64)> = None;
    let mut node_stats = Vec::with_capacity(graph.node_count());

    for index in 0..graph.node_count() {
        let Some(stats) = graph.node_stats(index) else {
            continue;
        };
        let mut node_block_events = 0u64;
        let mut node_blocked_us = 0u64;
        for port in 0..graph.node_input_port_count(index) {
            if let Some(queue) = graph.input_queue_stats(index, port) {
                node_block_events = node_block_events.saturating_add(queue.block_events);
                node_blocked_us = node_blocked_us.saturating_add(queue.total_blocked_us);
            }
        }
        let avg_process_us = if stats.processed > 0 {
            stats.total_process_us / stats.processed as i64
        } else {
            0
        };
        processed_total = processed_total.saturating_add(stats.processed);
        error_total = error_total.saturating_add(stats.errors);
        peak_queue_depth = peak_queue_depth.max(stats.peak_queue_depth);
        backpressure_block_events = backpressure_block_events.saturating_add(node_block_events);
        backpressure_blocked_us = backpressure_blocked_us.saturating_add(node_blocked_us);

        if stats_level == StatsLevel::Full && stats.processed > 0 {
            let candidate = (
                stats.node_name.clone(),
                stats.kernel_name.clone(),
                stats.processed,
                avg_process_us,
                stats.max_process_us,
                stats.total_process_us,
            );
            let replace = match &slowest {
                None => true,
                Some(current) => {
                    (candidate.3, candidate.4, candidate.5) > (current.3, current.4, current.5)
                }
            };
            if replace {
                slowest = Some(candidate);
            }
        }

        node_stats.push(json!({
            "name": stats.node_name,
            "kernel": stats.kernel_name,
            "processed": stats.processed,
            "errors": stats.errors,
            "packets_in": stats.packets_in,
            "packets_out": stats.packets_out,
            "total_process_us": stats.total_process_us,
            "avg_process_us": avg_process_us,
            "max_process_us": stats.max_process_us,
            "peak_queue_depth": stats.peak_queue_depth,
            "backpressure_block_events": node_block_events,
            "backpressure_blocked_us": node_blocked_us,
        }));
    }

    let slowest_node = slowest.map(|(name, kernel, processed, avg_us, max_us, _)| {
        json!({
            "name": name,
            "kernel": kernel,
            "processed": processed,
            "avg_process_us": avg_us,
            "max_process_us": max_us,
        })
    });

    json!({
        "stats_level": stats_name(stats_level),
        "trace_capacity": trace_capacity,
        "processed_total": processed_total,
        "error_total": error_total,
        "peak_queue_depth": peak_queue_depth,
        "backpressure_block_events": backpressure_block_events,
        "backpressure_blocked_us": backpressure_blocked_us,
        "slowest_node": slowest_node,
        "node_stats": node_stats,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_graph(
    path: &str,
    json_output: bool,
    trace_path: Option<&Path>,
    diag_dot_path: Option<&Path>,
    ui_addr: Option<&str>,
    mut ui_options: ui::UiServerOptions,
    ui_keep_open: bool,
    params: &BTreeMap<String, String>,
) -> ExitCode {
    install_log_sink();
    if let Err(error) = register_file_kernels() {
        return report_error("run", Some(path), json_output, &error, 1);
    }

    let interrupted = Arc::new(AtomicBool::new(false));
    let handler_flag = Arc::clone(&interrupted);
    if let Err(error) = ctrlc::set_handler(move || {
        handler_flag.store(true, Ordering::SeqCst);
    }) {
        eprintln!("run: warning: could not install Ctrl-C handler: {error}");
    }

    let started = Instant::now();
    let mut config = match load_graph_config(path, params) {
        Ok(config) => config,
        Err(error) => return report_error("run", Some(path), json_output, &error, 1),
    };
    if let Err(error) = prepare_run_config(&mut config, Path::new(path)) {
        return report_error("run", Some(path), json_output, &error, 1);
    }
    if (trace_path.is_some() || ui_addr.is_some()) && config.trace_capacity == 0 {
        config.trace_capacity = DEFAULT_CLI_TRACE_CAPACITY;
    }
    if (diag_dot_path.is_some() || ui_addr.is_some())
        && config.stats.is_none()
        && config.stats_timing.is_none()
    {
        config.stats = Some(StatsLevel::Full);
    }
    let effective_stats = config.effective_stats_level();
    let effective_trace_capacity = config.trace_capacity;
    if ui_addr.is_some() {
        ui_options.preview_sources = ui_preview::discover_preview_sources(&config);
    }

    let graph = Arc::new(match Graph::from_config(config) {
        Ok(graph) => graph,
        Err(error) => return report_error("run", Some(path), json_output, &error, 1),
    });
    let ui_server = match ui_addr {
        Some(addr) => {
            match ui::UiServer::start_with_options(Arc::clone(&graph), path, addr, ui_options) {
                Ok(server) => {
                    if server.control_enabled() {
                        let mode_label = if server.control_auth_required() {
                            "live control enabled, bearer token required"
                        } else {
                            "live control enabled"
                        };
                        eprintln!("ui: listening on {} ({mode_label})", server.url());
                        if !server.is_loopback() {
                            eprintln!(
                                "ui: warning: bound to non-loopback address {}; control endpoints require Bearer authentication",
                                server.local_addr()
                            );
                        }
                    } else {
                        eprintln!("ui: listening on {} (read-only)", server.url());
                        if !server.is_loopback() {
                            eprintln!(
                                "ui: warning: bound to non-loopback address {}; inspector endpoints are unauthenticated read-only",
                                server.local_addr()
                            );
                        }
                    }
                    let preview_count = server.preview_sources().len();
                    if preview_count > 0 {
                        if server.preview_enabled() {
                            let names: Vec<&str> = server
                                .preview_sources()
                                .iter()
                                .map(|s| s.node.as_str())
                                .collect();
                            eprintln!(
                                "ui: live preview enabled ({preview_count} source(s): {})",
                                names.join(", ")
                            );
                        } else if !server.is_loopback() {
                            eprintln!(
                                "ui: live preview disabled on non-loopback address ({preview_count} source(s) detected; pass --ui-preview to enable)"
                            );
                        }
                    }
                    Some(server)
                }
                Err(error) => return report_error("run", Some(path), json_output, &error, 1),
            }
        }
        None => None,
    };
    let result = match graph.start() {
        Ok(()) => {
            let wait_result = wait_for_graph(&graph, &interrupted);
            if ui_keep_open {
                if let Some(server) = &ui_server {
                    server.capture_final_preview_frames();
                }
            }
            finish_graph_run(&graph, wait_result)
        }
        Err(error) => Err(error),
    };
    let elapsed_ms = started.elapsed().as_millis();
    if ui_keep_open && !interrupted.load(Ordering::SeqCst) {
        if let Some(server) = &ui_server {
            eprintln!(
                "ui: graph finished; keeping inspector open at {} (press Ctrl-C to exit)",
                server.url()
            );
            while !interrupted.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    drop(ui_server);

    let artifacts = export_run_artifacts(&graph, trace_path, diag_dot_path);
    let counters = collect_counters(&graph);
    let summary = run_summary_json(&graph, effective_stats, effective_trace_capacity);

    match result {
        Ok(()) if artifacts.errors.is_empty() => {
            if json_output {
                println!(
                    "{}",
                    json!({
                        "ok": true,
                        "path": path,
                        "nodes": graph.node_count(),
                        "elapsed_ms": elapsed_ms,
                        "counters": counters,
                        "summary": summary,
                        "artifacts": artifacts.as_json(),
                    })
                );
            } else {
                println!("ok: {path}");
                println!("completed: {} nodes in {elapsed_ms} ms", graph.node_count());
                for (name, value) in counters {
                    println!("  {name}: {value}");
                }
                if let Some(trace) = &artifacts.trace {
                    println!("trace: {trace}");
                }
                if let Some(diag_dot) = &artifacts.diag_dot {
                    println!("diag-dot: {diag_dot}");
                }
            }
            ExitCode::SUCCESS
        }
        Ok(()) => {
            for error in &artifacts.errors {
                eprintln!("run {path}: [code {}] {error}", error.code());
            }
            if json_output {
                let diagnostics: Vec<Value> = artifacts
                    .errors
                    .iter()
                    .map(|error| {
                        json!({
                            "message": error.to_string(),
                            "code": error.code(),
                        })
                    })
                    .collect();
                println!(
                    "{}",
                    json!({
                        "ok": false,
                        "path": path,
                        "nodes": graph.node_count(),
                        "elapsed_ms": elapsed_ms,
                        "counters": counters,
                        "summary": summary,
                        "artifacts": artifacts.as_json(),
                        "diagnostics": diagnostics,
                    })
                );
            }
            ExitCode::from(1)
        }
        Err(error) => {
            for artifact_error in &artifacts.errors {
                eprintln!("run: warning: {artifact_error}");
            }
            eprintln!("run {path}: [code {}] {error}", error.code());
            if !json_output {
                if let Some(trace) = &artifacts.trace {
                    eprintln!("run: wrote trace to {trace}");
                }
                if let Some(diag_dot) = &artifacts.diag_dot {
                    eprintln!("run: wrote diagnostic DOT to {diag_dot}");
                }
            } else {
                let mut diagnostics = vec![json!({
                    "message": error.to_string(),
                    "code": error.code(),
                })];
                for artifact_error in &artifacts.errors {
                    diagnostics.push(json!({
                        "message": artifact_error.to_string(),
                        "code": artifact_error.code(),
                    }));
                }
                println!(
                    "{}",
                    json!({
                        "ok": false,
                        "path": path,
                        "nodes": graph.node_count(),
                        "elapsed_ms": elapsed_ms,
                        "counters": counters,
                        "summary": summary,
                        "artifacts": artifacts.as_json(),
                        "diagnostics": diagnostics,
                    })
                );
            }
            ExitCode::from(if error == Error::Cancelled { 130 } else { 1 })
        }
    }
}

fn finish_graph_run(graph: &Graph, wait_result: Result<()>) -> Result<()> {
    match wait_result {
        Ok(()) => match graph.shutdown() {
            Ok(report) if report.is_empty() => Ok(()),
            Ok(report) => Err(report.first_error().cloned().unwrap_or_else(|| {
                Error::Kernel("graph shutdown reported a cleanup failure".into())
            })),
            Err(error) => Err(error),
        },
        Err(error) => {
            match graph.shutdown() {
                Ok(report) if !report.is_empty() => {
                    if let Some(cleanup_error) = report.first_error() {
                        eprintln!("run: warning: cleanup failure after run error: {cleanup_error}");
                    }
                }
                Err(cleanup_error) => {
                    eprintln!("run: warning: shutdown failed after run error: {cleanup_error}");
                }
                Ok(_) => {}
            }
            Err(error)
        }
    }
}

fn wait_for_graph(graph: &Graph, interrupted: &AtomicBool) -> Result<()> {
    loop {
        if interrupted.load(Ordering::SeqCst) {
            graph.cancel();
            return graph.wait_done();
        }
        match graph.wait_done_timeout(Duration::from_millis(50)) {
            // A terminated graph may be returning a kernel-originated timeout error;
            // do not confuse it with this polling timeout and wait forever.
            Err(Error::Timeout) if graph.state() != State::Terminated => {}
            result => return result,
        }
    }
}

fn prepare_run_config(config: &mut GraphConfig, config_path: &Path) -> Result<()> {
    if config.nodes.is_empty() {
        return Err(Error::InvalidArg(
            "run requires a graph with at least one node".into(),
        ));
    }
    if !config.input_ports.is_empty() || !config.output_ports.is_empty() {
        return Err(Error::InvalidArg(
            "run requires a self-contained graph without graph input_ports or output_ports; use check-config to validate host-driven graphs".into(),
        ));
    }
    let base = config_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    for (index, node) in config.nodes.iter_mut().enumerate() {
        resolve_node_paths(node, base, &format!("nodes[{index}]"))?;
    }
    Ok(())
}

fn resolve_node_paths(
    node: &mut lmflow::config::NodeConfig,
    base: &Path,
    context: &str,
) -> Result<()> {
    if let Some(block) = node.block.as_mut() {
        for (index, child) in block.iter_mut().enumerate() {
            resolve_node_paths(child, base, &format!("{context}.block[{index}]"))?;
        }
    }
    if node.kernel != FILE_SOURCE && node.kernel != FILE_SINK {
        return Ok(());
    }
    let raw_path = node
        .options
        .get("path")
        .and_then(YamlValue::as_str)
        .ok_or_else(|| {
            Error::InvalidArg(format!(
                "{context}.options.path must be a string for kernel {}",
                node.kernel
            ))
        })?;
    if raw_path.trim().is_empty() {
        return Err(Error::InvalidArg(format!(
            "{context}.options.path must not be empty for kernel {}",
            node.kernel
        )));
    }
    let path = PathBuf::from(raw_path);
    let resolved = if path.is_absolute() {
        path
    } else {
        base.join(path)
    };
    let mut options = match std::mem::replace(&mut node.options, YamlValue::Null) {
        YamlValue::Mapping(options) => options,
        _ => {
            return Err(Error::InvalidArg(format!(
                "{context}.options must be a mapping for kernel {}",
                node.kernel
            )));
        }
    };
    options.insert(
        YamlValue::String("path".into()),
        YamlValue::String(resolved.to_string_lossy().into_owned()),
    );
    node.options = YamlValue::Mapping(options);
    Ok(())
}

unsafe extern "C" fn log_to_stderr(
    _user: *mut std::ffi::c_void,
    level: i32,
    message: *const std::ffi::c_char,
) {
    if message.is_null() {
        return;
    }
    let message = CStr::from_ptr(message).to_string_lossy();
    let prefix = match level {
        LOG_ERROR => "error",
        LOG_WARN => "warn",
        LOG_INFO => "info",
        LOG_DEBUG => "debug",
        _ => "log",
    };
    let _ = writeln!(io::stderr().lock(), "[{prefix}] {message}");
}

fn install_log_sink() {
    set_log_callback(Some(log_to_stderr), std::ptr::null_mut());
}

#[derive(Default)]
struct FileSourceKernel {
    path: PathBuf,
    reader: Option<BufReader<File>>,
    line: String,
    line_number: u64,
    records: i64,
}

impl Kernel for FileSourceKernel {
    fn get_contract(contract: &mut KernelContract) {
        contract.output_type(0, type_id::I64);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let path = cc.option_str("path", "");
        if path.is_empty() {
            return Err(cc.fail("FileSource requires a non-empty path option"));
        }
        self.path = PathBuf::from(path);
        Ok(())
    }

    fn on_options_updated(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let path = cc.option_str("path", "");
        if path.is_empty() || Path::new(path) != self.path {
            return Err(cc.fail("FileSource cannot change `path` while running"));
        }
        Ok(())
    }

    fn begin_run(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let file = File::open(&self.path)
            .map_err(|error| cc.fail(&format!("cannot open {}: {error}", self.path.display())))?;
        self.reader = Some(BufReader::new(file));
        self.line.clear();
        self.line_number = 0;
        self.records = 0;
        Ok(())
    }

    fn end_run(&mut self, _cc: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        self.reader = None;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let reader = self
            .reader
            .as_mut()
            .ok_or_else(|| cc.fail("FileSource is not open"))?;
        loop {
            self.line.clear();
            let read = reader.read_line(&mut self.line).map_err(|error| {
                cc.fail(&format!(
                    "cannot read {} near line {}: {error}",
                    self.path.display(),
                    self.line_number + 1
                ))
            })?;
            if read == 0 {
                cc.source_done();
                return Ok(());
            }
            self.line_number += 1;
            let line = self.line.trim();
            if line.is_empty() {
                continue;
            }
            let value = line.parse::<i64>().map_err(|error| {
                cc.fail(&format!(
                    "{} line {}: expected an i64, got {:?}: {error}",
                    self.path.display(),
                    self.line_number,
                    line
                ))
            })?;
            cc.emit(0, Packet::from_i64(value))?;
            self.records += 1;
            cc.counter_add("FileSource.records", 1);
            return Ok(());
        }
    }
}

#[derive(Default)]
struct FileSinkKernel {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    records: i64,
}

impl Kernel for FileSinkKernel {
    fn get_contract(contract: &mut KernelContract) {
        contract.input_type(0, type_id::I64);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let path = cc.option_str("path", "");
        if path.is_empty() {
            return Err(cc.fail("FileSink requires a non-empty path option"));
        }
        self.path = PathBuf::from(path);
        Ok(())
    }

    fn on_options_updated(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let path = cc.option_str("path", "");
        if path.is_empty() || Path::new(path) != self.path {
            return Err(cc.fail("FileSink cannot change `path` while running"));
        }
        Ok(())
    }

    fn begin_run(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let file = File::create(&self.path)
            .map_err(|error| cc.fail(&format!("cannot create {}: {error}", self.path.display())))?;
        self.writer = Some(BufWriter::new(file));
        self.records = 0;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let value = cc
            .input(0)
            .and_then(Packet::as_i64)
            .ok_or_else(|| cc.fail("FileSink expected one I64 packet on input port 0"))?;
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| cc.fail("FileSink is not open"))?;
        writeln!(writer, "{value}")
            .map_err(|error| cc.fail(&format!("cannot write {}: {error}", self.path.display())))?;
        self.records += 1;
        cc.counter_add("FileSink.records", 1);
        Ok(())
    }

    fn end_run(&mut self, cc: &mut KernelCtx, _termination: RunTermination) -> Result<()> {
        if let Some(mut writer) = self.writer.take() {
            writer.flush().map_err(|error| {
                cc.fail(&format!("cannot flush {}: {error}", self.path.display()))
            })?;
        }
        if cc.log_enabled() {
            cc.log(
                LOG_INFO,
                &format!(
                    "FileSink wrote {} record(s) to {}",
                    self.records,
                    self.path.display()
                ),
            );
        }
        Ok(())
    }
}

fn register_file_kernels() -> Result<()> {
    register_kernel::<FileSourceKernel>(FILE_SOURCE)?;
    register_kernel::<FileSinkKernel>(FILE_SINK)?;
    Ok(())
}

fn node_kernel_label(node: &lmflow::config::NodeConfig) -> &str {
    if node.r#type == "route" {
        "__lmflow.route"
    } else if node.block.is_some() {
        "__lmflow.block"
    } else {
        node.kernel.as_str()
    }
}

fn summary_json(path: &str, plan: &GraphPlan) -> serde_json::Value {
    let config = &plan.config;
    json!({
        "ok": true,
        "path": path,
        "nodes": config.nodes.iter().map(|node| {
            let kernel = node_kernel_label(node);
            json!({
            "name": node.name,
            "kernel": kernel,
            "builtin": !is_user_visible_kernel(kernel),
            "type": node.r#type,
            "route": node.route.as_ref().map(|route| json!({
                "mode": format!("{:?}", route.mode).to_lowercase(),
                "unmatched": route.unmatched,
                "rules": route.routes.iter().map(|rule| json!({
                    "to": rule.to,
                    "default": rule.default,
                    "when": rule.when.as_ref().map(|predicate| predicate.summary()),
                })).collect::<Vec<_>>(),
            })),
            "executor": if node.executor.is_empty() { "default" } else { &node.executor },
            "inputs": node.input_ports,
            "outputs": node.output_ports,
            "input_policy": node.input_policy.r#type,
            "max_in_flight": node.max_in_flight,
            "rate_hz": node.rate,
            "input_queue_packets": node.input_queues.packets,
        })
        }).collect::<Vec<_>>(),
        "diagnostics": plan.diagnostics().iter().map(|diagnostic| json!({
            "code": diagnostic.code,
            "message": diagnostic.message,
        })).collect::<Vec<_>>(),
        "executors": config.executors.iter().map(|executor| json!({
            "name": executor.name,
            "type": if executor.r#type.is_empty() {
                "ThreadPoolExecutor"
            } else {
                &executor.r#type
            },
            "threads": executor.num_threads,
            "affinity": executor.affinity,
            "priority": executor.priority,
        })).collect::<Vec<_>>(),
        "graph_inputs": config.input_ports,
        "graph_outputs": config.output_ports,
        "edges": plan.edges.iter().map(|edge| json!({
            "name": edge.name,
            "producer": edge.producer.map(|index| format!("nodes[{index}]")).unwrap_or_else(|| "graph".into()),
            "consumers": edge.consumers.iter().map(|index| format!("nodes[{index}]")).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "subgraphs_expanded": config.subgraphs.is_empty(),
        "stats": stats_name(config.effective_stats_level()),
    })
}

fn print_summary(path: &str, plan: &GraphPlan) {
    let config = &plan.config;
    println!("ok: {path}");
    println!(
        "nodes: {} | executors: {} | graph inputs: {} | graph outputs: {}",
        config.nodes.len(),
        config.executors.len(),
        config.input_ports.len(),
        config.output_ports.len()
    );
    for edge in &plan.edges {
        println!(
            "  edge {}: producer={} consumers={}",
            edge.name,
            edge.producer
                .map(|index| format!("nodes[{index}]"))
                .unwrap_or_else(|| "graph".into()),
            edge.consumers.len()
        );
    }
    for (index, node) in config.nodes.iter().enumerate() {
        let name = if node.name.is_empty() {
            "<unnamed>"
        } else {
            &node.name
        };
        let executor = if node.executor.is_empty() {
            "default"
        } else {
            &node.executor
        };
        println!(
            "  node[{index}] {name}: kernel={} executor={} inputs={} outputs={}",
            node_kernel_label(node),
            executor,
            node.input_ports.len(),
            node.output_ports.len()
        );
    }
    println!("configuration-only preflight: no executors or kernel instances created");
}

fn stats_name(level: StatsLevel) -> &'static str {
    match level {
        StatsLevel::Off => "off",
        StatsLevel::Basic => "basic",
        StatsLevel::Full => "full",
    }
}

#[cfg(test)]
mod tests {
    use super::{is_user_visible_kernel, mask_placeholders};

    #[test]
    fn internal_execution_primitives_are_not_user_kernels() {
        for name in ["__lmflow.route", "__lmflow.block", "__lmflow.future"] {
            assert!(!is_user_visible_kernel(name), "{name}");
        }
        for name in ["FileSource", "ImageRead", "__lmflowx.Custom"] {
            assert!(is_user_visible_kernel(name), "{name}");
        }
    }

    #[test]
    fn placeholder_masking_ignores_comments_but_preserves_flow_sequences() {
        let text = concat!(
            "value: café ${live} # ${commented}\n",
            "# Malformed placeholders are harmless: ${\n",
            "# Invalid keys are harmless too: ${not-valid}\n",
            "flow: [${port}]\n",
        );
        let (masked, prefix, keys) = mask_placeholders(text).unwrap();
        assert_eq!(keys, ["live", "port"]);
        assert!(masked.contains("café"));
        assert!(masked.contains("# ${commented}"));
        assert!(masked.contains("${not-valid}"));
        let document: serde_yaml::Value = serde_yaml::from_str(&masked).unwrap();
        assert_eq!(
            document["value"].as_str().unwrap(),
            format!("café {prefix}0__")
        );
        assert_eq!(
            document["flow"][0].as_str().unwrap(),
            format!("{prefix}1__")
        );
    }

    #[test]
    fn placeholder_masking_respects_quotes_and_block_scalars() {
        let text = concat!(
            "double: \"hash # ${one}\" # ${ignored}\n",
            "single: 'it''s ${two}' # ${ignored}\n",
            "plain: it's # ${ignored}\n",
            "block: |\n",
            "  # literal ${three}\n",
            "  \"quoted\" ${four}\n",
            "after: ${five}\n",
        );
        let (masked, _, keys) = mask_placeholders(text).unwrap();
        assert_eq!(keys, ["one", "two", "three", "four", "five"]);
        let document: serde_yaml::Value = serde_yaml::from_str(&masked).unwrap();
        assert!(document["block"].as_str().unwrap().contains("literal"));
        assert!(document["block"].as_str().unwrap().contains("quoted"));
        assert!(document["after"].as_str().is_some());
    }

    #[test]
    fn placeholder_masking_handles_multiline_quoted_scalars() {
        let text = concat!(
            "double: \"first\n",
            "  \\\" # ${one}\n",
            "  last\" # ${ignored}\n",
            "single: 'first\n",
            "  '' # ${two}\n",
            "  last' # ${ignored}\n",
            "flow: {\n",
            "  \"nested\":\" # ${four}\"\n",
            "}\n",
            "after: ${three}\n",
        );
        let (masked, _, keys) = mask_placeholders(text).unwrap();
        assert_eq!(keys, ["one", "two", "four", "three"]);
        let document: serde_yaml::Value = serde_yaml::from_str(&masked).unwrap();
        assert!(document["double"].as_str().unwrap().contains('#'));
        assert!(document["single"].as_str().unwrap().contains('#'));
        assert!(document["flow"]["nested"].as_str().unwrap().contains('#'));
        assert!(document["after"].as_str().is_some());
    }

    #[test]
    fn finish_graph_run_surfaces_shutdown_cleanup_failures() {
        #[derive(Default)]
        struct FailingShutdownSource;

        impl lmflow::Kernel for FailingShutdownSource {
            fn process(&mut self, cc: &mut lmflow::KernelCtx) -> lmflow::Result<()> {
                cc.source_done();
                Ok(())
            }

            fn shutdown(&mut self, cc: &mut lmflow::KernelCtx) -> lmflow::Result<()> {
                Err(cc.fail("simulated shutdown flush failure"))
            }
        }

        let _ = lmflow::register_kernel::<FailingShutdownSource>("CliTestFailingShutdown");
        let cfg = super::GraphConfig::from_yaml(
            "nodes:
  - { name: src, kernel: CliTestFailingShutdown }
",
        )
        .unwrap();
        let graph = lmflow::Graph::from_config(cfg).unwrap();
        graph.start().unwrap();
        let wait_result = graph.wait_done();
        assert!(wait_result.is_ok(), "run itself should complete normally");
        let error = super::finish_graph_run(&graph, wait_result)
            .expect_err("shutdown cleanup failure must fail the CLI run");
        assert!(
            error
                .to_string()
                .contains("simulated shutdown flush failure"),
            "unexpected shutdown error: {error}"
        );
    }

    #[test]
    fn node_kernel_label_formats_route_and_block_nodes() {
        let cfg = super::GraphConfig::from_yaml(
            r#"
nodes:
  - name: router
    type: route
    input_ports: [in]
    output_ports: [out]
    routes:
      - { to: out, default: true }
  - name: blk
    input_ports: [out]
    output_ports: [done]
    block:
      - { name: s0, kernel: NotLinkedYet, input_ports: [out], output_ports: [done] }
input_ports: [in]
output_ports: [done]
"#,
        )
        .unwrap();
        let plan = super::GraphPlan::build(cfg).unwrap();
        assert_eq!(
            super::node_kernel_label(&plan.config.nodes[0]),
            "__lmflow.route"
        );
        assert_eq!(
            super::node_kernel_label(&plan.config.nodes[1]),
            "__lmflow.block"
        );
        let summary = super::summary_json("test.yaml", &plan);
        assert_eq!(summary["nodes"][0]["kernel"], "__lmflow.route");
        assert_eq!(summary["nodes"][0]["builtin"], true);
        assert_eq!(summary["nodes"][1]["kernel"], "__lmflow.block");
        assert_eq!(summary["nodes"][1]["builtin"], true);
    }

    #[test]
    fn parse_graph_args_handles_ui_preview_and_keep_open_flags() {
        let parse = |raw: &[&str]| {
            let owned: Vec<String> = raw.iter().map(|s| (*s).to_string()).collect();
            super::parse_graph_args(&owned, super::GraphCommandMode::Run)
        };

        let p = parse(&["g.yaml", "--ui-preview"]).unwrap();
        assert_eq!(p.ui_addr.as_deref(), Some(super::ui::DEFAULT_UI_ADDR));
        assert_eq!(p.ui_preview, Some(true));
        assert!(!p.ui_keep_open);

        let k = parse(&["g.yaml", "--ui-keep-open"]).unwrap();
        assert_eq!(k.ui_addr.as_deref(), Some(super::ui::DEFAULT_UI_ADDR));
        assert_eq!(k.ui_preview, None);
        assert!(k.ui_keep_open);

        let np = parse(&["g.yaml", "--ui", "127.0.0.1:9090", "--no-ui-preview"]).unwrap();
        assert_eq!(np.ui_addr.as_deref(), Some("127.0.0.1:9090"));
        assert_eq!(np.ui_preview, Some(false));

        assert!(parse(&["g.yaml", "--no-ui-preview"]).is_err());
        assert!(parse(&["g.yaml", "--ui", "--ui-preview", "--no-ui-preview"]).is_err());
        assert!(parse(&["g.yaml", "--ui", "--ui-keep-open", "--ui-keep-open"]).is_err());
    }
}
