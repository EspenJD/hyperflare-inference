/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GLM think envelopes and raw-string/JSON argument tags from the chat template.

use crate::{
    Result,
    output::tagged::{RawArguments, ToolDialect, parameter_value, strict_nonstring_raw},
};
use serde_json::Value;

#[cfg(test)]
use crate::output::tagged::{OutputConfig, TaggedOutput};

/// The argument tags that `ArgumentTags::parse` reads. They are markers of the parser that
/// `ToolDialect` does not carry; `OutputPipeline::declared_markers` lists them.
pub(crate) const ARGUMENT_MARKERS: [&str; 4] =
    ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"];

/// Argument markers used by Hy4-flash (`HY_ARGUMENT_TAGS`).
pub(crate) const HY_ARGUMENT_MARKERS: [&str; 4] = [
    "<arg_key:opensource>",
    "</arg_key:opensource>",
    "<arg_value:opensource>",
    "</arg_value:opensource>",
];

fn parse_tagged_call(
    body: &str,
    tools: &[Value],
    markers: [&str; 4],
    dialect: &str,
    eos: bool,
) -> Result<Option<(String, String)>> {
    let [key_open, key_close, val_open, val_close] = markers;
    let body = body.trim();
    let split = body.find(key_open).unwrap_or(body.len());
    let name = body[..split].trim();
    if name.is_empty() {
        return Err("tool function name is empty".into());
    }
    if eos && name.chars().any(|c| c == '<' || c == '>' || c.is_whitespace()) {
        return Err(format!("incomplete {dialect} tool call").into());
    }
    let mut rest = &body[split..];
    let function = tools
        .iter()
        .filter_map(|tool| tool.get("function"))
        .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
    let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
    if eos && strict {
        return Err(format!("incomplete strict {dialect} tool call").into());
    }
    if eos && rest.trim().is_empty() {
        return Err(format!("incomplete {dialect} tool call").into());
    }
    let parameters = function.and_then(|function| function.get("parameters"));
    let properties = parameters
        .and_then(|parameters| parameters.get("properties"))
        .and_then(Value::as_object);
    let additional_properties = parameters
        .and_then(|parameters| parameters.get("additionalProperties"))
        .filter(|v| v.is_object() || v.as_bool() == Some(true));
    let mut arguments = RawArguments::new();
    while !rest.trim().is_empty() {
        let key = rest
            .trim_start()
            .strip_prefix(key_open)
            .ok_or_else(|| format!("{dialect} tool call requires an argument key"))?;
        let (key, tail) = key
            .split_once(key_close)
            .ok_or_else(|| format!("unterminated {dialect} argument key"))?;
        if key.is_empty() || arguments.contains_key(key) {
            return Err(format!("{dialect} argument names must be nonempty and unique").into());
        }
        let value = tail
            .trim_start()
            .strip_prefix(val_open)
            .ok_or_else(|| format!("{dialect} argument requires a value tag"))?;
        let schema = properties
            .and_then(|p| p.get(key))
            .or(additional_properties);
        let Ok(container) =
            super::tagged::container_parameter(value, schema.filter(|_| strict))
        else {
            return Ok(None);
        };
        if let Some((parsed, remaining)) = container
            && let Some(next) = remaining.strip_prefix(val_close)
        {
            arguments.insert(key.to_owned(), parsed);
            rest = next;
            continue;
        }
        let (value, tail) = value
            .split_once(val_close)
            .ok_or_else(|| format!("unterminated {dialect} argument value"))?;
        if let Some(raw_json) = strict_nonstring_raw(value, schema.filter(|_| strict)) {
            arguments.insert(key.to_owned(), raw_json);
        } else {
            arguments.insert_value(key.to_owned(), &parameter_value(value, schema)?)?;
        }
        rest = tail;
    }
    Ok(Some((name.to_owned(), arguments.to_json_string()?)))
}

pub struct ArgumentTags;
impl ArgumentTags {
    fn parse_body(
        body: &str,
        tools: &[Value],
        eos: bool,
    ) -> Result<Option<Vec<(String, String)>>> {
        Ok(parse_tagged_call(body, tools, ARGUMENT_MARKERS, "GLM", eos)?.map(|call| vec![call]))
    }
}
impl ToolDialect for ArgumentTags {
    const NAME: &'static str = "GLM";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_candidate(body, tools)?.ok_or_else(|| "incomplete JSON argument".into())
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Option<Vec<(String, String)>>> {
        Self::parse_body(body, tools, false)
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, true)?.ok_or_else(|| "incomplete GLM tool call".into())
    }
    fn starts_call(text: &str) -> Option<bool> {
        // Calls continue with the function name and an argument key or closing tag;
        // quoted tags followed by prose remain text.
        let text = text.strip_prefix(Self::OPEN).unwrap_or(text).trim_start();
        if text.is_empty() {
            return None;
        }
        let end = text.find(|c: char| c == '<' || c == '>' || c.is_whitespace())?;
        if end == 0 {
            return Some(false);
        }
        let next = text[end..].trim_start();
        if ["<arg_key>", "</tool_call>"]
            .iter()
            .any(|tag| next.starts_with(tag))
        {
            Some(true)
        } else if ["<arg_key>", "</tool_call>"]
            .iter()
            .any(|tag| tag.starts_with(next))
        {
            None
        } else {
            Some(false)
        }
    }
}

pub struct HyArgumentTags;
impl HyArgumentTags {
    fn parse_body(
        body: &str,
        tools: &[Value],
        eos: bool,
    ) -> Result<Option<Vec<(String, String)>>> {
        let mut rest = body.trim();
        if rest.is_empty() {
            return if eos {
                Err("incomplete Hy4 tool call".into())
            } else {
                Ok(Some(Vec::new()))
            };
        }
        let mut calls = Vec::new();
        while !rest.is_empty() {
            let (call_body, tail, call_eos) =
                if let Some(inner) = rest.strip_prefix("<tool_call:opensource>") {
                    if let Some((call_body, tail)) = inner.split_once("</tool_call:opensource>") {
                        (call_body, tail.trim_start(), false)
                    } else if eos {
                        (inner, "", true)
                    } else {
                        return Ok(None);
                    }
                } else if let Some((call_body, tail)) = rest.split_once("</tool_call:opensource>") {
                    (call_body, tail.trim_start(), false)
                } else {
                    (rest, "", eos)
                };
            let Some(call) = parse_tagged_call(
                call_body,
                tools,
                HY_ARGUMENT_MARKERS,
                "Hy4",
                eos || call_eos,
            )? else {
                return Ok(None);
            };
            calls.push(call);
            rest = tail;
        }
        Ok(Some(calls))
    }
}
impl ToolDialect for HyArgumentTags {
    const NAME: &'static str = "Hy4";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<tool_calls:opensource>";
    const CLOSE: &'static str = "</tool_calls:opensource>";
    const FUNCTION: Option<(&'static str, &'static str)> =
        Some(("<tool_call:opensource>", "</tool_call:opensource>"));

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_candidate(body, tools)?.ok_or_else(|| "incomplete JSON argument".into())
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Option<Vec<(String, String)>>> {
        Self::parse_body(body, tools, false)
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, true)?.ok_or_else(|| "incomplete Hy4 tool call".into())
    }
}

#[cfg(test)]
type ArgumentTagOutput = TaggedOutput<ArgumentTags>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        output::{Input, ModelOutput, Termination},
        server::output::Accumulator,
    };
    use serde_json::json;

    fn config() -> OutputConfig {
        OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Reasoning,
            tools: vec![json!({"type":"function", "function": {
            "name":"run", "parameters":{"type":"object", "properties":{
                "text":{"type":"string"}, "count":{"type":"integer"}, "enabled":{"type":"boolean"},
                "items":{"type":"array"}, "options":{"type":"object"}, "empty":{"type":"null"}
            }}}})],
        }
    }

    #[test]
    fn declared_markers_are_the_tags_the_parser_reads() {
        let [key, key_end, value, value_end] = ARGUMENT_MARKERS;
        let parsed = ArgumentTags::parse(
            &format!("run{key}text{key_end}{value}hello{value_end}"),
            &config().tools,
        )
        .unwrap();
        assert_eq!(
            parsed,
            [("run".to_owned(), r#"{"text":"hello"}"#.to_owned())]
        );
        let syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/glm53.json"
        ))
        .unwrap()
        .frontend;
        let declared = crate::output::OutputPipeline::declared_markers(&syntax);
        assert!(
            ARGUMENT_MARKERS.iter().all(|tag| declared.contains(tag)),
            "{declared:?}"
        );
    }

    #[test]
    fn split_streams_preserve_reasoning_and_decode_typed_tool_arguments() {
        let text = "\nreason α\n</think>\nAnswer\n<tool_call>run<arg_key>text</arg_key><arg_value>\nhello α\n</arg_value><arg_key>count</arg_key><arg_value>2</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value><arg_key>items</arg_key><arg_value>[1,2]</arg_value><arg_key>options</arg_key><arg_value>{\"x\":1}</arg_value><arg_key>empty</arg_key><arg_value>null</arg_value></tool_call><tool_call>run</tool_call>\nend";
        for boundary in text
            .char_indices()
            .map(|(index, _)| index)
            .chain([text.len()])
        {
            let mut parser = ArgumentTagOutput::new(config());
            let mut output = Accumulator::new("test".into());
            output
                .apply(parser.push(Input::Text(&text[..boundary])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[boundary..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "\nreason α\n");
            assert_eq!(message["content"], "\nAnswer\n\nend");
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0]["function"]["name"], "run");
            let arguments: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                arguments,
                json!({"text":"\nhello α\n", "count":2, "enabled":true, "items":[1,2], "options":{"x":1}, "empty":null})
            );
            assert_eq!(calls[1]["function"]["arguments"], "{}");
        }
    }

    #[test]
    fn malformed_calls_fail() {
        for body in [
            "",
            "run<arg_key></arg_key><arg_value>x</arg_value>",
            "run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value>",
            "run<arg_key>text</arg_key><arg_value>unfinished",
            "run<arg_key>x</arg_key>text",
        ] {
            assert!(
                ArgumentTags::parse(body, &config().tools).is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn invalid_type_declarations_fail_unless_a_valid_branch_matches() {
        let tools = vec![json!({"type":"function", "function": {
        "name":"run", "parameters":{"type":"object", "properties":{
            "bad":{"type":42}, "union":{"anyOf":[{"type":42}]},
            "mixed":{"oneOf":[{"type":42},{"type":"integer"}]}
        }}}})];
        let call = |key: &str, value: &str| {
            ArgumentTags::parse(
                &format!("run<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"),
                &tools,
            )
        };
        for (key, value) in [("bad", "123"), ("union", "123"), ("mixed", "two")] {
            assert!(call(key, value).is_err(), "{key}={value}");
        }
        assert_eq!(call("mixed", "123").unwrap()[0].1, "{\"mixed\":123}");
    }

    #[test]
    fn mismatched_argument_types_retain_generated_values_without_coercion() {
        let tools = vec![json!({"type":"function", "function": {
        "name":"run", "parameters":{"type":"object", "properties":{
            "count":{"type":"integer"}, "enabled":{"type":"boolean"},
            "items":{"type":"array"}, "choice":{"anyOf":[{"type":"integer"},{"type":"null"}]},
            "listed":{"anyOf":[{"type":"object"},{"type":"string"}]}
        }}}})];
        let text = "</think><tool_call>run<arg_key>enabled</arg_key><arg_value>\"true\"</arg_value><arg_key>count</arg_key><arg_value>two</arg_value><arg_key>items</arg_key><arg_value>2.5</arg_value><arg_key>choice</arg_key><arg_value>false</arg_value><arg_key>listed</arg_key><arg_value>3</arg_value></tool_call>";
        for split in text.char_indices().map(|(at, _)| at) {
            let mut parser = ArgumentTagOutput::new(OutputConfig {
                tools: tools.clone(),
                ..config()
            });
            let mut output = Accumulator::new("test".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            let arguments: Value = serde_json::from_str(
                message["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                arguments,
                json!({"enabled":"true", "count":"two", "items":2.5, "choice":false, "listed":"3"}),
                "split {split}"
            );
        }
    }

    #[test]
    fn prose_tool_tag_mentions_remain_answer_text() {
        let call = "<tool_call>run<arg_key>text</arg_key><arg_value>x</arg_value></tool_call>";
        for (text, content, calls) in [
            (
                "</think>The `<tool_call>` tag wraps calls. END".to_owned(),
                "The `<tool_call>` tag wraps calls. END",
                0,
            ),
            (
                "</think>Write <tool_call> or `<tool_call>run` literally.".to_owned(),
                "Write <tool_call> or `<tool_call>run` literally.",
                0,
            ),
            (
                format!("</think>Quote `<tool_call>` here.\n{call}"),
                "Quote `<tool_call>` here.\n",
                1,
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at) {
                let mut parser = ArgumentTagOutput::new(config());
                let mut output = Accumulator::new("test".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                output.finish().unwrap();
                let message = output.message();
                assert_eq!(message["content"], content, "{text:?} at {split}");
                let tools = message["tool_calls"]
                    .as_array()
                    .map_or(&[][..], Vec::as_slice);
                assert_eq!(tools.len(), calls, "{text:?} at {split}");
                if let Some(tool) = tools.first() {
                    assert_eq!(tool["function"]["name"], "run");
                    assert_eq!(tool["function"]["arguments"], "{\"text\":\"x\"}");
                }
            }
        }
    }

    #[test]
    fn truncation_and_structured_output_keep_protocol_semantics() {
        let mut parser = ArgumentTagOutput::new(config());
        parser
            .push(Input::Text("</think><tool_call>run<arg_key>text</arg_key>"))
            .unwrap();
        assert!(parser.finish(Termination::OutputLimit).unwrap().is_empty());
        let mut parser = ArgumentTagOutput::new(OutputConfig {
            structured: true,
            start: crate::output::tagged::OutputStart::Content,
            ..config()
        });
        assert_eq!(
            parser
                .push(Input::Text("<think>{\"x\":1}</think>"))
                .unwrap(),
            vec![crate::output::Event::Content(
                "<think>{\"x\":1}</think>".into()
            )]
        );
    }

    #[test]
    fn unclosed_eos_calls_recover_complete_arguments_across_every_utf8_split() {
        let cases: &[(&str, crate::output::tagged::OutputStart, Option<&str>, Option<&str>, &[(&str, Value)])] = &[
            (
                "\nreason α\n</think><tool_call>run<arg_key>text</arg_key><arg_value>\nhello α\n</arg_value><arg_key>count</arg_key><arg_value>2</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value><arg_key>items</arg_key><arg_value>[1,2]</arg_value><arg_key>options</arg_key><arg_value>{\"x\":1}</arg_value><arg_key>empty</arg_key><arg_value>null</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                Some("\nreason α\n"),
                None,
                &[(
                    "run",
                    json!({"text":"\nhello α\n", "count":2, "enabled":true, "items":[1,2], "options":{"x":1}, "empty":null}),
                )],
            ),
            (
                "</think>\nChecking.\n<tool_call>run\n<arg_key>text</arg_key>\n<arg_value></arg_value>\n",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                Some("\nChecking.\n"),
                &[("run", json!({"text":""}))],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>literal <arg_key>k</arg_key> value</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                None,
                &[("run", json!({"text":"literal <arg_key>k</arg_key> value"}))],
            ),
            (
                "</think><tool_call>undeclared_fn<arg_key>count</arg_key><arg_value>7</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                None,
                &[("undeclared_fn", json!({"count":"7"}))],
            ),
            (
                "</think>First.\n<tool_call>run<arg_key>count</arg_key><arg_value>1</arg_value></tool_call>\nSecond.\n<tool_call>run<arg_key>count</arg_key><arg_value>2</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                Some("First.\n\nSecond.\n"),
                &[
                    ("run", json!({"count":1})),
                    ("run", json!({"count":2})),
                ],
            ),
            (
                "run<arg_key>text</arg_key><arg_value>prefilled</arg_value>\n",
                crate::output::tagged::OutputStart::ToolBody,
                None,
                None,
                &[("run", json!({"text":"prefilled"}))],
            ),
        ];
        for &(text, start, reasoning, content, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = ArgumentTagOutput::new(OutputConfig { start, ..config() });
                let mut output = Accumulator::new("eos".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                output.finish().unwrap();
                let message = output.message();
                assert_eq!(
                    message.get("reasoning_content").and_then(Value::as_str),
                    reasoning,
                    "{text:?} split {split}"
                );
                assert_eq!(
                    message.get("content").and_then(Value::as_str),
                    content,
                    "{text:?} split {split}"
                );
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for (index, ((name, expected_args), call)) in
                    expected_calls.iter().zip(calls.iter()).enumerate()
                {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split} call {index}");
                }
            }
        }
        // Implicit reasoning end when `<tool_call>` is declared as a terminal marker.
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
        });
        syntax.reasoning = Some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<tool_call>".into()],
        });
        let implicit = "Need to run.<tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>";
        for split in implicit.char_indices().map(|(at, _)| at) {
            let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
                syntax: syntax.clone(),
                control_tokens: vec![],
                content: config(),
            });
            let mut output = Accumulator::new("implicit".into());
            for part in [&implicit[..split], &implicit[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "Need to run.", "split {split}");
            assert_eq!(message["tool_calls"][0]["function"]["name"], "run");
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                r#"{"text":"ok"}"#
            );
        }
        // Undecided opener during implicit reasoning end still errors and never fabricates.
        let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
            syntax,
            control_tokens: vec![],
            content: config(),
        });
        parser
            .push(Input::Text("Need to run.<tool_call>run"))
            .unwrap();
        assert!(parser.finish(Termination::Eos).is_err());
    }

    #[test]
    fn unclosed_eos_calls_reject_incomplete_truncated_strict_and_undecided_inputs() {
        for incomplete in [
            "</think><tool_call>",
            "</think><tool_call>   ",
            "</think><tool_call>run",
            "</think><tool_call>run   ",
            "</think><tool_call>run<arg",
            "</think><tool_call>run</tool",
            "</think>Write <tool_call>run",
            "</think><tool_call>run<arg_key>text</arg_key>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>unfinished",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value></tool",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>trailing",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value><arg_key>count",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value><arg_key>count</arg_key><arg_value>2",
            "</think><tool_call>run<arg_key></arg_key><arg_value>a</arg_value>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><tool_call>run<arg_key>text</arg_key><arg_value>b</arg_value>",
        ] {
            for split in incomplete.char_indices().map(|(at, _)| at) {
                let mut parser = ArgumentTagOutput::new(config());
                let pushed = parser
                    .push(Input::Text(&incomplete[..split]))
                    .and_then(|_| parser.push(Input::Text(&incomplete[split..])));
                assert!(
                    pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                    "{incomplete:?} at split {split}"
                );
            }
        }
        // OutputStart::ToolBody rejects bare or malformed function names at EOS.
        for body in [
            "run",
            "run<arg",
            "bad name<arg_key>text</arg_key><arg_value>x</arg_value>",
            "bad<name<arg_key>text</arg_key><arg_value>x</arg_value>",
            "bad>name<arg_key>text</arg_key><arg_value>x</arg_value>",
        ] {
            let mut parser = ArgumentTagOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::ToolBody,
                ..config()
            });
            parser.push(Input::Text(body)).unwrap();
            assert!(parser.finish(Termination::Eos).is_err(), "{body:?}");
        }
        // Strict tools still require explicit `</tool_call>` at EOS while non-strict siblings recover.
        let mixed_tools = vec![
            json!({"type":"function", "function": {
                "name":"strict_run", "strict":true,
                "parameters":{"type":"object", "additionalProperties":false, "required":["text"],
                    "properties":{"text":{"type":"string"}}}
            }}),
            json!({"type":"function", "function": {
                "name":"loose_run",
                "parameters":{"type":"object", "properties":{"text":{"type":"string"}}}
            }}),
        ];
        let mut strict_parser = ArgumentTagOutput::new(OutputConfig {
            tools: mixed_tools.clone(),
            ..config()
        });
        strict_parser
            .push(Input::Text(
                "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>ok</arg_value>",
            ))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        let mut loose_parser = ArgumentTagOutput::new(OutputConfig {
            tools: mixed_tools,
            ..config()
        });
        loose_parser
            .push(Input::Text(
                "</think><tool_call>loose_run<arg_key>text</arg_key><arg_value>ok</arg_value>",
            ))
            .unwrap();
        let events = loose_parser.finish(Termination::Eos).unwrap();
        assert_eq!(
            events,
            vec![
                crate::output::Event::ToolBegin {
                    index: 0,
                    name: "loose_run".into(),
                    id: None,
                },
                crate::output::Event::ToolArguments {
                    index: 0,
                    text: r#"{"text":"ok"}"#.into(),
                },
                crate::output::Event::ToolEnd { index: 0 },
            ]
        );
        // Non-EOS termination causes always omit unclosed calls, even when arguments are closed.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = ArgumentTagOutput::new(config());
            parser
                .push(Input::Text(
                    "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>",
                ))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn starts_call_is_prefix_monotonic_and_never_confirms_bare_names() {
        const TOKENS: [&str; 10] = [
            "run",
            " ",
            "\n",
            "<arg_key>",
            "</tool_call>",
            "<arg",
            "</tool",
            "<",
            ">",
            "α",
        ];
        // Exhaustively check all 1..=3 token sequences after `<tool_call>` at every
        // UTF-8 prefix/extension boundary pair.
        let mut samples = Vec::new();
        for &a in &TOKENS {
            samples.push(format!("<tool_call>{a}"));
            for &b in &TOKENS {
                samples.push(format!("<tool_call>{a}{b}"));
                for &c in &TOKENS {
                    samples.push(format!("<tool_call>{a}{b}{c}"));
                }
            }
        }
        let (mut saw_true, mut saw_false, mut saw_none) = (false, false, false);
        for full in &samples {
            let mut prev: Option<bool> = None;
            for (at, _) in full.char_indices().chain([(full.len(), '\0')]) {
                if at < ArgumentTags::OPEN.len() {
                    continue;
                }
                let prefix = &full[..at];
                let decision = ArgumentTags::starts_call(prefix);
                match decision {
                    Some(true) => saw_true = true,
                    Some(false) => saw_false = true,
                    None => saw_none = true,
                }
                if let Some(settled) = prev {
                    assert_eq!(
                        decision,
                        Some(settled),
                        "non-monotonic starts_call transition on {full:?} at {at} ({prefix:?})"
                    );
                }
                if !prefix.contains("<arg_key>") && !prefix.contains("</tool_call>") {
                    assert_ne!(
                        decision,
                        Some(true),
                        "confirmed without delimiter on {prefix:?}"
                    );
                }
                prev = prev.or(decision);
            }
        }
        assert!(saw_true && saw_false && saw_none);
    }

    #[test]
    fn unconstrained_and_union_schemas_preserve_json_values() {
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "apply_filters",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filters": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "column": {"type": "string"},
                                    "value": {}
                                }
                            }
                        },
                        "any_val": {},
                        "described": {"description": "Any value"},
                        "str_or_any": {"anyOf": [{"type": "string"}, {}]},
                        "str_or_arr": {"anyOf": [{"type": "string"}, {"type": "array"}]},
                        "type_list": {"type": ["string", "array"]},
                        "all_str": {"allOf": [{"description": "text"}, {"type": "string"}]},
                        "str_enum": {"enum": ["1", "2"]},
                        "str_const": {"const": "1"},
                        "plain": {}
                    },
                    "additionalProperties": true
                }
            }
        })];
        let body = concat!(
            "apply_filters",
            "<arg_key>filters</arg_key><arg_value>[{\"column\":\"name\",\"value\":[\"user_input\"]}]</arg_value>",
            "<arg_key>any_val</arg_key><arg_value>[\"user_input\"]</arg_value>",
            "<arg_key>described</arg_key><arg_value>{\"k\":1}</arg_value>",
            "<arg_key>str_or_any</arg_key><arg_value>[1,2]</arg_value>",
            "<arg_key>str_or_arr</arg_key><arg_value>[\"a\"]</arg_value>",
            "<arg_key>type_list</arg_key><arg_value>[\"b\"]</arg_value>",
            "<arg_key>all_str</arg_key><arg_value>[1,2]</arg_value>",
            "<arg_key>str_enum</arg_key><arg_value>1</arg_value>",
            "<arg_key>str_const</arg_key><arg_value>1</arg_value>",
            "<arg_key>plain</arg_key><arg_value>plain text</arg_value>",
            "<arg_key>extra</arg_key><arg_value>[\"from_additional\"]</arg_value>"
        );
        let calls = ArgumentTags::parse(body, &tools).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({
                "filters": [{"column": "name", "value": ["user_input"]}],
                "any_val": ["user_input"],
                "described": {"k": 1},
                "str_or_any": [1, 2],
                "str_or_arr": ["a"],
                "type_list": ["b"],
                "all_str": "[1,2]",
                "str_enum": "1",
                "str_const": "1",
                "plain": "plain text",
                "extra": ["from_additional"]
            })
        );
    }


    #[test]
    fn hy4_argument_tags_stream_reasoning_multiple_and_bare_calls() {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::HyArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
        });
        syntax.reasoning = Some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::HyThink,
            open: "<think:opensource>".into(),
            close: "</think:opensource>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<tool_calls:opensource>".into()],
        });
        let declared = crate::output::OutputPipeline::declared_markers(&syntax);
        assert!(HY_ARGUMENT_MARKERS.iter().all(|tag| declared.contains(tag)), "{declared:?}");
        assert!(declared.contains(&"<tool_calls:opensource>"));
        assert!(declared.contains(&"<tool_call:opensource>"));
        assert!(declared.contains(&"</think:opensource>"));

        let segments: &[(Option<u32>, &str)] = &[
            (None, "plan step"),
            (Some(120030), "</think:opensource>"),
            (None, "Checking.<tool_calls:opensource><tool_call:opensource>run<arg_key:opensource>text</arg_key:opensource><arg_value:opensource>hi</arg_value:opensource><arg_key:opensource>count</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource><tool_call:opensource>run</tool_call:opensource></tool_calls:opensource>"),
        ];
        for chunk_len in [1usize, 5, 17, 1024] {
            let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
                syntax: syntax.clone(),
                control_tokens: vec![
                    (120029, "<think:opensource>".into()),
                    (120030, "</think:opensource>".into()),
                ],
                content: config(),
            });
            let mut output = Accumulator::new("hy4".into());
            for &(tok, seg) in segments {
                if let Some(id) = tok {
                    output.apply(parser.push(Input::Token(id)).unwrap()).unwrap();
                }
                let mut i = 0;
                while i < seg.len() {
                    let mut end = (i + chunk_len).min(seg.len());
                    while !seg.is_char_boundary(end) {
                        end += 1;
                    }
                    output.apply(parser.push(Input::Text(&seg[i..end])).unwrap()).unwrap();
                    i = end;
                }
            }
            output.apply(parser.finish(Termination::Eos).unwrap()).unwrap();
            output.finish().unwrap();
            let msg = output.message();
            assert_eq!(msg["reasoning_content"], "plan step", "chunk={chunk_len}");
            assert_eq!(msg["content"], "Checking.", "chunk={chunk_len}");
            let calls = msg["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 2, "chunk={chunk_len}");
            assert_eq!(calls[0]["function"]["name"], "run");
            assert_eq!(
                serde_json::from_str::<Value>(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap(),
                json!({"text": "hi", "count": 3})
            );
            assert_eq!(calls[1]["function"]["name"], "run");
            assert_eq!(calls[1]["function"]["arguments"], "{}");
        }
    }

    #[test]
    fn hy4_real_chat_template_compiles_and_renders_when_present() {
        let tpl_path = std::path::Path::new("/models/hy4/chat_template.jinja");
        let tok_path = std::path::Path::new("/models/hy4/tokenizer.json");
        if !tpl_path.exists() || !tok_path.exists() {
            return;
        }
        use sha2::{Digest, Sha256};
        let asset = |p: &std::path::Path| {
            let bytes = std::fs::read(p).unwrap();
            crate::frontend::Asset {
                path: p.to_path_buf(),
                sha256: format!("{:x}", Sha256::digest(&bytes)),
                range: None,
            }
        };
        let settings = crate::frontend::FrontendSettings {
            prompt_encoder: crate::frontend::PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings {
                bos_token: Some("<｜hy_start:opensource｜>".into()),
                eos_token: Some("<｜hy_end:opensource｜>".into()),
                ..Default::default()
            },
            eos_token_ids: vec![120025],
            template_encoding: crate::frontend::TemplateEncoding::Text,
            #[cfg(feature = "images")]
            image: None,
        };
        let raw_tpl = std::fs::read_to_string(tpl_path).unwrap();
        let annotated = raw_tpl.replacen(
            "{%- if add_generation_prompt %}",
            "{%- mark -%}{%- if add_generation_prompt %}",
            1,
        ).replacen(
            "{%- endfor %}",
            "{%- mark -%}{%- endfor %}",
            1,
        );
        let tmp_tpl = std::env::temp_dir().join("hy4_chat_template_marked.jinja");
        std::fs::write(&tmp_tpl, &annotated).unwrap();
        let frontend = crate::frontend::Frontend::load(
            crate::frontend::FrontendAssets {
                tokenizer: asset(tok_path),
                tokens: settings.tokenizer.clone(),
                chat_template: Some(asset(&tmp_tpl)),
            },
            serde_json::Map::new(),
        )
        .unwrap();
        let msgs = vec![json!({"role": "user", "content": "Hi"})];
        let mut opts = serde_json::Map::new();
        opts.insert("add_generation_prompt".into(), json!(true));
        opts.insert("reasoning_effort".into(), json!("no_think"));
        let r_no = frontend.render_chat(&msgs, &opts).unwrap();
        assert!(r_no.text.ends_with("<think:opensource></think:opensource>"), "no_think: {}", r_no.text);
        opts.insert("reasoning_effort".into(), json!("high"));
        let r_hi = frontend.render_chat(&msgs, &opts).unwrap();
        assert!(r_hi.text.ends_with("<think:opensource>"), "high: {}", r_hi.text);
        opts.insert("tools".into(), json!([{"type": "function", "function": {"name": "ping", "description": "Ping", "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}}}]));
        let r_tools = frontend.render_chat(&msgs, &opts).unwrap();
        assert!(r_tools.text.contains("ping"), "tools: {}", r_tools.text);
    }
}
