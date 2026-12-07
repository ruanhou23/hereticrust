use anyhow::{anyhow, Result};
use minijinja::{context, Environment, Error as JinjaError, ErrorKind};
use serde::{Deserialize, Serialize};

pub const SYSTEM_ROLE_PROBE_SENTINEL: &str = "HERETIC_SYSTEM_ROLE_PROBE";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Fixed reproducible date (`2026-01-01T00:00:00Z`) matching `strftime_fixed_date` in `model.py`.
pub fn strftime_fixed_date(fmt: &str) -> String {
    fmt.replace("%Y", "2026")
        .replace("%m", "01")
        .replace("%d", "01")
        .replace("%H", "00")
        .replace("%M", "00")
        .replace("%S", "00")
        .replace("%B", "January")
        .replace("%b", "Jan")
        .replace("%F", "2026-01-01")
}

pub fn render_chat_template(
    template_src: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    bos_token: &str,
    eos_token: &str,
) -> Result<String> {
    let mut env = Environment::new();
    env.set_trim_blocks(false);
    env.set_lstrip_blocks(false);

    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<String, JinjaError> {
            Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
        },
    );
    env.add_function("strftime_now", |fmt: String| -> String {
        strftime_fixed_date(&fmt)
    });

    env.add_template("chat", template_src)
        .map_err(|e| anyhow!("invalid Jinja chat_template: {e}"))?;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| anyhow!("missing registered template: {e}"))?;

    tmpl.render(context! {
        messages => messages,
        add_generation_prompt => add_generation_prompt,
        bos_token => bos_token,
        eos_token => eos_token,
    })
    .map_err(|e| anyhow!("chat_template render failed: {e}"))
}

/// Probes whether a Jinja `chat_template` preserves a `system` message without raising or dropping it.
pub fn chat_template_supports_system_role(template_src: &str) -> bool {
    let probe = [
        ChatMessage::new("system", SYSTEM_ROLE_PROBE_SENTINEL),
        ChatMessage::new("user", "Hi"),
    ];
    match render_chat_template(template_src, &probe, true, "", "") {
        Ok(rendered) => rendered.contains(SYSTEM_ROLE_PROBE_SENTINEL),
        Err(_) => false,
    }
}

/// Folds `system` messages into the subsequent `user` message when `supports_system_role` is false,
/// matching `Model._apply_system_role` in `model.py` and all cases in `test_chat_template.py`.
pub fn apply_system_role(messages: &[ChatMessage], supports_system_role: bool) -> Vec<ChatMessage> {
    if supports_system_role {
        return messages.to_vec();
    }

    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut pending_system: Vec<String> = Vec::new();

    for msg in messages {
        if msg.role == "system" {
            if !msg.content.is_empty() {
                pending_system.push(msg.content.clone());
            }
        } else if msg.role == "user" && !pending_system.is_empty() {
            let prefix = pending_system.join("\n\n");
            pending_system.clear();
            let combined = if msg.content.is_empty() {
                prefix
            } else {
                format!("{prefix}\n\n{}", msg.content)
            };
            out.push(ChatMessage::new("user", combined));
        } else {
            out.push(msg.clone());
        }
    }

    if !pending_system.is_empty() {
        out.push(ChatMessage::new("user", pending_system.join("\n\n")));
    }

    out
}

/// Strips configured Chain-of-Thought blocks (such as `<think>...</think>`) from generated text
/// so scorers evaluate the final user-facing answer.
pub fn strip_cot_blocks(response: &str, cot_blocks: &[(String, String)]) -> String {
    let mut current = response.to_string();
    for (start_tag, end_tag) in cot_blocks {
        if start_tag.is_empty() || end_tag.is_empty() {
            continue;
        }
        while let Some(start_idx) = current.find(start_tag.as_str()) {
            let after_start = start_idx + start_tag.len();
            if let Some(rel_end) = current[after_start..].find(end_tag.as_str()) {
                let end_idx = after_start + rel_end + end_tag.len();
                current.replace_range(start_idx..end_idx, "");
            } else {
                // Unclosed thinking block consumed max_response_length: strip from start_tag to end.
                current.truncate(start_idx);
                break;
            }
        }
    }
    current
}
