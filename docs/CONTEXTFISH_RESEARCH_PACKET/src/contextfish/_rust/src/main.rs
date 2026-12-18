use std::io::{self, Read, Write};

use contextfish_core::{select_json, SCHEMA};

fn main() {
    let mut input = String::new();
    let result = io::stdin()
        .read_to_string(&mut input)
        .map_err(|err| format!("failed to read request: {err}"))
        .and_then(|_| select_json(&input));

    let (body, exit_code) = match result {
        Ok(body) => (body, 0),
        Err(message) => (
            serde_json::json!({"schema": SCHEMA, "error": message}).to_string(),
            2,
        ),
    };

    let mut stdout = io::stdout().lock();
    let _ = writeln!(stdout, "{body}");
    if exit_code != 0 {
        std::process::exit(exit_code);
    }
}
