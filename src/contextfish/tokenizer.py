"""Exact local encoding counts, with recorded tokenizer identity."""
from importlib.metadata import version
import json
from pathlib import Path

import tiktoken


class TokenCounter:
    def __init__(self, profile=None):
        if isinstance(profile, (str, Path)):
            profile = json.loads(Path(profile).read_text())
        profile = profile or {"encoding": "o200k_base"}
        installed = version("tiktoken")
        if profile.get("package_version") and profile["package_version"] != installed:
            raise ValueError(f"tokenizer version mismatch: profile requires {profile['package_version']}, installed {installed}")
        if profile.get("encoding"):
            self.encoding = tiktoken.get_encoding(profile["encoding"])
        elif profile.get("model"):
            self.encoding = tiktoken.encoding_for_model(profile["model"])
        else:
            raise ValueError("tokenizer profile needs an encoding or recognized model")
        self.profile = {"encoding": self.encoding.name, "model": profile.get("model"),
                        "package": "tiktoken", "package_version": installed,
                        "accounting": "exact_local_encoding"}

    def count(self, text):
        # Repository text is literal, including token-looking strings.
        return len(self.encoding.encode(text, disallowed_special=()))
