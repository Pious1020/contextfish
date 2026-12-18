# Contextfish mathematical research packet

Start with docs/CONTEXTFISH_DEEP_RESEARCH_PROMPT.md. It is the complete research prompt and can be used without the rest of this packet.

The assignment is to derive an implementable mathematical evaluator for task- and state-conditioned snippet/bundle utility, including redundancy, complementarity, learning, and optimization. The supporting reports and source are a partial snapshot, not an instruction to launch new trials.

Recommended reading order:
1. The prompt.
2. docs/BROAD_EVALUATION_REPORT.md and its primary CSV.
3. src/contextfish/packing.py, evaluation.py, and _rust/src/lib.rs.
4. The two chess reports.
5. Earlier evaluator and literature reports as needed.

The latest broad report supersedes older README performance impressions. Older architecture documents can differ from current source. Existing literature links are research leads and should be verified from primary sources.

This packet intentionally omits repository working copies, gold solution patches, agent patches, raw agent conversations, model weights, dependency environments, and large archival evidence. Some links in the original reports therefore point to artifacts not included here. Their absence is not a claim that those artifacts do not exist.

PACKET_MANIFEST.json lists SHA-256 hashes and sizes for every supplied project file. Relative project paths are preserved. The packet is intended as reasoning context, not a complete reproducible evaluation environment.
