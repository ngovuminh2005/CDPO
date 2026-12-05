"""Paper Table 15 (ZH UR ML MR GU): settings, backbone priority and budget.

Priority (state 2026-12-05, test-selected): Llama-3.1-8B first (has runs, ZH at 2/3), then Qwen3-8B and
Mistral-7B (no runs yet: first configs are transferred from the other backbones / settings).
"""
TABLE = "T15"
CULTURES = ["zh", "ur", "ml", "mr", "gu"]
MODELS = ["llama3_8b", "qwen3_8b", "mistral_7b"]
BUDGET_H = 15.0
