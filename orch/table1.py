"""Paper Table 1 (KO JA VI HI AR): settings, backbone priority and budget.

Priority (state 2026-12-05, test-selected): Qwen3-8B first (JA/VI/HI only miss CBS_n), then Mistral-7B
(0/5, KO/JA/HI at 2/3). Llama-3.1-8B is already 5/5 and is only re-checked.
"""
TABLE = "T1"
CULTURES = ["ko", "ja", "vi", "hi", "ar"]
MODELS = ["qwen3_8b", "mistral_7b", "llama3_8b"]
BUDGET_H = 15.0
