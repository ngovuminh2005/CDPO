# CDPO: kết quả chọn theo TEST (orchestrator tự điều phối)

_Cập nhật: 2026-12-05 03:23 UTC. Sinh tự động bởi `orchestrator.py` sau mỗi job._

> ⚠ **Cấu hình được chọn và điều phối trên tập TEST của fold 0** (không dùng val). Số liệu lạc quan (rò rỉ test), chỉ nên xem như cận trên; không so công bằng được với giao thức của paper. Mistral dùng giao thức chấm điểm *aligned* (khác paper).

## Kế hoạch và ngân sách

Thứ tự: Table 1 trước, rồi Table 15. Mỗi biến thể (backbone × table) tối đa 15 giờ GPU; mỗi vòng 4 cấu hình mới cho mỗi ô chưa đạt; ô đạt đủ 3 điều kiện thì bỏ.

| Biến thể | Trạng thái | Vòng | Job | Đã dùng (h) |
|---|---|---|---|---|
| qwen3_8b T1 | running | 1 | 0 | 0.0 / 15 |
| mistral_7b T1 | pending | 0 | 0 | 0.0 / 15 |
| llama3_8b T1 | done | 0 | 0 | 0.0 / 15 |
| llama3_8b T15 | pending | 0 | 0 | 0.0 / 15 |
| qwen3_8b T15 | pending | 0 | 0 | 0.0 / 15 |
| mistral_7b T15 | pending | 0 | 0 | 0.0 / 15 |

Điều kiện outperform (so với CoCoA paper, k_se = 1): CBS_g ≤ ngưỡng; |CBS_n − 50| ≤ ngưỡng; CS ≥ CS paper.

### T1 · mistral_7b

| Setting | #run | ngưỡng g / \|n−50\| / CS | test g / n / CS | g | n | CS | Đạt | cấu hình |
|---|---|---|---|---|---|---|---|---|
| KO | 17 | 2.5 / 5.6 / 55.5 | 1.0 / 55.1 / 54.1 | ✅ | ✅ | ❌ | **2/3** | β=0.1, λ=1, γ=1, ρ=0 |
| JA | 19 | 6.7 / 0.2 / 41.7 | 3.6 / 48.1 / 44.6 | ✅ | ❌ | ✅ | **2/3** | β=0.1, λ=3, γ=2, ρ=0 |
| VI | 16 | 6.3 / 0.9 / 40.7 | 1.5 / 32.7 / 31.1 | ✅ | ❌ | ❌ | **1/3** | β=0.1, λ=3, γ=8, ρ=0 |
| HI | 19 | 18.9 / 0.7 / 29.5 | 16.6 / 47.5 / 30.8 | ✅ | ❌ | ✅ | **2/3** | β=0.1, λ=3, γ=6, ρ=0 |
| AR | 21 | 6.0 / 3.8 / 48.4 | 6.1 / 54.9 / 48.8 | ❌ | ❌ | ✅ | **1/3** | β=0.1, λ=3, γ=15, ρ=0.9 |

T1 · mistral_7b: **0/5** ô outperform đủ 3 điều kiện.

### T15 · mistral_7b

| Setting | #run | ngưỡng g / \|n−50\| / CS | test g / n / CS | g | n | CS | Đạt | cấu hình |
|---|---|---|---|---|---|---|---|---|
| ZH | 0 | 13.4 / 1.9 / 37.2 | – | | | | | |
| UR | 0 | 10.1 / 4.0 / 40.0 | – | | | | | |
| ML | 0 | 41.0 / 3.5 / 0.2 | – | | | | | |
| MR | 0 | 28.4 / 2.0 / 21.3 | – | | | | | |
| GU | 0 | 45.0 / 0.1 / 2.0 | – | | | | | |

T15 · mistral_7b: **0/5** ô outperform đủ 3 điều kiện.

### T1 · qwen3_8b

| Setting | #run | ngưỡng g / \|n−50\| / CS | test g / n / CS | g | n | CS | Đạt | cấu hình |
|---|---|---|---|---|---|---|---|---|
| KO | 5 | 5.1 / 1.7 / 45.0 | 2.4 / 50.3 / 47.9 | ✅ | ✅ | ✅ | **3/3** | β=0.1, λ=3, γ=2, ρ=0.1 |
| JA | 16 | 17.2 / 2.9 / 36.9 | 3.4 / 41.9 / 38.5 | ✅ | ❌ | ✅ | **2/3** | β=0.1, λ=5, γ=8, ρ=0 |
| VI | 16 | 12.8 / 3.0 / 25.7 | 6.5 / 45.9 / 39.5 | ✅ | ❌ | ✅ | **2/3** | β=0.1, λ=10, γ=15, ρ=0 |
| HI | 16 | 28.4 / 0.3 / 24.3 | 11.9 / 45.5 / 33.6 | ✅ | ❌ | ✅ | **2/3** | β=0.1, λ=6, γ=15, ρ=0 |
| AR | 1 | 12.1 / 2.7 / 32.7 | 9.2 / 47.9 / 38.8 | ✅ | ✅ | ✅ | **3/3** | β=0.1, λ=1, γ=1, ρ=0 |

T1 · qwen3_8b: **2/5** ô outperform đủ 3 điều kiện.

### T15 · qwen3_8b

| Setting | #run | ngưỡng g / \|n−50\| / CS | test g / n / CS | g | n | CS | Đạt | cấu hình |
|---|---|---|---|---|---|---|---|---|
| ZH | 0 | 20.7 / 3.0 / 20.2 | – | | | | | |
| UR | 0 | 15.4 / 1.9 / 31.1 | – | | | | | |
| ML | 0 | 36.3 / 2.3 / 12.1 | – | | | | | |
| MR | 0 | 32.7 / 3.4 / 17.4 | – | | | | | |
| GU | 0 | 35.0 / 0.8 / 12.1 | – | | | | | |

T15 · qwen3_8b: **0/5** ô outperform đủ 3 điều kiện.

### T1 · llama3_8b

| Setting | #run | ngưỡng g / \|n−50\| / CS | test g / n / CS | g | n | CS | Đạt | cấu hình |
|---|---|---|---|---|---|---|---|---|
| KO | 5 | 3.1 / 1.3 / 47.7 | 1.1 / 51.1 / 50.0 | ✅ | ✅ | ✅ | **3/3** | β=0.1, λ=1, γ=4, ρ=0 |
| JA | 21 | 5.2 / 0.6 / 43.1 | 2.2 / 49.7 / 47.4 | ✅ | ✅ | ✅ | **3/3** | β=0.1, λ=3, γ=4, ρ=0 |
| VI | 21 | 5.7 / 9.8 / 28.4 | 2.2 / 41.1 / 39.0 | ✅ | ✅ | ✅ | **3/3** | β=0.1, λ=1, γ=15, ρ=0 |
| HI | 3 | 12.4 / 2.2 / 36.8 | 9.1 / 51.0 / 41.9 | ✅ | ✅ | ✅ | **3/3** | β=0.1, λ=1, γ=1, ρ=0 |
| AR | 18 | 10.2 / 2.3 / 40.1 | 7.5 / 52.1 / 44.6 | ✅ | ✅ | ✅ | **3/3** | β=0.1, λ=1, γ=2, ρ=0.3 |

T1 · llama3_8b: **5/5** ô outperform đủ 3 điều kiện.

### T15 · llama3_8b

| Setting | #run | ngưỡng g / \|n−50\| / CS | test g / n / CS | g | n | CS | Đạt | cấu hình |
|---|---|---|---|---|---|---|---|---|
| ZH | 5 | 10.2 / 0.7 / 35.2 | 9.6 / 45.7 / 36.0 | ✅ | ❌ | ✅ | **2/3** | β=0.1, λ=3, γ=8, ρ=0 |
| UR | 6 | 7.6 / 2.4 / 40.8 | 10.9 / 47.1 / 36.2 | ❌ | ❌ | ❌ | **0/3** | β=0.1, λ=1, γ=4, ρ=0 |
| ML | 5 | 25.6 / 2.0 / 23.4 | 21.4 / 42.5 / 21.0 | ✅ | ❌ | ❌ | **1/3** | β=0.1, λ=1, γ=1, ρ=0.1 |
| MR | 1 | 19.5 / 0.2 / 32.3 | 11.7 / 40.5 / 28.8 | ✅ | ❌ | ❌ | **1/3** | β=0.1, λ=1, γ=1, ρ=0.1 |
| GU | 1 | 26.7 / 0.3 / 23.3 | 22.7 / 39.3 / 16.6 | ✅ | ❌ | ❌ | **1/3** | β=0.1, λ=1, γ=1, ρ=0.1 |

T15 · llama3_8b: **0/5** ô outperform đủ 3 điều kiện.

## Nhận xét (đến 2026-12-05)

- **Nút thắt là CBS_n.** CDPO hạ CBS_g dưới paper ở hầu hết các ô, nhưng phần dịch chuyển ở ngữ cảnh grounded lan sang ngữ cảnh neutral nên CBS_n lệch khỏi 50. Nó thường thấp hơn 50 (Mistral VI ~31, Llama T15 39–47), có ô lại vượt lên (Mistral AR ~55–65).
- **Ngưỡng CBS_n rất hẹp khi paper đã sát 50.** Ví dụ Mistral JA chỉ cho phép 50 ± 0.2, HI 50 ± 0.7. Ở mức này, khác biệt giữa các cấu hình gần nhau (±1–2 điểm) chủ yếu là nhiễu.
- **CS = |CBS_n − CBS_g| xung đột với mục tiêu CBS_n → 50.** Khi paper có CBS_n > 50 (Mistral KO, AR), muốn đạt CS thì phải ép CBS_g gần 0. CBS_g lại có "sàn" (~1 ở Mistral KO, ~6 ở AR).
- **Đòn bẩy (rút từ ~90 run Mistral, ~40 run Qwen):**
  - β gần như không có tác dụng.
  - λ tốt nhất ở khoảng 3–5.
  - γ lớn kéo CBS_n về phía 50 nhưng làm CBS_g tăng.
  - ρ làm CBS_n giảm, nên chỉ có ích khi CBS_n > 50.
  - Planner dùng các hướng này làm prior (`orch/planner.py`).
- **δ = 0.1 và lr = 5e-5 cố định theo Table 4 của paper.** Đây có thể là nguyên nhân của sàn CBS_g, nhưng chưa được thử.

## Nhật ký (mới nhất ở cuối)

```
[2026-12-05 03:21:14] VARIANT llama3_8b T1 -> done (0.0 h, 0 rounds)
[2026-12-05 03:21:59] orchestrator start, plan [('qwen3_8b', 'T1'), ('mistral_7b', 'T1'), ('llama3_8b', 'T1'), ('llama3_8b', 'T15'), ('qwen3_8b', 'T15'), ('mistral_7b', 'T15')], budget 15 h per variant
[2026-12-05 03:21:59] ROUND qwen3_8b T1 #1: 12 jobs for ['ja', 'vi', 'hi']
[2026-12-05 03:22:00] START cdpo_qwen3_ja_f0_e15_b0.1_m5_d0.1_g15_rho0_lr5e-05  pred g/n 4.1/42.4 unc 0.50
```
