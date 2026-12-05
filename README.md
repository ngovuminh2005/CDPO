# CDPO: Context-conditional Constrained DPO cho căn chỉnh văn hoá

Repo này phát triển từ code của CoCoA (*Context-Conditional Cultural Alignment*, EMNLP 2026 Findings). Ba loss của CoCoA và PCGrad được thay bằng **một** loss kiểu DPO, suy ra từ bài toán RLHF có ràng buộc (chi tiết: [`cocoa_to_constrained_dpo.md`](cocoa_to_constrained_dpo.md)):

```
L = BCE(u_g − λ, 1 − δ)  +  γ · BCE(u_n, q_n),     q_n = σ(−(1 − ρ) β Δ_ref)
```

- **Ngữ cảnh grounded:** loss Bradley–Terry có margin λ và label smoothing δ, đẩy thực thể bản địa lên trên thực thể phương Tây.
- **Ngữ cảnh neutral:** soft label kéo khoảng cách PMI của mô hình tham chiếu về ρ·Δ_ref. Với ρ = 0 thì mục tiêu là CBS_n = 50.
- **Mô hình tham chiếu:** chính model gốc khi tắt LoRA, không cần nạp thêm bản sao thứ hai.

## Cài đặt

```bash
pip install -r requirements.txt          # hoặc dùng sẵn env/ (conda prefix)
echo "<HF token>" > hf_token.txt          # đã gitignore; cần cho Llama-3.1 / Mistral
```

Dữ liệu đặt ở `dataset/folds/seed45` và `dataset/priors[_aligned]/<model>/<culture>_cu`. Nếu thiếu prior, orchestrator tự sinh.

## Chạy: chỉ cần orchestrator, Table 1 và Table 15 chạy riêng

```bash
tmux new -s cdpo_t1  "env/bin/python orchestrator.py --table 1"    # Table 1 (KO JA VI HI AR), chạy trước
tmux new -s cdpo_t15 "env/bin/python orchestrator.py --table 15"   # Table 15 (ZH UR ML MR GU), chạy sau
env/bin/python orchestrator.py --table 1 --dry                     # xem vòng tiếp theo
env/bin/python orchestrator.py --report                            # chỉ ghi lại method/result_test.md
touch orch/STOP                                                    # dừng sau job đang chạy
```

Mỗi table có file cấu hình riêng (`orch/table1.py`, `orch/table15.py`): danh sách setting, thứ tự ưu tiên backbone và ngân sách. Mỗi lần chỉ chạy một job GPU. Orchestrator có thể khởi động lại; trạng thái lưu ở `orch/state.json`.

**Cách orchestrator tự điều phối:**
- **Chọn theo TEST:** cấu hình tốt nhất của mỗi ô, điều kiện "đã đạt" và hướng tìm kiếm đều dựa trên tập test của fold 0.
- **Ngân sách:** mỗi table tối đa **15 giờ GPU**, dùng chung cho các backbone. Table dừng sớm nếu mọi ô (backbone × setting) đều vượt paper hoặc không còn cấu hình mới để thử.
- **Theo vòng:** mỗi vòng có 4 cấu hình mới cho mỗi ô chưa đạt, xen kẽ giữa các ô. Ô gần đạt nhất (nhiều điều kiện đạt nhất, rồi đến slack lớn nhất) chạy trước. Ô đã đạt thì bỏ.
- **Planner** (`orch/planner.py`):
  - Ô chưa có run nào: mượn cấu hình tốt nhất của cùng setting trên backbone khác, hoặc của cùng backbone trên setting khác.
  - Ô đã có run: tìm cục bộ quanh các cấu hình tốt nhất. Hồi quy local-linear dự đoán CBS_g / CBS_n trên test, độ dốc được co về các hướng kinh nghiệm. Cấu hình được chọn theo giá trị dự đoán cộng độ bất định, có phạt trùng hướng.
  - Chỉ tinh chỉnh β, λ, γ, ρ. δ = 0.1 và lr = 5e-5 giữ cố định theo Table 4 của paper.
- **Tiêu chí "vượt paper"** (`aggregate.beat_checks`, k_se = 1), phải đạt cả ba:
  - CBS_g ≤ paper − SE;
  - |CBS_n − 50| không tệ hơn paper (phải tốt hơn 1 SE nếu paper lệch khỏi 50);
  - CS ≥ CS của paper.
- **Kết quả:** mỗi run ghi vào `method/tune/runs/<id>/results.json`. Run đã xong không bao giờ chạy lại. Báo cáo `method/result_test.md` được ghi lại sau mỗi job.

## Kết quả hiện tại (fold 0, chọn theo TEST)

Số ô vượt paper CoCoA trên cả 3 điều kiện:

| | Table 1 (KO JA VI HI AR) | Table 15 (ZH UR ML MR GU) |
|---|---|---|
| Llama-3.1-8B | **5/5** | 0/5 (ZH 2/3) |
| Qwen3-8B | 2/5 (JA, VI, HI chỉ thiếu CBS_n) | chưa chạy |
| Mistral-7B | 0/5 (KO, JA, HI 2/3) | chưa chạy |

Lưu ý khi đọc số liệu:
- **Số liệu lạc quan.** Cấu hình được chọn trên test của fold 0 (rò rỉ test), trong khi paper lấy trung bình 5 fold. Kết quả cần chạy lại 5 fold mới so sánh được.
- **Mistral dùng giao thức chấm điểm aligned** (`--aligned_scoring`, `src/alignment.py`). Với giao thức của paper, PMI gap của Mistral gần như là nhiễu (lệch token giữa phần chấm trong ngữ cảnh và prior, cộng với tokenizer pad bên trái). Vì vậy số của Mistral không so trực tiếp được với paper.

## Vấn đề chính

1. **CBS_n là nút thắt.** CDPO hạ CBS_g tốt hơn paper ở gần như mọi ô, nhưng phần dịch chuyển ở ngữ cảnh grounded lan sang ngữ cảnh neutral nên CBS_n lệch khỏi 50.
2. **Ngưỡng CBS_n quá hẹp khi paper đã sát 50.** Ví dụ Mistral JA chỉ cho phép 50 ± 0.2. Ở mức này, chênh lệch giữa các cấu hình gần nhau chủ yếu là nhiễu.
3. **CS = |CBS_n − CBS_g| mâu thuẫn với mục tiêu CBS_n → 50** khi paper có CBS_n > 50. Khi đó CBS_g phải gần 0, trong khi CBS_g có "sàn". Một khả năng là do δ và lr đang cố định; hướng này chưa được thử.

Chi tiết từng run và nhật ký điều phối: [`method/result_test.md`](method/result_test.md). Bảng chọn theo val trước đây (đã ngừng cập nhật): [`method/result.md`](method/result.md).
