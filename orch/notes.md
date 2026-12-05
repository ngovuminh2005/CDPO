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
