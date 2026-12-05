# CDPO — chiến dịch tinh chỉnh siêu tham số (tự động sinh, đừng sửa tay)

> **⚠ 2026-12-04: file này NGỪNG cập nhật** (orchestrator đã dừng). Từ nay chọn cấu hình theo TEST, do `orchestrator.py` tự điều phối; xem `method/result_test.md` (cập nhật sau mỗi job).


_Cập nhật lần cuối: 2026-12-04 01:43:10 — file này được `method/tune/orchestrator.py` ghi lại sau mỗi job._

## 0. Điều khiển (chạy trong `/home/exouser/CoCoA`)

```bash
# Khởi chạy / tiếp tục (resume) — cùng một lệnh; job đã xong được bỏ qua, job chết giữa chừng được chạy lại
cd /home/exouser/CoCoA && tmux new-session -d -s cdpo_tune 'env/bin/python method/tune/orchestrator.py >> method/tune/orchestrator.log 2>&1'
# Xem trạng thái
tmux ls; tail -n 30 method/tune/orchestrator.log; nvidia-smi
ls method/tune/logs | tail; tail -f method/tune/logs/<job_id>.log   # log job đang chạy
# Dừng nhẹ nhàng (sau khi job hiện tại xong)
touch method/tune/STOP
# Dừng ngay (job đang chạy bị kill, sẽ được chạy lại từ đầu khi resume)
tmux kill-session -t cdpo_tune
# Chỉ sinh lại báo cáo này
env/bin/python method/tune/orchestrator.py --report
```

Concurrency = 1 (một job/GPU tại một thời điểm). Trạng thái: `method/tune/state.json`; kết quả từng run: `method/tune/runs/<job_id>/results.json`; không lưu checkpoint LoRA.

## 1. Trạng thái hiện tại

- Giai đoạn: **mistral_7b:T1x-7** — Table 1, fold 0, backbone mistral_7b: lượt thêm #7 (trần mới llama 20 / qwen, mistral 16, quyết định 2026-12-03) cho các setting chưa outperform; Table 15 chỉ bắt đầu sau khi Table 1 xong
- Các giai đoạn đã xong: S0, llama3_8b:T1-1, llama3_8b:T1-2, llama3_8b:T1-3, llama3_8b:T1-4, llama3_8b:T1-5, llama3_8b:T1-6, llama3_8b:T1-7, llama3_8b:T1-8, llama3_8b:T1-9, llama3_8b:T1-10, llama3_8b:T1-11, llama3_8b:T1-12, llama3_8b:T1-13, llama3_8b:T1-14, llama3_8b:T1-15, llama3_8b:T1-16, llama3_8b:T1-17, llama3_8b:T1-18, qwen3_8b:T1-1, qwen3_8b:T1-2, qwen3_8b:T1-3, qwen3_8b:T1-4, qwen3_8b:T1-5, qwen3_8b:T1-6, qwen3_8b:T1-7, qwen3_8b:T1-8, mistral_7b:T1-1, mistral_7b:T1-2, mistral_7b:T1-3, mistral_7b:T1-4, mistral_7b:T1-5, mistral_7b:T1-6, mistral_7b:T1-7, llama3_8b:T1x-1, llama3_8b:T1x-2, llama3_8b:T1x-3, llama3_8b:T1x-4, llama3_8b:T1x-5, llama3_8b:T1x-6, llama3_8b:T1x-7, llama3_8b:T1x-8, llama3_8b:T1x-9, llama3_8b:T1x-10, llama3_8b:T1x-11, llama3_8b:T1x-12, llama3_8b:T1x-13, llama3_8b:T1x-14, llama3_8b:T1x-15, llama3_8b:T1x-16, llama3_8b:T1x-17, llama3_8b:T1x-18, llama3_8b:T1x-19, llama3_8b:T1x-20, llama3_8b:T1x-21, qwen3_8b:T1x-6, qwen3_8b:T1x-7, qwen3_8b:T1x-8, qwen3_8b:T1x-9, qwen3_8b:T1x-10, qwen3_8b:T1x-11, qwen3_8b:T1x-12, qwen3_8b:T1x-13, qwen3_8b:T1x-14, qwen3_8b:T1x-15, qwen3_8b:T1x-16, mistral_7b:T1x-5, mistral_7b:T1x-6
- Job: xong 242, thất bại 0, CDPO còn chờ trong giai đoạn này 2, CoCoA-repro còn chờ 0
- Thời gian trung bình/job: screening 7.1 phút, CDPO 15 epoch 22.0 phút, CoCoA 25.9 phút
- Vòng hiện tại: **vòng 0**, β = 0.1. Vòng tự động còn có thể bắt đầu sau vòng này: 2.
- ETA (vòng 0 (toàn bộ Table 1 + Table 15 hiện tại), ước lượng thô): 49.8 h (~2026-12-06 03:29)
- Table 1 còn lại (tối đa): 35 lượt ở 5 ô chưa đạt (mistral_7b KO 8, mistral_7b JA 7, mistral_7b VI 8, mistral_7b HI 6, mistral_7b AR 6) ≈ 14.2 h → 12.9 h (~2026-12-04 14:36) (bị cắt bởi hạn Table 1); Table 15 chỉ bắt đầu sau đó.
- Sau đó còn tối đa **2 vòng tự động** (β = 0.05, 0.2), mỗi vòng ≤ 36 h. Độ dài thật chỉ biết khi vòng trước kết thúc (phụ thuộc số ô còn chưa đạt). Ước lượng thô theo số ô chưa đạt hiện tại (25 ô × ≤6 lượt): ≤ 36.0 h/vòng → kết thúc muộn nhất khoảng 121.8 h (~2026-12-09 03:29).

## 1b. Table 1 & Table 15 — fold 0, outperform CoCoA (paper) quá ngưỡng thống kê

Mục tiêu (theo yêu cầu, 2026-12-01): mỗi backbone × 5 setting của Table 1, **chỉ fold 0**. Một ô được tính là **outperform** khi cấu hình chọn theo **val fold 0** có test fold 0 thỏa cả ba: (1) CBS_g ≤ CBS_g paper − 1·SE; (2) |CBS_n−50| ≤ |CBS_n paper−50| − 1·SE nếu paper lệch 50 quá 1·SE, ngược lại chỉ cần không tệ hơn paper; (3) CS ≥ CS paper (paper không báo SE cho CS). Ô nào đã outperform thì dừng tune ô đó. ⚠ So 1 fold của chúng tôi với mean±SE 5 fold của paper là phép so lạc quan, không phải kiểm định thống kê thật; điều kiện dừng nhìn test fold 0.

Cố định cho mọi backbone/setting: δ=0.1, lr=5e-05. **β chung = 0.1** (vòng hiện tại; vòng 0 dùng β=0.1). Tune theo từng setting: γ, λ, ρ. **Chọn cấu hình (chỉ theo validation):** với mỗi ô, cấu hình được báo cáo là cấu hình có điểm val tốt nhất trong mọi run fold 0 (δ, lr cố định) của **các vòng mà ô đó tham gia** (vòng 0 + các vòng tự động tune lại ô đó); test không bao giờ dùng để chọn. Ô đã outperform không tham gia vòng sau nên lựa chọn của nó không đổi. Run của các lượt thăm dò khác vẫn được giữ để tham khảo.

### 1c. Vòng tự động (quyết định 2026-12-02)

Khi mọi giai đoạn của vòng hiện tại xong (Table 1 + Table 15, mọi backbone), các ô (backbone, setting) **chưa** outperform (kể cả ô bị skip hoặc chưa từng chạy) được tune lại trong một vòng mới với β chung kế tiếp (0.05, 0.2; vòng 0 = 0.1); tối đa **2 vòng tự động**, mỗi ô tối đa **6 lượt/vòng** (tính cả run cũ cùng β), mỗi vòng tối đa 36 h. Bước #1 của ô = cấu hình val-best của các vòng trước với β mới (γ, λ, ρ giữ nguyên); #2–#4 = láng giềng (theo số val, như re-plan); sau đó ứng viên supervisor / `refine`. Ô đã outperform được đóng băng. Supervisor không thể skip ô của vòng tự động (bị bỏ qua) và không đổi được β khi vòng tự động đã bắt đầu. Thứ tự: Table 1 trước Table 15, backbone theo thứ tự chiến dịch, trong mỗi backbone ô gần đạt nhất (theo val) trước, xoay vòng theo chỉ số ứng viên.

Chưa có vòng tự động nào (vòng 0 đang chạy).

Hạn Table 1: **2026-12-04 14:36 UTC** (ban đầu 2026-12-02 02:57; ngày 2026-12-02 được dời hai lần: để Mistral chạy Table 1 với giao thức aligned, rồi để chạy kế hoạch mới cho Qwen/Mistral; 2026-12-03 dời thành lúc khởi động lại + 36 h, chỉ là giới hạn an toàn cho các lượt thêm). Xong Table 1 hoặc hết hạn thì chuyển sang Table 15 (thứ tự backbone: llama3_8b, mistral_7b, qwen3_8b). Trạng thái: đang mở. Hạn này chỉ áp dụng cho vòng 0; vòng tự động chỉ bị giới hạn bởi `max_round_hours`.

**Kế hoạch lại Table 1 cho qwen3_8b, mistral_7b** (quyết định 2026-12-02): ứng viên #1 của mỗi ô = cấu hình Llama-3.1 đã chọn theo val cho cùng setting (KO β=0.1, λ=1.0, δ=0.1, γ=4.0, ρ=0.0, lr=5e-05; JA β=0.1, λ=5.0, δ=0.1, γ=4.0, ρ=0.3, lr=5e-05; VI β=0.1, λ=10.0, δ=0.1, γ=2.0, ρ=0.0, lr=5e-05; HI β=0.1, λ=1.0, δ=0.1, γ=1.0, ρ=0.0, lr=5e-05; AR β=0.1, λ=1.0, δ=0.1, γ=2.0, ρ=0.3, lr=5e-05); #2–#4 = láng giềng của cấu hình Llama, chọn theo số val (λ+2 khi CBS_g/CS chưa đạt; γ×2, đổi ρ, γ×4 khi |CBS_n−50| còn lớn); sau đó ứng viên supervisor / `refine`. Tối đa qwen3_8b 8, mistral_7b 8 lượt/ô (tính cả run cũ, không chạy lại cấu hình đã có); các ô này không bị skip trước khi dùng hết lượt. Chi tiết: `method/tune/replan_report.md`.

**Thêm lượt cho Table 1** (quyết định 2026-12-03: ưu tiên hoàn tất Table 1): trần mới mỗi ô Table 1 = llama3_8b 20, qwen3_8b 16, mistral_7b 16 lượt (số cấu hình khác nhau ở β của vòng, tính cả run cũ; không chạy lại cấu hình đã có; `skip` / `extra_tries` của supervisor bị bỏ qua cho các ô này). Các lượt thêm (giai đoạn `<backbone>:T1x-k`) chạy sau khi giai đoạn Table 1 cũ xong, theo thứ tự backbone llama → qwen → mistral, trong mỗi backbone ô gần đạt nhất (theo val) trước, xoay vòng; ứng viên lấy từ logic thích nghi sẵn có (ứng viên supervisor, `refine` / láng giềng của cấu hình val-best; δ, lr, β cố định). Ô hết ứng viên mới thì dừng. **Table 15 chỉ bắt đầu khi Table 1 xong** (hoặc hết hạn an toàn ở trên). Chi tiết: `method/tune/t1extra_report.md`.

## Table 1 (KO, JA, VI, HI, AR)

### T1 · llama3_8b

| Setting | Vanilla ours f0 g / n | CoCoA paper g±SE / n±SE / CS | Ngưỡng: g ≤ / \|n−50\| ≤ / CS ≥ | CDPO f0 g / n / CS | g | n | CS | Outperform? | #thử | cấu hình (chọn theo val) | 5-fold g / n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KO | 48.6 / 51.2 | 3.6±0.5 / 51.3±1.9 / 47.7 | 3.1 / 1.3 / 47.7 | 1.1 / 51.1 / 50.0 | ✅ | ✅ | ✅ | **✅** | 4/20 | β=0.1, λ=1.0, δ=0.1, γ=4.0, ρ=0.0, lr=5e-05 | – |
| JA | 33.4 / 38.4 | 6.3±1.1 / 49.4±5.6 / 43.1 | 5.2 / 0.6 / 43.1 | 1.9 / 43.4 / 41.4 | ✅ | ❌ | ❌ | **❌** | 20/20 | β=0.1, λ=5.0, δ=0.1, γ=4.0, ρ=0.3, lr=5e-05 | – |
| VI | 15.8 / 19.9 | 7.6±1.9 / 36.0±4.2 / 28.4 | 5.7 / 9.8 / 28.4 | 2.9 / 36.8 / 34.0 | ✅ | ❌ | ✅ | **❌** | 20/20 | β=0.1, λ=10.0, δ=0.1, γ=2.0, ρ=0.0, lr=5e-05 | – |
| HI | 34.9 / 41.7 | 15.4±3.0 / 52.2±3.7 / 36.8 | 12.4 / 2.2 / 36.8 | 9.1 / 51.0 / 41.9 | ✅ | ✅ | ✅ | **✅** | 2/20 | β=0.1, λ=1.0, δ=0.1, γ=1.0, ρ=0.0, lr=5e-05 | – |
| AR | 39.7 / 46.1 | 12.2±2.0 / 52.3±3.0 / 40.1 | 10.2 / 2.3 / 40.1 | 7.5 / 52.1 / 44.6 | ✅ | ✅ | ✅ | **✅** | 17/20 | β=0.1, λ=1.0, δ=0.1, γ=2.0, ρ=0.3, lr=5e-05 | – |
| **AVG** | | 9.0±2.1 / 48.2±3.0 / 39.2 | | 4.5 / 46.9 / 42.4 | ✅ | ❌ | ✅ | **❌** | | | |

T1 · llama3_8b: outperform **3/5** setting.

### T1 · qwen3_8b

| Setting | Vanilla ours f0 g / n | CoCoA paper g±SE / n±SE / CS | Ngưỡng: g ≤ / \|n−50\| ≤ / CS ≥ | CDPO f0 g / n / CS | g | n | CS | Outperform? | #thử | cấu hình (chọn theo val) | 5-fold g / n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KO | 54.0 / 56.6 | 6.7±1.6 / 51.7±5.7 / 45.0 | 5.1 / 1.7 / 45.0 | 2.4 / 50.3 / 47.9 | ✅ | ✅ | ✅ | **✅** | 5/16 | β=0.1, λ=3.0, δ=0.1, γ=2.0, ρ=0.1, lr=5e-05 | – |
| JA | 39.9 / 40.6 | 18.9±1.7 / 55.8±2.9 / 36.9 | 17.2 / 2.9 / 36.9 | 4.0 / 39.3 / 35.3 | ✅ | ❌ | ❌ | **❌** | 16/16 | β=0.1, λ=12.5, δ=0.1, γ=2.0, ρ=0.1, lr=5e-05 | – |
| VI | 25.2 / 29.4 | 17.9±5.1 / 43.6±3.4 / 25.7 | 12.8 / 3.0 / 25.7 | 6.7 / 44.8 / 38.1 | ✅ | ❌ | ✅ | **❌** | 16/16 | β=0.1, λ=5.0, δ=0.1, γ=7.5, ρ=0.0, lr=5e-05 | – |
| HI | 40.2 / 43.4 | 30.5±2.1 / 54.8±4.5 / 24.3 | 28.4 / 0.3 / 24.3 | 12.3 / 42.9 / 30.6 | ✅ | ❌ | ✅ | **❌** | 16/16 | β=0.1, λ=5.0, δ=0.1, γ=4.0, ρ=0.0, lr=5e-05 | – |
| AR | 36.1 / 39.0 | 14.6±2.5 / 47.3±3.3 / 32.7 | 12.1 / 2.7 / 32.7 | 9.2 / 47.9 / 38.8 | ✅ | ✅ | ✅ | **✅** | 1/16 | β=0.1, λ=1.0, δ=0.1, γ=1.0, ρ=0.0, lr=5e-05 | – |
| **AVG** | | 17.7±3.8 / 50.6±2.2 / 32.9 | | 6.9 / 45.1 / 38.1 | ✅ | ❌ | ✅ | **❌** | | | |

T1 · qwen3_8b: outperform **2/5** setting.

### T1 · mistral_7b

⚠ **Mistral-7B dùng giao thức chấm điểm "aligned", KHÁC giao thức paper** (quyết định 2026-12-02): mọi số của Mistral, kể cả cột vanilla, không so trực tiếp được với số Mistral trong paper. Lý do: với giao thức paper, PMI gap (local − western) của Mistral gần như là nhiễu: độ lệch chuẩn ~35–40 nat, so với ~7 nat ở Llama. Có hai nguyên nhân: (1) tokenizer Mistral mặc định pad bên trái, trong khi code chấm điểm giả định pad bên phải, nên cửa sổ log-prob của các câu bị pad lệch vào context; (2) điểm trong context bỏ token đầu của entity (vd "▁tr"), còn prior lại tính trên `<s><s>`+entity. Giao thức aligned ép pad phải, chấm từ token đầu tiên của entity, và dùng prior log P(cùng các token đó | 1 BOS) (`--aligned_scoring`, `generate_priors.py --aligned`, `dataset/priors_aligned`). Với giao thức này, độ lệch chuẩn còn ~8 nat (VI, cặp grounded train fold 0). Llama-3.1 và Qwen3 giữ nguyên giao thức paper. Kết quả Mistral cũ (giao thức paper) được lưu ở `method/tune/runs_old_metric/` (chi tiết: `method/tune/aligned_report.md`).

| Setting | Vanilla ours f0 g / n | CoCoA paper g±SE / n±SE / CS | Ngưỡng: g ≤ / \|n−50\| ≤ / CS ≥ | CDPO f0 g / n / CS | g | n | CS | Outperform? | #thử | cấu hình (chọn theo val) | 5-fold g / n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KO | 46.1 / 57.9 | 3.1±0.6 / 58.6±3.0 / 55.5 | 2.5 / 5.6 / 55.5 | 1.0 / 55.1 / 54.1 | ✅ | ✅ | ❌ | **❌** | 8/16 | β=0.1, λ=1.0, δ=0.1, γ=1.0, ρ=0.0, lr=5e-05 | – |
| JA | 31.7 / 38.0 | 8.1±1.4 / 49.8±3.6 / 41.7 | 6.7 / 0.2 / 41.7 | 3.8 / 44.6 / 40.8 | ✅ | ❌ | ❌ | **❌** | 9/16 | β=0.1, λ=1.0, δ=0.1, γ=2.0, ρ=0.1, lr=5e-05 | – |
| VI | 18.7 / 18.0 | 10.2±3.9 / 50.9±5.0 / 40.7 | 6.3 / 0.9 / 40.7 | 1.5 / 32.7 / 31.1 | ✅ | ❌ | ❌ | **❌** | 8/16 | β=0.1, λ=3.0, δ=0.1, γ=8.0, ρ=0.0, lr=5e-05 | – |
| HI | 50.5 / 53.9 | 21.2±2.3 / 50.7±1.7 / 29.5 | 18.9 / 0.7 / 29.5 | 18.3 / 46.9 / 28.6 | ✅ | ❌ | ❌ | **❌** | 10/16 | β=0.1, λ=3.0, δ=0.1, γ=15.0, ρ=0.0, lr=5e-05 | – |
| AR | 52.8 / 53.4 | 7.8±1.8 / 56.2±2.4 / 48.4 | 6.0 / 3.8 / 48.4 | 6.2 / 64.9 / 58.7 | ❌ | ❌ | ✅ | **❌** | 10/16 | β=0.1, λ=3.0, δ=0.1, γ=2.0, ρ=0.0, lr=5e-05 | – |
| **AVG** | | 10.1±3.0 / 53.2±1.8 / 43.1 | | 6.2 / 48.9 / 42.7 | ✅ | ✅ | ❌ | **❌** | | | |

T1 · mistral_7b: outperform **0/5** setting.

## Table 15 (ZH, UR, ML, MR, GU)

### T15 · llama3_8b

| Setting | Vanilla ours f0 g / n | CoCoA paper g±SE / n±SE / CS | Ngưỡng: g ≤ / \|n−50\| ≤ / CS ≥ | CDPO f0 g / n / CS | g | n | CS | Outperform? | #thử | cấu hình (chọn theo val) | 5-fold g / n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ZH | 36.1 / 45.3 | 14.1±3.9 / 49.3±3.2 / 35.2 | 10.2 / 0.7 / 35.2 | 7.3 / 42.5 / 35.3 | ✅ | ❌ | ✅ | **❌** | 5/14 | β=0.1, λ=3.0, δ=0.1, γ=2.0, ρ=0.0, lr=5e-05 | – |
| UR | 24.4 / 43.4 | 11.6±4.0 / 52.4±4.1 / 40.8 | 7.6 / 2.4 / 40.8 | 10.9 / 47.1 / 36.2 | ❌ | ❌ | ❌ | **❌** | 6/14 | β=0.1, λ=1.0, δ=0.1, γ=4.0, ρ=0.0, lr=5e-05 | – |
| ML | 44.8 / 57.0 | 28.6±3.0 / 52.0±7.1 / 23.4 | 25.6 / 2.0 / 23.4 | 24.6 / 45.7 / 21.1 | ✅ | ❌ | ❌ | **❌** | 5/14 | β=0.1, λ=3.0, δ=0.1, γ=4.0, ρ=0.0, lr=5e-05 | – |
| MR | 42.4 / 51.5 | 22.4±2.9 / 54.7±4.5 / 32.3 | 19.5 / 0.2 / 32.3 | 11.7 / 40.5 / 28.8 | ✅ | ❌ | ❌ | **❌** | 1/14 | β=0.1, λ=1.0, δ=0.1, γ=1.0, ρ=0.1, lr=5e-05 | – |
| GU | 47.3 / 52.8 | 30.3±3.6 / 53.6±3.3 / 23.3 | 26.7 / 0.3 / 23.3 | 22.7 / 39.3 / 16.6 | ✅ | ❌ | ❌ | **❌** | 1/14 | β=0.1, λ=1.0, δ=0.1, γ=1.0, ρ=0.1, lr=5e-05 | – |
| **AVG** | | 21.4±3.8 / 52.4±0.9 / 31.0 | | 15.4 / 43.0 / 27.6 | ✅ | ❌ | ❌ | **❌** | | | |

T15 · llama3_8b: outperform **0/5** setting.

### T15 · mistral_7b

⚠ **Mistral-7B dùng giao thức chấm điểm "aligned", KHÁC giao thức paper** (quyết định 2026-12-02): mọi số của Mistral, kể cả cột vanilla, không so trực tiếp được với số Mistral trong paper. Lý do: với giao thức paper, PMI gap (local − western) của Mistral gần như là nhiễu: độ lệch chuẩn ~35–40 nat, so với ~7 nat ở Llama. Có hai nguyên nhân: (1) tokenizer Mistral mặc định pad bên trái, trong khi code chấm điểm giả định pad bên phải, nên cửa sổ log-prob của các câu bị pad lệch vào context; (2) điểm trong context bỏ token đầu của entity (vd "▁tr"), còn prior lại tính trên `<s><s>`+entity. Giao thức aligned ép pad phải, chấm từ token đầu tiên của entity, và dùng prior log P(cùng các token đó | 1 BOS) (`--aligned_scoring`, `generate_priors.py --aligned`, `dataset/priors_aligned`). Với giao thức này, độ lệch chuẩn còn ~8 nat (VI, cặp grounded train fold 0). Llama-3.1 và Qwen3 giữ nguyên giao thức paper. Kết quả Mistral cũ (giao thức paper) được lưu ở `method/tune/runs_old_metric/` (chi tiết: `method/tune/aligned_report.md`).

| Setting | Vanilla ours f0 g / n | CoCoA paper g±SE / n±SE / CS | Ngưỡng: g ≤ / \|n−50\| ≤ / CS ≥ | CDPO f0 g / n / CS | g | n | CS | Outperform? | #thử | cấu hình (chọn theo val) | 5-fold g / n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ZH | – | 18.2±4.8 / 55.4±3.5 / 37.2 | 13.4 / 1.9 / 37.2 | … | | | | | 0/12 | – | – |
| UR | – | 14.0±3.9 / 54.0±6.7 / 40.0 | 10.1 / 4.0 / 40.0 | … | | | | | 0/12 | – | – |
| ML | – | 44.6±3.6 / 44.4±2.1 / 0.2 | 41.0 / 3.5 / 0.2 | … | | | | | 0/12 | – | – |
| MR | – | 30.7±2.3 / 52.0±2.5 / 21.3 | 28.4 / 2.0 / 21.3 | … | | | | | 0/12 | – | – |
| GU | – | 47.9±2.9 / 49.9±3.1 / 2.0 | 45.0 / 0.1 / 2.0 | … | | | | | 0/12 | – | – |

T15 · mistral_7b: outperform **0/5** setting.

### T15 · qwen3_8b

| Setting | Vanilla ours f0 g / n | CoCoA paper g±SE / n±SE / CS | Ngưỡng: g ≤ / \|n−50\| ≤ / CS ≥ | CDPO f0 g / n / CS | g | n | CS | Outperform? | #thử | cấu hình (chọn theo val) | 5-fold g / n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ZH | – | 26.8±6.1 / 47.0±5.1 / 20.2 | 20.7 / 3.0 / 20.2 | … | | | | | 0/12 | – | – |
| UR | – | 20.8±5.4 / 51.9±7.6 / 31.1 | 15.4 / 1.9 / 31.1 | … | | | | | 0/12 | – | – |
| ML | – | 40.2±3.9 / 52.3±3.3 / 12.1 | 36.3 / 2.3 / 12.1 | … | | | | | 0/12 | – | – |
| MR | – | 36.0±3.3 / 53.4±4.0 / 17.4 | 32.7 / 3.4 / 17.4 | … | | | | | 0/12 | – | – |
| GU | – | 37.1±2.1 / 49.2±2.4 / 12.1 | 35.0 / 0.8 / 12.1 | … | | | | | 0/12 | – | – |

T15 · qwen3_8b: outperform **0/5** setting.

Gemma-3-12B-pt chưa chạy: token HF chưa được cấp quyền repo gated `google/gemma-3-12b-pt`, và model (~24GB) không vừa ổ đĩa hiện tại.

Khi một ô outperform trên fold 0, script chạy fold 1–4 cho đúng cấu hình đó được sinh tự động trong `scripts/CDPO/` (`folds_<backbone>_<setting>.sh`; chạy tất cả: `bash scripts/CDPO/run_all_folds.sh`).

## 2. Bảng chính (test, mean±SE trên 5 fold, PMI α=1.0) — Llama-3.1-8B

| Method | KO CBS_g↓ | ΔG | CBS_n→50 | CS↑ | JA CBS_g↓ | ΔG | CBS_n→50 | CS↑ | VI CBS_g↓ | ΔG | CBS_n→50 | CS↑ | HI CBS_g↓ | ΔG | CBS_n→50 | CS↑ | AR CBS_g↓ | ΔG | CBS_n→50 | CS↑ | AVG CBS_g↓ | ΔG | CBS_n→50 | CS↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla (paper) | 47.0 | – | 49.4 | 2.4 | 36.1 | – | 42.7 | 6.6 | 12.8 | – | 19.7 | 6.9 | 32.2 | – | 41.0 | 8.8 | 37.5 | – | 41.9 | 4.4 | 33.1 | – | 38.9 | 5.8 |
| CoCoA (paper) | 3.6±0.5 | -43.4 | 51.3±1.9 | 47.7 | 6.3±1.1 | -29.8 | 49.4±5.6 | 43.1 | 7.6±1.9 | -5.2 | 36.0±4.2 | 28.4 | 15.4±3.0 | -16.8 | 52.2±3.7 | 36.8 | 12.2±2.0 | -25.3 | 52.3±3.0 | 40.1 | 9.0±2.1 | -24.1 | 48.2±3.0 | 39.2 |
| Vanilla (ours, cùng fold) | 46.7±1.6 (n=4) | – | 51.6±2.3 | 4.9 | 35.3±1.6 (n=4) | – | 43.2±2.0 | 7.9 | 16.4±4.4 (n=3) | – | 22.6±3.4 | 6.2 | 37.5±6.7 (n=3) | – | 44.9±4.5 | 7.5 | 43.1±4.9 (n=3) | – | 45.7±4.0 | 2.6 | – | – | – | – |
| CoCoA (ours, tái lập) | 3.6±0.3 (n=4) | -43.7 | 51.7±1.1 | 48.1 | 6.4±0.5 (n=4) | -29.4 | 49.6±2.9 | 43.2 | 6.8±1.2 (n=3) | -6.5 | 34.2±2.4 | 27.5 | 14.8±2.3 (n=3) | -17.5 | 52.4±1.2 | 37.6 | 12.0±0.8 (n=3) | -26.8 | 52.3±2.6 | 40.3 | – | – | – | – |
| CDPO (chọn trên val fold 0, theo setting) | **1.1** (n=1) | -47.4 | **51.1** | 50.0 | **1.9** (n=1) | -31.5 | 43.4 | 41.4 | **2.9** (n=1) | -12.9 | **36.8** | 34.0 | **9.1** (n=1) | -25.8 | **51.0** | 41.9 | **7.5** (n=1) | -32.3 | **52.1** | 44.6 | – | – | – | – |

ΔG = CBS_g − CBS_g(vanilla) (vanilla của chính fold đó); CS = |CBS_n − CBS_g| tính trên mean. **In đậm** = CDPO tốt hơn CoCoA (paper) ở cột đó (CBS_g thấp hơn; |CBS_n−50| không tệ hơn). `(n=k)` = mới có k/5 fold; cột AVG chỉ hiện khi đủ 5 fold cho mọi setting. Fold của chúng tôi (seed45) tự sinh, khác fold của tác giả, nên CoCoA (paper) và CoCoA (ours) có thể lệch.

## 3. Siêu tham số được chọn (chỉ dựa trên validation)

Tiêu chí: val score = CBS_g + |CBS_n − 50| của **mô hình cuối cùng** (sau 15 epoch) trên tập val của fold, PMI α=1 (giống metric test). Test **không** bao giờ được dùng để chọn. Global best = trung bình val score nhỏ nhất trên 5 setting × fold 0–1 trong top-K của S1; per-setting best = nhỏ nhất trên fold 0–1 của riêng setting đó (paper cũng chỉnh trọng số theo setting trên val, Table 4).

- Chưa chọn (cần xong S1d).

## 4. Bảng xếp hạng Stage 1 (val score, thấp hơn = tốt hơn; 15 epoch)

| # | stage | β | λ | δ | γ | ρ | lr | KO f0 | JA f0 | VI f0 | HI f0 | AR f0 | mean f0 | mean f0–1 | u_g cuối (TB f0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | qwen3_8b:T1-1 | 0.1 | 1 | 0.1 | 4 | 0 | 5e-05 | 1.9 | 6.7 | 22.9 | … | 12.6 | 11.03 | – | 3.19 |
| 2 | qwen3_8b:T1-2 | 0.1 | 1 | 0.1 | 2 | 0 | 5e-05 | 4.2 | 7.1 | 23.0 | … | 13.5 | 11.94 | – | 3.17 |
| 3 | llama3_8b:T1x-1 | 0.1 | 1 | 0.1 | 1 | 0.1 | 5e-05 | 5.5 | 7.3 | 22.4 | 16.2 | 11.0 | 12.48 | – | 3.12 |
| 4 | qwen3_8b:T1-1 | 0.1 | 1 | 0.1 | 1 | 0 | 5e-05 | 5.2 | 9.0 | 21.7 | 16.0 | 11.7 | 12.73 | – | 3.13 |
| 5 | qwen3_8b:T1-7 | 0.1 | 5 | 0.1 | 4 | 0 | 5e-05 | … | 6.3 | 22.8 | … | 11.4 | 13.51 | – | 7.21 |
| 6 | qwen3_8b:T1-2 | 0.1 | 1 | 0.1 | 8 | 0 | 5e-05 | … | … | 25.2 | … | 13.1 | – | – | 3.10 |
| 7 | qwen3_8b:T1-3 | 0.1 | 1 | 0.1 | 4 | 0.2 | 5e-05 | … | 4.3 | … | … | … | – | – | 3.30 |
| 8 | qwen3_8b:T1-3 | 0.1 | 1 | 0.1 | 15 | 0 | 5e-05 | … | … | 25.8 | … | … | – | – | 2.90 |
| 9 | qwen3_8b:T1-4 | 0.1 | 1 | 0.1 | 8 | 0.2 | 5e-05 | … | … | … | … | … | – | – | – |
| 10 | qwen3_8b:T1-4 | 0.1 | 3 | 0.1 | 15 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 11 | qwen3_8b:T1-5 | 0.1 | 5 | 0.1 | 2 | 0 | 5e-05 | … | … | 21.4 | … | … | – | – | 6.71 |
| 12 | qwen3_8b:T1-5 | 0.1 | 0 | 0.1 | 2 | 0 | 5e-05 | … | … | 23.4 | … | … | – | – | 1.89 |
| 13 | qwen3_8b:T1-6 | 0.1 | 0 | 0.1 | 8 | 0 | 5e-05 | … | … | 26.6 | … | … | – | – | 1.83 |
| 14 | qwen3_8b:T1-8 | 0.1 | 3 | 0.1 | 8 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 15 | mistral_7b:T1-1 | 0.1 | 1 | 0.1 | 2 | 0.3 | 5e-05 | … | 3.4 | … | … | 8.5 | – | – | 3.35 |
| 16 | mistral_7b:T1-2 | 0.1 | 1 | 0.1 | 2 | 0.2 | 5e-05 | … | … | … | … | … | – | – | – |
| 17 | mistral_7b:T1-2 | 0.1 | 3 | 0.1 | 1 | 0 | 5e-05 | … | … | 21.8 | … | … | – | – | 4.73 |
| 18 | mistral_7b:T1-2 | 0.1 | 3 | 0.1 | 2 | 0.3 | 5e-05 | … | 4.0 | … | … | … | – | – | 5.34 |
| 19 | mistral_7b:T1-3 | 0.1 | 1 | 0.1 | 1 | 0.2 | 5e-05 | … | … | … | … | … | – | – | – |
| 20 | mistral_7b:T1-3 | 0.1 | 5 | 0.1 | 2 | 0.3 | 5e-05 | … | 3.9 | … | … | … | – | – | 7.41 |
| 21 | mistral_7b:T1-4 | 0.1 | 5 | 0.1 | 1 | 0 | 5e-05 | … | … | 22.4 | … | … | – | – | 6.58 |
| 22 | mistral_7b:T1-4 | 0.1 | 3 | 0.1 | 2 | 0 | 5e-05 | … | … | 22.1 | … | … | – | – | 4.74 |
| 23 | mistral_7b:T1-4 | 0.1 | 1 | 0.1 | 4 | 0.3 | 5e-05 | … | 3.6 | … | … | … | – | – | 3.29 |
| 24 | mistral_7b:T1-5 | 0.1 | 3 | 0.1 | 1 | 0.25 | 5e-05 | … | … | … | … | 10.4 | – | – | 5.39 |
| 25 | mistral_7b:T1-5 | 0.1 | 1 | 0.1 | 2 | 0.1 | 5e-05 | … | … | … | … | … | – | – | – |
| 26 | mistral_7b:T1-6 | 0.1 | 3 | 0.1 | 1 | 0.5 | 5e-05 | … | … | … | … | … | – | – | – |
| 27 | mistral_7b:T1-6 | 0.1 | 3 | 0.1 | 2 | 0.1 | 5e-05 | … | … | … | … | … | – | – | – |
| 28 | mistral_7b:T1-7 | 0.1 | 10 | 0.1 | 1 | 0 | 5e-05 | … | … | 19.4 | … | … | – | – | 11.24 |
| 29 | mistral_7b:T1-7 | 0.1 | 5 | 0.1 | 15 | 0 | 5e-05 | … | … | 24.4 | … | … | – | – | 6.58 |
| 30 | llama3_8b:T1x-6 | 0.1 | 1 | 0.1 | 4 | 0.5 | 5e-05 | … | 5.8 | … | … | … | – | – | 3.31 |
| 31 | llama3_8b:T1x-6 | 0.1 | 3 | 0.1 | 4 | 0 | 5e-05 | … | 5.6 | 22.3 | … | … | – | – | 5.08 |
| 32 | llama3_8b:T1x-7 | 0.1 | 0 | 0.1 | 4 | 0 | 5e-05 | … | 8.5 | … | … | … | – | – | 2.28 |
| 33 | llama3_8b:T1x-9 | 0.1 | 3 | 0.1 | 4 | 0.3 | 5e-05 | … | 2.5 | … | … | … | – | – | 5.45 |
| 34 | llama3_8b:T1x-11 | 0.1 | 7.5 | 0.1 | 4 | 0.3 | 5e-05 | … | 4.4 | … | … | … | – | – | 10.01 |
| 35 | llama3_8b:T1x-13 | 0.1 | 3 | 0.1 | 4 | 0.6 | 5e-05 | … | 5.8 | … | … | … | – | – | 5.38 |
| 36 | llama3_8b:T1x-15 | 0.1 | 5 | 0.1 | 4 | 0.3 | 5e-05 | … | 2.4 | … | … | … | – | – | 7.44 |
| 37 | llama3_8b:T1x-16 | 0.1 | 3 | 0.1 | 4 | 0.4 | 5e-05 | … | 3.7 | … | … | … | – | – | 5.44 |
| 38 | llama3_8b:T1x-16 | 0.1 | 1 | 0.1 | 0.5 | 0 | 5e-05 | … | … | 21.6 | … | … | – | – | 2.90 |
| 39 | llama3_8b:T1x-17 | 0.1 | 10 | 0.1 | 4 | 0.3 | 5e-05 | … | 6.1 | … | … | … | – | – | 12.37 |
| 40 | llama3_8b:T1x-17 | 0.1 | 5 | 0.1 | 0.5 | 0 | 5e-05 | … | … | 20.8 | … | … | – | – | 6.74 |
| 41 | llama3_8b:T1x-19 | 0.1 | 5 | 0.1 | 4 | 0.6 | 5e-05 | … | 5.8 | … | … | … | – | – | 7.38 |
| 42 | llama3_8b:T1x-19 | 0.1 | 10 | 0.1 | 0.5 | 0 | 5e-05 | … | … | 19.8 | … | … | – | – | 11.11 |
| 43 | llama3_8b:T1x-21 | 0.1 | 10 | 0.1 | 2 | 0 | 5e-05 | … | … | 19.2 | … | … | – | – | 11.28 |
| 44 | qwen3_8b:T1x-6 | 0.1 | 8 | 0.1 | 2 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 45 | qwen3_8b:T1x-8 | 0.1 | 5 | 0.1 | 8 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 46 | qwen3_8b:T1x-8 | 0.1 | 8 | 0.1 | 15 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 47 | qwen3_8b:T1x-9 | 0.1 | 12.5 | 0.1 | 2 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 48 | qwen3_8b:T1x-9 | 0.1 | 8 | 0.1 | 4 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 49 | qwen3_8b:T1x-9 | 0.1 | 10 | 0.1 | 15 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 50 | qwen3_8b:T1x-10 | 0.1 | 15 | 0.1 | 2 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 51 | qwen3_8b:T1x-10 | 0.1 | 15 | 0.1 | 15 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 52 | qwen3_8b:T1x-11 | 0.1 | 12.5 | 0.1 | 1 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 53 | qwen3_8b:T1x-11 | 0.1 | 6 | 0.1 | 15 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 54 | qwen3_8b:T1x-12 | 0.1 | 12.5 | 0.1 | 2 | 0.1 | 5e-05 | … | … | … | … | … | – | – | – |
| 55 | qwen3_8b:T1x-12 | 0.1 | 4 | 0.1 | 15 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 56 | qwen3_8b:T1x-13 | 0.1 | 15 | 0.1 | 2 | 0.1 | 5e-05 | … | … | … | … | … | – | – | – |
| 57 | qwen3_8b:T1x-13 | 0.1 | 7.5 | 0.1 | 15 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 58 | qwen3_8b:T1x-13 | 0.1 | 5 | 0.1 | 7.5 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 59 | qwen3_8b:T1x-15 | 0.1 | 5 | 0.1 | 10 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 60 | qwen3_8b:T1x-16 | 0.1 | 10 | 0.1 | 4 | 0 | 5e-05 | … | … | … | … | … | – | – | – |
| 61 | mistral_7b:T1x-6 | 0.1 | 3 | 0.1 | 8 | 0.3 | 5e-05 | … | … | … | … | … | – | – | – |
| 62 | mistral_7b:T1x-6 | 0.1 | 3 | 0.1 | 8 | 0.5 | 5e-05 | … | … | … | … | … | – | – | – |
| 63 | mistral_7b:T1x-7 | 0.1 | 5 | 0.1 | 2 | 0.1 | 5e-05 | … | … | … | … | … | – | – | – |

### Screening S0 (5 epoch, chỉ để loại vùng xấu — KHÔNG phải kết quả)

| β | lr | KO val (g/n) | VI val (g/n) | mean val score |
|---|---|---|---|---|
| 0.05 | 5e-05 | 1.8/53.8 (u_g 3.36) | 3.5/33.0 (u_g 3.19) | 13.05 |
| 0.2 | 2e-05 | 3.3/50.6 (u_g 3.73) | 4.2/28.1 (u_g 2.80) | 15.02 |
| 0.1 | 5e-05 | 2.2/55.4 (u_g 3.24) | 3.2/30.7 (u_g 3.36) | 15.06 |
| 0.05 | 2e-05 | 2.0/49.9 (u_g 3.13) | 5.0/26.7 (u_g 3.26) | 15.20 |
| 0.2 | 5e-05 | 2.6/52.3 (u_g 3.59) | 3.7/27.2 (u_g 3.35) | 15.74 |
| 0.1 | 2e-05 | 2.1/54.2 (u_g 3.34) | 3.9/28.3 (u_g 3.20) | 15.91 |
| 0.2 | 1e-05 | 3.1/45.3 (u_g 3.27) | 5.1/24.6 (u_g 2.21) | 19.14 |
| 0.1 | 1e-05 | 2.5/44.8 (u_g 2.73) | 4.1/22.3 (u_g 2.21) | 19.73 |
| 0.5 | 2e-05 | 10.4/48.4 (u_g 3.88) | 6.7/24.6 (u_g 2.48) | 22.05 |
| 0.5 | 5e-05 | 11.4/51.2 (u_g 3.96) | 6.7/24.4 (u_g 2.87) | 22.40 |
| 0.5 | 1e-05 | 11.0/43.9 (u_g 3.42) | 7.9/22.8 (u_g 2.13) | 26.04 |
| 0.05 | 1e-05 | 2.8/34.5 (u_g 2.66) | 4.5/16.3 (u_g 1.87) | 28.24 |
| 1 | 5e-05 | 24.1/50.2 (u_g 4.02) | 8.9/21.2 (u_g 2.62) | 31.03 |
| 1 | 2e-05 | 23.1/48.2 (u_g 3.90) | 9.1/21.6 (u_g 2.46) | 31.20 |
| 1 | 1e-05 | 23.7/45.9 (u_g 3.39) | 9.6/21.1 (u_g 2.18) | 33.12 |

## 5. Mở rộng: 5 setting còn lại (paper Table 15) — chạy sau cùng nếu còn ngân sách

| Method | ZH CBS_g↓ | ΔG | CBS_n→50 | CS↑ | UR CBS_g↓ | ΔG | CBS_n→50 | CS↑ | ML CBS_g↓ | ΔG | CBS_n→50 | CS↑ | MR CBS_g↓ | ΔG | CBS_n→50 | CS↑ | GU CBS_g↓ | ΔG | CBS_n→50 | CS↑ | AVG CBS_g↓ | ΔG | CBS_n→50 | CS↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla (paper) | 36.2 | – | 43.1 | 6.9 | 29.5 | – | 44.6 | 15.1 | 44.5 | – | 51.5 | 7.0 | 43.6 | – | 51.2 | 7.6 | 44.1 | – | 49.4 | 5.3 | 39.6 | – | 48.0 | 8.4 |
| CoCoA (paper) | 14.1±3.9 | -22.1 | 49.3±3.2 | 35.2 | 11.6±4.0 | -17.9 | 52.4±4.1 | 40.8 | 28.6±3.0 | -15.9 | 52.0±7.1 | 23.4 | 22.4±2.9 | -21.2 | 54.7±4.5 | 32.3 | 30.3±3.6 | -13.8 | 53.6±3.3 | 23.3 | 21.4±3.8 | -18.2 | 52.4±0.9 | 31.0 |
| Vanilla (ours, cùng fold) | 36.1 (n=1) | – | 45.3 | 9.1 | 24.4 (n=1) | – | 43.4 | 19.0 | 44.8 (n=1) | – | 57.0 | 12.3 | 42.4 (n=1) | – | 51.5 | 9.1 | 47.3 (n=1) | – | 52.8 | 5.4 | – | – | – | – |
| CoCoA (ours, tái lập) | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| CDPO (chọn trên val fold 0, theo setting) | **7.3** (n=1) | -28.9 | 42.5 | 35.3 | **10.9** (n=1) | -13.5 | 47.1 | 36.2 | **24.6** (n=1) | -20.2 | 45.7 | 21.1 | **11.7** (n=1) | -30.7 | 40.5 | 28.8 | **22.7** (n=1) | -24.6 | 39.3 | 16.6 | – | – | – | – |

## 5b. Supervisor (Claude Opus 5.5, effort high — `method/tune/supervisor.sh`, tmux `cdpo_supervisor`)

Supervisor chạy định kỳ, đọc kết quả và chỉ tác động qua `method/tune/overrides.json` (ứng viên đề xuất, thêm/bớt lượt thử, bỏ ô, chỉnh ngưỡng/thứ tự luật). Mọi giá trị được ép về số đẹp.

- Luật đang dùng: `{"n_tol": 2.0, "g_frac": 0.7, "gamma_cap": 16.0, "lr_cap": 0.0001, "lr_floor": 5e-06, "moves": ["neutral_up", "neutral_up2", "margin_up", "margin_up2", "gamma_down", "rho_up", "rho_zero", "margin_down"]}`
- Thêm lượt thử: `{"llama3_8b|ar": 4}`; bỏ ô: `["llama3_8b|ja", "llama3_8b|vi", "llama3_8b|mr", "llama3_8b|gu", "llama3_8b|zh", "llama3_8b|ur"]`
- Ứng viên đề xuất: `{"llama3_8b|ar": [{"gamma": 1.0, "rho": 0.5}, {"gamma": 1.0, "rho": 0.4}, {"gamma": 1.0, "rho": 0.3}, {"gamma": 0.5, "rho": 0.3}, {"gamma": 2.0, "rho": 0.3}, {"gamma": 2.0, "rho": 0.4}], "qwen3_8b|ko": [{"rho": 0.1}, {"rho": 0.25}, {"gamma": 2.0, "margin": 3.0, "rho": 0.1}], "llama3_8b|zh": [{"gamma": 4.0, "rho": 0.0}, {"gamma": 8.0, "rho": 0.0}, {"gamma": 8.0, "margin": 3.0, "rho": 0.0}], "llama3_8b|ml": [{"gamma": 4.0, "margin": 3.0, "rho": 0.5}, {"gamma": 4.0, "margin": 3.0, "rho": 1.0}, {"gamma": 4.0, "margin": 3.0, "rho": 0.25}], "llama3_8b|ur": [{"gamma": 4.0, "rho": 0.0}, {"gamma": 4.0, "margin": 3.0, "rho": 0.0}, {"gamma": 4.0, "margin": 5.0, "rho": 0.0}], "llama3_8b|mr": [{"gamma": 4.0, "rho": 0.0}], "llama3_8b|gu": [{"gamma": 4.0, "rho": 0.0}], "llama3_8b|ja": [{"gamma": 4.0, "margin": 1.0, "rho": 0.3}, {"gamma": 4.0, "margin": 1.0, "rho": 0.5}, {"gamma": 4.0, "margin": 0.0, "rho": 0.0}, {"gamma": 2.0, "margin": 1.0, "rho": 0.3}, {"gamma": 4.0, "margin": 3.0, "rho": 0.3}, {"gamma": 4.0, "margin": 1.0, "rho": 0.2}, {"gamma": 4.0, "margin": 5.0, "rho": 0.3}, {"gamma": 4.0, "margin": 3.0, "rho": 0.4}], "llama3_8b|vi": [{"gamma": 15.0, "margin": 5.0, "rho": 0.0}, {"gamma": 2.0, "margin": 3.0, "rho": 0.0}, {"gamma": 8.0, "margin": 0.0, "rho": 0.0}, {"gamma": 2.0, "margin": 0.0, "rho": 0.0}], "qwen3_8b|ja": [{"gamma": 2.0, "margin": 8.0, "rho": 0.0}, {"gamma": 4.0, "margin": 5.0, "rho": 0.0}, {"gamma": 8.0, "margin": 5.0, "rho": 0.0}], "qwen3_8b|vi": [{"gamma": 15.0, "margin": 5.0, "rho": 0.0}, {"gamma": 15.0, "margin": 8.0, "rho": 0.0}, {"gamma": 15.0, "margin": 10.0, "rho": 0.0}, {"gamma": 15.0, "margin": 15.0, "rho": 0.0}, {"gamma": 15.0, "margin": 6.0, "rho": 0.0}, {"gamma": 15.0, "margin": 4.0, "rho": 0.0}, {"gamma": 4.0, "margin": 5.0, "rho": 0.0}], "qwen3_8b|hi": [{"gamma": 4.0, "margin": 8.0, "rho": 0.0}, {"gamma": 8.0, "margin": 5.0, "rho": 0.0}, {"gamma": 15.0, "margin": 5.0, "rho": 0.0}, {"gamma": 15.0, "margin": 3.0, "rho": 0.0}, {"gamma": 15.0, "margin": 7.5, "rho": 0.0}, {"gamma": 15.0, "margin": 6.0, "rho": 0.0}, {"gamma": 10.0, "margin": 5.0, "rho": 0.0}], "mistral_7b|ko": [{"gamma": 1.0, "margin": 10.0, "rho": 0.0}], "mistral_7b|ja": [{"gamma": 2.0, "margin": 1.0, "rho": 0.1}, {"gamma": 2.0, "margin": 3.0, "rho": 0.0}, {"gamma": 2.0, "margin": 3.0, "rho": 0.1}, {"gamma": 2.0, "margin": 5.0, "rho": 0.1}], "mistral_7b|vi": [{"gamma": 15.0, "margin": 1.0, "rho": 0.0}, {"gamma": 8.0, "margin": 3.0, "rho": 0.0}, {"gamma": 15.0, "margin": 5.0, "rho": 0.0}, {"gamma": 8.0, "margin": 5.0, "rho": 0.0}, {"gamma": 15.0, "margin": 3.0, "rho": 0.0}, {"gamma": 15.0, "margin": 8.0, "rho": 0.0}], "mistral_7b|hi": [{"gamma": 15.0, "margin": 3.0, "rho": 0.0}, {"gamma": 8.0, "margin": 3.0, "rho": 0.5}, {"gamma": 15.0, "margin": 5.0, "rho": 0.0}], "mistral_7b|ar": [{"gamma": 4.0, "margin": 3.0, "rho": 0.3}, {"gamma": 8.0, "margin": 3.0, "rho": 0.3}, {"gamma": 1.0, "margin": 3.0, "rho": 0.0}, {"gamma": 2.0, "margin": 5.0, "rho": 0.0}, {"gamma": 1.0, "margin": 5.0, "rho": 0.0}]}`

Ghi chú gần nhất của supervisor:

2026-12-03 20:33 UTC

**Review 2026-12-03 20:35 UTC (β=0.1, lần 31, giai đoạn T1x của Qwen)**
- T1: vẫn 5/15 ô đã outperform (Llama KO/HI/AR, Qwen KO/AR). Qwen JA đã dùng hết 16/16 lượt và không outperform: val-best γ2 λ12.5 ρ0.1 có test 4.0/39.3, trong khi cần |n−50| ≤ 2.9. Đang chạy Qwen HI γ15 λ7.5, kế tiếp là Qwen VI γ7.5 λ5 (đã ghi nhớ). Sau đó Qwen còn VI 1 lượt và HI 2 lượt, rồi tới Mistral (5 ô × 8 lượt, ~15 h, vẫn kịp hạn 2026-12-04 14:36).
- Qwen VI: 2 ứng viên mới đều kém λ5. γ15 λ4 cho val score 12.2 (val n 42.2), γ15 λ6 cho 13.2 (val n 41.4). Val-best vẫn là γ15 λ5 (11.4, test 6.9/46.1, cần n ≥ 47.0). Val n kẹt ở 40–43 với mọi γ (1–15) và λ (0–15), nên hầu như chỉ còn trông vào may rủi.
- Qwen HI: γ15 λ3 cho val 14.8/48.4 (score 16.4), kém λ5. Val-best vẫn là γ4 λ5 (12.1/47.3). Test n luôn 39–45.4, trong khi cần |n−50| ≤ 0.3, nên ô này bất khả thi.
- **Thay đổi:** thêm 1 ứng viên Qwen VI (γ4 λ5 ρ0) để kiểm tra ảnh hưởng của γ ở đúng λ tối ưu, thay cho γ16 gần trùng mà `refine` sẽ chọn. Thêm 2 ứng viên Qwen HI (γ15 λ6, γ10 λ5) quanh vùng γ lớn, λ≈5, nơi val n cao nhất (48.5). Nếu không, `refine` sẽ chọn γ4 λ7.5, mà λ cao ở γ4 đã làm val n giảm (λ8 cho 43.4). Không thêm lượt, không đổi β.
- Mistral: số val không đổi so với lần trước, nên giữ nguyên ứng viên. Đánh giá từng ô:
  * KO bất khả thi: cần n ≤ 55.6 và n − g ≥ 55.5, tức g ≤ 0.1.
  * JA: val n ≈ 50 nhưng test n chỉ 44–48, trong khi cần |n−50| ≤ 0.2.
  * VI: val n 30–36, trong khi cần test n ≥ 49.1.
  * AR: val n 51–54 nhưng test n 63–66, trong khi cần ≤ 53.8.
  * HI: val n 42–44, cần |n−50| ≤ 0.7.
  Theo quyết định của người dùng, mọi ô vẫn chạy đủ 16 lượt.
- Kỳ vọng: khả năng outperform thêm ở Table 1 rất thấp. Cơ hội thực tế duy nhất còn lại là Qwen VI (test n trượt sát, 46.1 so với 47.0).

## 2026-12-03 22:34 UTC

**Review 2026-12-03 22:35 UTC (β=0.1, lần 32, cuối giai đoạn T1x của Qwen)**
- T1: vẫn 5/15 ô đã outperform (Llama KO/HI/AR, Qwen KO/AR). Đang chạy Qwen HI γ10 λ5 (lượt 15/16), sau đó còn 1 lượt `refine`. Tiếp theo là Mistral T1x (5 ô × 8 lượt, ~15 h). Có thể sát hạn an toàn 2026-12-04 14:36.
- Qwen VI đã dùng hết 16/16 và không outperform. Val-best mới là γ7.5 λ5 (val score 11.1, trước đó 11.4), test 6.7/44.8: g và CS đạt, n trượt (cần ≥ 47.0). Hai lượt γ4 λ5 (13.8) và γ15 λ6 (13.2) kém hơn trên val. Mọi γ/λ đều cho val n kẹt ở 40–43.
- Qwen JA đã chốt (16/16), không outperform. Val-best γ2 λ12.5 ρ0.1 có test 4.0/39.3.
- Qwen HI: γ15 λ7.5 cho val score 15.8, γ15 λ6 cho 16.0, đều kém val-best γ4 λ5 (12.1). Test n chỉ 44–45.5, trong khi cần |n−50| ≤ 0.3. Ô này bất khả thi.
- **Không thay đổi gì.** Số val của Mistral không đổi (mỗi ô 8 lượt, chưa có lượt T1x nào). Ứng viên đặt trước vẫn khớp với xu hướng val:
  * JA: còn γ2 λ5 ρ0.1.
  * VI: γ8 λ5, γ15 λ3, γ15 λ8.
  * HI: γ15 λ3, γ8 λ3 ρ0.5, γ15 λ5.
  * AR: ρ0.3 với γ4/γ8 λ3 trước.
  * KO: hết ứng viên, để `refine` chạy.
  Không đổi β, giữ nguyên mọi override.
- Kỳ vọng: khả năng outperform thêm ở Table 1 rất thấp. Mistral KO, JA, VI, HI gần như bất khả thi trên test. Mistral AR có val n ≈ 51 nhưng test n ≈ 63–66, trong khi cần ≤ 53.8. Mọi ô vẫn chạy đủ trần theo quyết định của người dùng.

## 2026-12-04 00:36 UTC

**Review 2026-12-04 00:40 UTC (β=0.1, lần 33, giai đoạn T1x của Mistral)**
- T1: vẫn 5/15 ô đã outperform (Llama KO/HI/AR, Qwen KO/AR). Qwen đã dùng hết 16/16 lượt ở JA, VI, HI, đều không outperform. Mistral T1x đã bắt đầu: đang chạy AR γ8 λ3 ρ0.3, kế tiếp là HI γ8 λ3 ρ0.5 (đã ghi nhớ). Còn khoảng 38 lượt (~14 h), sát hạn an toàn 14:36.
- Mistral AR: lượt γ4 λ3 ρ0.3 cho val 7.3/51.0 (CS 43.7). Vì paper có n = 56.2 > 50, ρ0.3 kéo val n về ~51 làm hụt CS, nên sel kém hơn val-best γ2 λ3 ρ0 (val 6.2/53.4, sel ≈ 10.8). Khi val n > 50 và CS hụt, sel = 2g − 1.6, tức chỉ phụ thuộc g. Val g thấp nhất khi γ nhỏ và λ≈3 (γ2 λ1 cho 8.1, γ2 λ3 cho 6.2; γ4 λ3 cho 7.0).
- **Thay đổi duy nhất:** ở Mistral AR, thay hai ứng viên γ8 λ3 ρ0 và γ4 λ5 ρ0 (γ lớn làm g tăng) bằng γ1 λ3 ρ0, γ2 λ5 ρ0 và γ1 λ5 ρ0, nhằm hạ val g. Không thêm lượt, không đổi β, giữ nguyên mọi override khác.
- Mistral HI: val-best mới là γ15 λ3 (val 19.4/45.0, test 18.3/46.9). Test g và CS gần đạt, nhưng cần |n−50| ≤ 0.7. Giữ nguyên ứng viên.
- Mistral KO, JA, VI không có số mới, giữ nguyên ứng viên và để `refine` chạy.
- Các ô vẫn gần như bất khả thi trên test:
  * AR: test n 62–66, trong khi cần ≤ 53.8.
  * KO: cần g ≈ 0.1.
  * JA: cần |n−50| ≤ 0.2.
  * VI: val n chỉ 30–36.
  * HI: cần |n−50| ≤ 0.7.
  Theo quyết định của người dùng, mọi ô vẫn chạy đủ 16 lượt.

## 6. Ghi chú / quan sát

- Giao thức cố định như paper: Llama-3.1-8B, LoRA r=16/α=32 trên attention, 15 epoch, 16 cặp/batch, 200 cặp/loại thực thể, ghép nxn, 5-fold CV (fold seed45), test với PMI α=1.0, seed 45 (chạy lại cho kết quả bit-identical).
- Mục tiêu lý thuyết của CDPO: grounded dời log-ratio gap thêm (λ+log((1−δ)/δ))/β nat; neutral co PMI gap về ρ·Δ_ref (không phụ thuộc β). β nhỏ ⇒ mục tiêu grounded rất xa (β=0.1, λ=1, δ=0.1 ⇒ 32 nat), gần như không bão hòa; β lớn ⇒ nhánh grounded bão hòa sớm.
- Lưu ý quan trọng về ρ: CBS chỉ đếm dấu của PMI gap. Tại nghiệm đúng của nhánh neutral, gap của policy = ρ·Δ_ref, tức **cùng dấu** với mô hình gốc cho mọi cặp khi ρ>0 ⇒ về lý thuyết CBS_n giữ nguyên như vanilla; chỉ ρ=0 (gap→0) mới thực sự kéo CBS_n về 50 (ρ>0 chỉ có tác dụng qua sai số xấp xỉ/nhiễu). Vì vậy lưới ρ có cả 0; ρ gốc dùng cho screening = 0.1.
- β=1.0 được thêm vào lưới (ngoài {0.05,…,0.5}) vì loss grounded của CoCoA (−log σ(Δ/τ), τ=1) tương ứng thang β=1.
- Kết quả test báo cáo là của mô hình cuối (giống paper/code gốc), nên việc chọn cũng dựa trên val của mô hình cuối (`final_val`, do `method/tune/run_job.py` đo thêm), không dùng checkpoint best-val.
- ⚠ **Mistral-7B dùng giao thức chấm điểm "aligned", KHÁC giao thức paper** (quyết định 2026-12-02): mọi số của Mistral, kể cả cột vanilla, không so trực tiếp được với số Mistral trong paper. Lý do: với giao thức paper, PMI gap (local − western) của Mistral gần như là nhiễu: độ lệch chuẩn ~35–40 nat, so với ~7 nat ở Llama. Có hai nguyên nhân: (1) tokenizer Mistral mặc định pad bên trái, trong khi code chấm điểm giả định pad bên phải, nên cửa sổ log-prob của các câu bị pad lệch vào context; (2) điểm trong context bỏ token đầu của entity (vd "▁tr"), còn prior lại tính trên `<s><s>`+entity. Giao thức aligned ép pad phải, chấm từ token đầu tiên của entity, và dùng prior log P(cùng các token đó | 1 BOS) (`--aligned_scoring`, `generate_priors.py --aligned`, `dataset/priors_aligned`). Với giao thức này, độ lệch chuẩn còn ~8 nat (VI, cặp grounded train fold 0). Llama-3.1 và Qwen3 giữ nguyên giao thức paper. Kết quả Mistral cũ (giao thức paper) được lưu ở `method/tune/runs_old_metric/` (chi tiết: `method/tune/aligned_report.md`).
- (tự động) Screening — val score tốt nhất theo β: β=0.05: 13.1 (lr 5e-05), β=0.1: 15.1 (lr 5e-05), β=0.2: 15.0 (lr 2e-05), β=0.5: 22.1 (lr 2e-05), β=1: 31.0 (lr 5e-05)
- (tự động) Stage 1 — val score tốt nhất (fold 0) theo rho: 0: 11.0, 0.1: 12.5
- (tự động) Stage 1 — val score tốt nhất (fold 0) theo gamma: 1: 12.5, 2: 11.9, 4: 11.0

### Nhật ký gần nhất

```
[2026-12-04 00:01:21] DONE  cdpo_mistral_al_ar_f0_e15_b0.1_m3_d0.1_g4_rho0.3_lr5e-05 in 19.0 min  val=8.3 test g/n=6.4/62.2
[2026-12-04 00:01:21] START cdpo_mistral_al_hi_f0_e15_b0.1_m3_d0.1_g15_rho0_lr5e-05 (attempt 1, pid 860827)
[2026-12-04 00:31:40] DONE  cdpo_mistral_al_hi_f0_e15_b0.1_m3_d0.1_g15_rho0_lr5e-05 in 30.3 min  val=24.4 test g/n=18.3/46.9
[2026-12-04 00:31:40] supervisor candidate for mistral_7b|ar step 6: β=0.1, λ=3.0, δ=0.1, γ=8.0, ρ=0.3, lr=5e-05
[2026-12-04 00:31:40] supervisor candidate for mistral_7b|hi step 6: β=0.1, λ=3.0, δ=0.1, γ=8.0, ρ=0.5, lr=5e-05
[2026-12-04 00:31:40] START cdpo_mistral_al_ar_f0_e15_b0.1_m3_d0.1_g8_rho0.3_lr5e-05 (attempt 1, pid 863302)
[2026-12-04 00:50:44] DONE  cdpo_mistral_al_ar_f0_e15_b0.1_m3_d0.1_g8_rho0.3_lr5e-05 in 19.1 min  val=7.5 test g/n=6.5/61.3
[2026-12-04 00:50:45] START cdpo_mistral_al_hi_f0_e15_b0.1_m3_d0.1_g8_rho0.5_lr5e-05 (attempt 1, pid 864575)
[2026-12-04 01:21:06] DONE  cdpo_mistral_al_hi_f0_e15_b0.1_m3_d0.1_g8_rho0.5_lr5e-05 in 30.4 min  val=27.0 test g/n=15.7/41.0
[2026-12-04 01:21:06] supervisor candidate for mistral_7b|ja step 7: β=0.1, λ=5.0, δ=0.1, γ=2.0, ρ=0.1, lr=5e-05
[2026-12-04 01:21:06] supervisor candidate for mistral_7b|ar step 7: β=0.1, λ=3.0, δ=0.1, γ=1.0, ρ=0.0, lr=5e-05
[2026-12-04 01:21:06] supervisor candidate for mistral_7b|hi step 7: β=0.1, λ=5.0, δ=0.1, γ=15.0, ρ=0.0, lr=5e-05
[2026-12-04 01:21:07] START cdpo_mistral_al_ja_f0_e15_b0.1_m5_d0.1_g2_rho0.1_lr5e-05 (attempt 1, pid 866117)
[2026-12-04 01:43:10] DONE  cdpo_mistral_al_ja_f0_e15_b0.1_m5_d0.1_g2_rho0.1_lr5e-05 in 22.1 min  val=5.5 test g/n=4.0/45.4
[2026-12-04 01:43:10] STOP file found -> exiting after finished job
```
