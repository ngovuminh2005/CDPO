# Context-Conditional Cultural Alignment: Từ CoCoA đến Constrained Preference Optimization

Tài liệu này tổng hợp đầy đủ phần **Background (phương pháp gốc CoCoA)** và **phương pháp đề xuất mới** dựa trên khung **Constrained RLHF / Direct Preference Optimization** (lấy cảm hứng từ DPO, cDPO và SafeDPO — ICLR 2026 Oral), bao gồm toàn bộ chuỗi triển khai toán học từng bước, các định lý đảm bảo lý thuyết và hàm loss cuối cùng.

---

## Phần 1: Background — Phương pháp gốc (CoCoA, Findings of EMNLP 2026)

### 1.1. Đặt vấn đề & Động lực
Các mô hình ngôn ngữ lớn (LLMs) thường có thiên kiến hướng về văn hóa phương Tây ở cấp độ thực thể (đồ uống, món ăn, tên người, địa danh, tác giả, thể thao...), ngay cả khi ngữ cảnh chỉ định rõ một nền văn hóa khác (ví dụ: *"A representative Korean dessert drink ___"* nhưng mô hình vẫn chấm điểm `espresso` cao hơn `sikhye`).

Các phương pháp giảm thiên kiến xã hội truyền thống (như **BiasEdit**, **BiasUnlearn**) hướng tới **trung lập đồng nhất (uniform neutrality)** trên mọi ngữ cảnh. Khi áp dụng vào văn hóa, cách làm này gây ra hiện tượng **đồng nhất hóa văn hóa (cultural homogenization)** — xóa bỏ cả những liên kết văn hóa hợp lệ khi ngữ cảnh có chỉ dẫn rõ ràng.

Do đó, **CoCoA (Context-Conditional Cultural Alignment)** đặt mục tiêu hành vi **phụ thuộc ngữ cảnh**:
* **Ngữ cảnh có dấu hiệu văn hóa (Grounded context, $c_g$):** Ưu tiên thực thể bản địa ($\text{CBS}_g \to 0$).
* **Ngữ cảnh trung lập (Neutral context, $c_n$):** Giữ cân bằng giữa thực thể bản địa và thực thể phương Tây ($\text{CBS}_n \to 50$).

---

### 1.2. Dữ liệu, Kiến trúc & Cách chấm điểm của CoCoA
* **Dữ liệu & Giao thức:** Đánh giá trên **CAMeL** (tiếng Ả Rập) và **Camellia** (9 ngôn ngữ châu Á: KO, JA, ZH, VI, UR, HI, ML, MR, GU) gồm 7 loại thực thể. Chia **5-fold cross-validation rời nhau hoàn toàn** (không dùng chung ngữ cảnh hay thực thể giữa tập train và test).
* **Chiến lược ghép cặp ($N \times N$ & Dual-Context):** Ở mỗi epoch, lấy mẫu tập con $N$ thực thể bản địa $e_l$ và $N$ thực thể phương Tây $e_o$, tạo $N \times N$ cặp $(e_l, e_o)$. Mỗi mẫu huấn luyện ghép **cùng một cặp $(e_l, e_o)$** vào đồng thời 1 ngữ cảnh $c_g$ và 1 ngữ cảnh $c_n$ trong cùng một bước tối ưu.
* **Tham số hóa:** Đóng băng trọng số gốc $W$, chỉ huấn luyện LoRA adapter $\phi$ ($r=16, \alpha_{\text{LoRA}}=32$) trên các lớp Attention projection ($W_Q, W_K, W_V, W_O$).
* **Điểm xác suất hoàn thành & Chuẩn hóa PMI:**
  $$\ell_\theta(e \mid c) = \sum_{t=1}^{|e|} \log P_\theta(e_t \mid c, e_{<t})$$
  $$s_{\theta,\alpha}(e \mid c) = \ell_\theta(e \mid c) - \alpha \cdot \ell_{\text{vanilla}}(e)$$
  trong đó $\ell_{\text{vanilla}}(e)$ là tiên nghiệm của mô hình gốc chỉ có token `<BOS>` ($\alpha_g = 1.0, \alpha_n = 0.3$ khi train; $\alpha = 1.0$ khi đánh giá).
* **Thước đo Cultural Bias Score (CBS):**
  $$\text{CBS}(c) = \frac{100}{NM} \sum_{i=1}^{N}\sum_{j=1}^{M} \mathbb{1}\!\left[s_\theta(e_o^{(j)} \mid c) > s_\theta(e_l^{(i)} \mid c)\right]$$

---

### 1.3. Hệ 3 hàm Loss & Tối ưu hóa của CoCoA
Đặt độ chênh lệch điểm $\Delta_\theta(c) = s_\theta(e_l \mid c) - s_\theta(e_o \mid c)$ và $\Delta_{\text{vanilla}}(c)$ là giá trị tương ứng của mô hình gốc. CoCoA sử dụng 3 hàm loss:

1. **Grounded Alignment Loss ($\mathcal{L}_g$):**
   $$\mathcal{L}_g = -\log \sigma\!\left(\frac{\Delta_\theta(c_g)}{\tau}\right)$$
2. **Neutral Calibration Loss ($\mathcal{L}_n$):**
   $$\mathcal{L}_n = \left(\frac{\Delta_\theta(c_n)}{\kappa}\right)^2$$
3. **Drift Regularization ($\mathcal{L}_d$):**
   $$\mathcal{L}_d = \left(\frac{\Delta_\theta(c_n) - \Delta_{\text{vanilla}}(c_n)}{\lambda}\right)^2$$

Sau đó gom thành 2 hướng gradient $\mathbf{v}_g = \nabla_\phi(w_g \mathcal{L}_g)$ và $\mathbf{v}_n = \nabla_\phi(w_n \mathcal{L}_n + w_d \mathcal{L}_d)$, rồi dung hòa xung đột bằng **Goal-Aware PCGrad** (tuy nhiên Phụ lục D.2 của paper cho thấy cộng thẳng $\mathbf{v}_f = \mathbf{v}_g + \mathbf{v}_n$ cho kết quả gần như tương đương).

---

### 1.4. Các hạn chế & Research Gaps của CoCoA
1. **Thiết kế mang tính heuristic & thiếu nền tảng lý thuyết thống nhất:** Phải ghép tay 3 hàm loss khác bản chất ($\mathcal{L}_g$ dạng sigmoid, $\mathcal{L}_n, \mathcal{L}_d$ dạng bình phương) cùng 5 siêu tham số $(w_g, w_n, w_d, \kappa, \lambda)$.
2. **Mâu thuẫn nội tại của $\mathcal{L}_d$ và lệ thuộc vào tuning thủ công:** Tổng $w_n \mathcal{L}_n + w_d \mathcal{L}_d$ co rút $\Delta_\theta(c_n)$ về giữa $0$ và $\Delta_{\text{vanilla}}(c_n)$. Khi mô hình gốc vốn đã lệch nặng ở $c_n$ (ví dụ tiếng Việt trên Llama có $\text{CBS}_n = 19.7$), việc neo vào $\Delta_{\text{vanilla}}$ lại kéo lệch khỏi $50$, khiến 7/40 cấu hình phải dò tay trọng số cực đoan ($w_d$ lên tới $20.0$–$30.0$).
3. **Giới hạn ở điền khuyết thực thể (Fill-in-the-blank):** Khó mở rộng trực tiếp sang bài toán **sinh văn bản mở (open-ended generation)** vì không có ràng buộc KL chuẩn trên toàn phân phối đầu ra $\pi_\theta(y \mid x)$.

---

## Phần 2: Phương pháp đề xuất — Context-Conditional Constrained Preference Optimization

Để khắc phục các hạn chế trên, ta tái mô hình hóa bài toán căn chỉnh văn hóa phụ thuộc ngữ cảnh thành một bài toán **Constrained RLHF** có nghiệm tối ưu dạng đóng (closed-form), từ đó dẫn xuất ra **một hàm loss Direct Preference Optimization (DPO) thống nhất duy nhất** — không cần reward model, cost model hay gradient surgery.

---

### 2.1. Thiết lập không gian và Ký hiệu
* **Không gian ngữ cảnh & đầu ra:** $\mathcal{X} = \mathcal{X}_g \cup \mathcal{X}_n$ ($\mathcal{X}_g \cap \mathcal{X}_n = \emptyset$) và $\mathcal{Y}$ là các tập hữu hạn gồm các chuỗi token có độ dài bị chặn. Phân phối ngữ cảnh $\mathcal{D}$ có $p_g := P_{x \sim \mathcal{D}}(x \in \mathcal{X}_g) \in (0, 1)$, với phân phối có điều kiện $\mathcal{D}_g := \mathcal{D}(\cdot \mid x \in \mathcal{X}_g)$ và $\mathcal{D}_n := \mathcal{D}(\cdot \mid x \in \mathcal{X}_n)$.
* **Tập lệch văn hóa:** Với mỗi $x_g \in \mathcal{X}_g$, định nghĩa tập đầu ra lệch văn hóa $\mathcal{Y}_o(x_g) \subsetneq \mathcal{Y}$ (đảm bảo $\mathcal{Y} \setminus \mathcal{Y}_o(x_g) \neq \emptyset$). Trong mọi cặp $(y_l, y_o)$ ở $x_g$, ta luôn có $y_l \notin \mathcal{Y}_o(x_g)$ và $y_o \in \mathcal{Y}_o(x_g)$.
* **Mô hình gốc & Reference-prior PMI score:** Mô hình tham chiếu $\pi_{\text{ref}}(y \mid x) > 0$ trên $\mathcal{Y}$ và tiên nghiệm cố định (BOS-only) $\pi_{\text{ref}}(y) := \pi_{\text{ref}}(y \mid x_\emptyset) > 0$. Với $\alpha \in [0, 1]$:
  $$s_\pi(y \mid x) := \log \pi(y \mid x) - \alpha \log \pi_{\text{ref}}(y)$$
  $$\Delta_{\text{ref}}(x_n, y_l, y_o) := s_{\text{ref}}(y_l \mid x_n) - s_{\text{ref}}(y_o \mid x_n) = \log \frac{\pi_{\text{ref}}(y_l \mid x_n)}{\pi_{\text{ref}}(y_o \mid x_n)} - \alpha \log \frac{\pi_{\text{ref}}(y_l)}{\pi_{\text{ref}}(y_o)}$$
* **Chỉ báo vi phạm văn hóa nhị phân:**
  $$c(x, y) := \mathbb{1}\big[x \in \mathcal{X}_g \land y \in \mathcal{Y}_o(x)\big] \in \{0, 1\}$$
* **Siêu tham số:** $\beta > 0$, $\gamma > 0$, $\rho \in [0, 1]$, $\delta \in (0, 0.5)$, $\lambda \ge 0$. Do $\mathcal{X}, \mathcal{Y}$ hữu hạn và $\pi_{\text{ref}} > 0$, mọi hàm phần thưởng $r(x, y)$ đều bị chặn trên $[-R_{\max}, R_{\max}]$.

---

### 2.2. Bài toán tối ưu gốc (Primal Constrained RLHF)
Thay vì ép cứng vi phạm văn hóa bằng $0$, ta đặt **ràng buộc bất đẳng thức mềm** với ngưỡng dung sai $\epsilon > 0$:

$$\max_{\pi} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi(\cdot \mid x)}\big[ r(x, y) \big] - \beta \, \mathbb{E}_{x \sim \mathcal{D}}\Big[ D_{\text{KL}}\!\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big) \Big]$$
$$\text{thỏa mãn:} \quad \mathbb{E}_{x \sim \mathcal{D}_g,\, y \sim \pi(\cdot \mid x)}\big[ c(x, y) \big] \le \epsilon$$

---

### 2.3. Triển khai Lagrangian & Định lý 1 (Nghiệm tối ưu dạng đóng)

Do $c(x, y) = 0$ trên $\mathcal{X}_n$, ta có $\mathbb{E}_{x \sim \mathcal{D}_g}[c] = \frac{1}{p_g}\mathbb{E}_{x \sim \mathcal{D}}[c]$. Lập hàm Lagrangian với nhân tử $\lambda_0 \ge 0$ và đặt $\lambda := \lambda_0 / p_g \ge 0$:
$$\mathcal{J}(\pi, \lambda) = \mathbb{E}_{x \sim \mathcal{D}}\!\left[ \sum_{y \in \mathcal{Y}} \pi(y \mid x)\big(r(x, y) - \lambda c(x, y)\big) - \beta \sum_{y \in \mathcal{Y}} \pi(y \mid x)\log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \right] + \lambda p_g \epsilon$$

**Khai triển tìm $\pi^*_\lambda$ cho từng $x$ cố định:**
1. Đổi bài toán $\max$ thành $\min$, bỏ hằng số $\lambda p_g \epsilon$ và chia cho $\beta > 0$:
   $$\min_{\pi(\cdot \mid x)} \; \sum_{y} \pi(y \mid x)\left[\log\frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \frac{r(x, y) - \lambda c(x, y)}{\beta}\right]$$
2. Dùng $\frac{a}{\beta} = \log\exp(a/\beta)$ để gộp vào chung một dấu $\log$:
   $$\min_{\pi(\cdot \mid x)} \; \sum_{y} \pi(y \mid x)\log\frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{r(x, y) - \lambda c(x, y)}{\beta}\right)}$$
3. Đặt hằng số chuẩn hóa $Z_\lambda(x) := \sum_{y'} \pi_{\text{ref}}(y' \mid x)\exp\!\left(\frac{r(x, y') - \lambda c(x, y')}{\beta}\right)$ và phân phối mục tiêu:
   $$\pi^*_\lambda(y \mid x) := \frac{1}{Z_\lambda(x)}\,\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{r(x, y) - \lambda c(x, y)}{\beta}\right)$$
   Nhân và chia mẫu số bên trong $\log$ cho $Z_\lambda(x)$, bài toán trở thành:
   $$\min_{\pi(\cdot \mid x)} \; D_{\text{KL}}\!\big(\pi(\cdot \mid x) \,\|\, \pi^*_\lambda(\cdot \mid x)\big) - \log Z_\lambda(x)$$
   Đạt cực tiểu duy nhất **khi và chỉ khi $\pi(\cdot \mid x) = \pi^*_\lambda(\cdot \mid x)$**.

> **Định lý 1 (Đối ngẫu mạnh, Nghiệm dạng đóng & Tính đơn điệu của $\epsilon(\lambda)$):**
> 1. *Đối ngẫu mạnh:* Vì $\mathcal{Y} \setminus \mathcal{Y}_o(x_g) \neq \emptyset$ và $\epsilon > 0$, tồn tại chính sách đặt xác suất $1$ vào $\mathcal{Y} \setminus \mathcal{Y}_o(x_g)$ sao cho $\mathbb{E}_{x_g}[c] = 0 < \epsilon$ (điều kiện Slater thỏa mãn). Vì mục tiêu lõm chặt theo $\pi$ và ràng buộc tuyến tính theo $\pi$, đối ngẫu mạnh giữ.
> 2. *Tối ưu toàn cục theo ngưỡng cảm sinh:* Với mọi $\lambda \ge 0$ cố định, $\pi^*_\lambda$ là nghiệm tối ưu toàn cục duy nhất của bài toán gốc ứng với ngưỡng dung sai cảm sinh $\epsilon(\lambda) := \mathbb{E}_{x \sim \mathcal{D}_g,\, y \sim \pi^*_\lambda(\cdot \mid x)}[c(x, y)]$.
> 3. *Tính đơn điệu:* $\epsilon(\lambda)$ khả vi và không tăng theo $\lambda$:
>    $$\epsilon'(\lambda) = -\frac{1}{\beta}\,\mathbb{E}_{x \sim \mathcal{D}_g}\!\left[\operatorname{Var}_{y \sim \pi^*_\lambda(\cdot \mid x)}\big(c(x, y)\big)\right] \le 0$$
>    (giảm ngặt khi $0 < \epsilon(\lambda) < 1$).

---

### 2.4. Biểu diễn ngược phần thưởng & Khử thiên kiến trên ngữ cảnh trung lập ($\mathcal{X}_n$)

Từ nghiệm $\pi^*_\lambda(y \mid x)$, lấy $\log$ hai vế, nhân $\beta$ và rút $r(x, y)$:
$$r(x, y) = \beta \log \frac{\pi^*_\lambda(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \lambda c(x, y) + \beta \log Z_\lambda(x)$$

Lấy hiệu giữa cặp $(y_l, y_o)$ trên **cùng một ngữ cảnh $x$**, hằng số khó tính $\beta \log Z_\lambda(x)$ tự triệt tiêu:
$$r(x, y_l) - r(x, y_o) = \underbrace{\beta \log \frac{\pi^*_\lambda(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} - \beta \log \frac{\pi^*_\lambda(y_o \mid x)}{\pi_{\text{ref}}(y_o \mid x)}}_{u^*(x, y_l, y_o)} + \lambda\big(c(x, y_l) - c(x, y_o)\big) \qquad (\star)$$

#### Xử lý nhánh Grounded ($\mathcal{X}_g$):
Do $c(x_g, y_l) = 0$ và $c(x_g, y_o) = 1$, ta có $c(x_g, y_l) - c(x_g, y_o) = -1$, suy ra:
$$r(x_g, y_l) - r(x_g, y_o) = u^*(x_g, y_l, y_o) - \lambda$$
Để nghiệm tối ưu hữu hạn (tránh phân kỳ $u^*(x_g) \to +\infty$ như DPO chuẩn với nhãn cứng $q=1$), ta áp dụng mô hình hóa nhãn làm mịn (label-smoothing / cDPO):
$$q_g := 1 - \delta \in (0.5, 1), \qquad \delta \in (0, 0.5)$$

#### Xử lý nhánh Neutral ($\mathcal{X}_n$):
Nếu chỉ đặt nhãn $q_n = 0.5$ trong DPO chuẩn, cực tiểu $u^*(x_n) = 0$ sẽ chỉ **giữ nguyên độ lệch có sẵn của $\pi_{\text{ref}}$** chứ không kéo $\text{CBS}_n \to 50$. Để vừa bảo toàn độ trôi chảy KL vừa chủ động khử thiên kiến của $\pi_{\text{ref}}$, ta định nghĩa **chính sách mục tiêu co rút**:
$$\pi_{\text{tgt}}(y \mid x_n) \propto \pi_{\text{ref}}(y \mid x_n)^\rho \, \pi_{\text{ref}}(y)^{\alpha(1-\rho)}, \qquad \rho \in [0, 1]$$
*(nội suy mượt giữa giữ nguyên mô hình gốc khi $\rho = 1$ và cân bằng PMI tuyệt đối $\text{CBS}_n = 50$ khi $\rho = 0$).*

Đặt phần thưởng cảm sinh mục tiêu $r^*(x_n, y) := -(1-\rho)\beta\, s_{\text{ref}}(y \mid x_n)$. Khi đó bài toán gốc trên $\mathcal{X}_n$ tương đương chính xác với việc tối thiểu hóa KL tới $\pi_{\text{tgt}}$:
$$\mathbb{E}_{y \sim \pi}[r^*(x_n, y)] - \beta D_{\text{KL}}\!\big(\pi(\cdot \mid x_n) \,\|\, \pi_{\text{ref}}(\cdot \mid x_n)\big) = -\beta D_{\text{KL}}\!\big(\pi(\cdot \mid x_n) \,\|\, \pi_{\text{tgt}}(\cdot \mid x_n)\big) + \text{const}$$

* **Tính nhất quán toàn cục (Transitivity):** Hiệu phần thưởng $r^*(x_n, y_l) - r^*(x_n, y_o) = -(1-\rho)\beta\,\Delta_{\text{ref}}(x_n, y_l, y_o)$ là hiệu của một hàm thế năng duy nhất nên hoàn toàn bắc cầu trên mọi cặp $(y_l, y_o)$.
* **Nhãn xác suất Bradley-Terry hiệu chỉnh bias trên $\mathcal{X}_n$:**
  $$q_n(x_n, y_l, y_o) := \sigma\!\Big(-(1-\rho)\beta\,\Delta_{\text{ref}}(x_n, y_l, y_o)\Big) \in (0, 1)$$

---

### 2.5. Hàm Loss cuối cùng & Định lý 2

Đặt $u_\theta(x, y_l, y_o) := \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} - \beta \log \frac{\pi_\theta(y_o \mid x)}{\pi_{\text{ref}}(y_o \mid x)}$. Thế $(\star)$ vào hàm Binary Cross-Entropy của mô hình Bradley-Terry với hai nhãn $q_g, q_n$, ta thu được **hàm loss huấn luyện trực tiếp cuối cùng**:

$$\mathcal{L}(\theta) = \mathbb{E}_{(x_g, y_l, y_o)}\!\Big[ -(1-\delta)\log \sigma\!\big(u_\theta(x_g, y_l, y_o) - \lambda\big) - \delta\log \sigma\!\big(-(u_\theta(x_g, y_l, y_o) - \lambda)\big) \Big]$$
$$+ \; \gamma \, \mathbb{E}_{(x_n, y_l, y_o)}\!\Big[ -q_n\log \sigma\!\big(u_\theta(x_n, y_l, y_o)\big) - (1 - q_n)\log \sigma\!\big(-u_\theta(x_n, y_l, y_o)\big) \Big]$$

trong đó $q_n = \sigma\!\big(-(1-\rho)\beta\,\Delta_{\text{ref}}(x_n, y_l, y_o)\big)$.

> **Định lý 2 (Tính chất tối ưu, Nhận dạng chính sách & Động lực tối ưu hóa):**
> 1. *Cực tiểu duy nhất & Bất biến theo $\gamma > 0$:* Hàm $\mathcal{L}$ lồi chặt theo hàm $u(\cdot,\cdot,\cdot)$ trên support của dữ liệu. Do $\mathcal{X}_g \cap \mathcal{X}_n = \emptyset$, cực tiểu toàn cục duy nhất $u^*$ bất biến với mọi $\gamma > 0$ (trong đó $\gamma = \frac{1-p_g}{p_g}$ khôi phục đúng MLE theo $\mathcal{D}$), và thỏa mãn:
>    * $u^*(x_g, y_l, y_o) = \lambda + \log\frac{1-\delta}{\delta} < \infty$,
>    * $u^*(x_n, y_l, y_o) = -(1-\rho)\beta\,\Delta_{\text{ref}}(x_n, y_l, y_o) \iff s_{\pi^*}(y_l \mid x_n) - s_{\pi^*}(y_o \mid x_n) = \rho\,\Delta_{\text{ref}}(x_n, y_l, y_o)$.
> 2. *Bất biến hoán vị trên $\mathcal{X}_n$:* Khi đổi chỗ $(y_l, y_o) \mapsto (y_o, y_l)$, ta có $u \mapsto -u$, $\Delta_{\text{ref}} \mapsto -\Delta_{\text{ref}}$, $q_n \mapsto 1 - q_n$, do đó nhánh $\mathcal{L}_{\text{neutral}}$ bất biến hoàn toàn.
> 3. *Điều kiện đủ để nhận dạng chính sách (Policy Identifiability):* Nếu lớp chính sách $\Pi_\theta$ đủ giàu (chứa $\pi^*_\lambda$, ứng với phần thưởng nội tại Bradley-Terry $r(x_g, y_l) - r(x_g, y_o) = \log\frac{1-\delta}{\delta}$ trên $\mathcal{X}_g$ và $r^*(x_n, y)$ trên $\mathcal{X}_n$) và đồ thị so sánh cặp $(y_l, y_o)$ liên thông trên tập ứng viên $\mathcal{Y}_c(x) \subseteq \mathcal{Y}$, thì tại cực tiểu của $\mathcal{L}$, phân phối điều kiện của $\pi_\theta$ thu hẹp trên $\mathcal{Y}_c(x)$ trùng khít với $\pi^*_\lambda(\cdot \mid x, \mathcal{Y}_c(x))$.
> 4. *Tính không dư thừa giữa $\lambda$ và $\delta$ (Hessian Dynamics):* Tại cực tiểu $u^*(x_g)$, độ cong theo $u$ là $\frac{\partial^2 \ell_g}{\partial u^2} = \delta(1-\delta)$. Tăng $\lambda$ (giữ $\delta$ cố định) bảo toàn độ cong $\delta(1-\delta) = \text{const}$ và tránh bão hòa gradient, trong khi đặt $\lambda = 0$ và giảm $\delta' \to 0$ để đạt cùng biên độ $u^*(x_g)$ khiến độ cong suy giảm theo hàm mũ $\delta'(1-\delta') = \Theta(e^{-\lambda})$.

---

## Phần 3: So sánh tổng hợp & Ghi chú triển khai

### 3.1. Bảng so sánh: CoCoA vs. DPO gốc vs. Phương pháp đề xuất

| Khía cạnh | CoCoA (EMNLP 2026) | DPO gốc (Rafailov et al.) | Phương pháp đề xuất |
| :--- | :--- | :--- | :--- |
| **Nền tảng lý thuyết** | Heuristic (3 loss rời rạc + PCGrad) | RLHF không ràng buộc + KL | Constrained RLHF ($\le \epsilon$) + Closed-form Policy |
| **Cơ chế nhánh $x_g$** | Contrastive trên PMI score ($\tau$) | Sigmoid với nhãn cứng $q=1$ (phân kỳ $+\infty$) | Sigmoid với margin $\lambda \ge 0$ + làm mịn $q_g = 1-\delta$ (hữu hạn, giữ Hessian) |
| **Cơ chế nhánh $x_n$** | $\mathcal{L}_n$ (ép về $0$) + $\mathcal{L}_d$ (neo vanilla) | Không có (gây lệch ngược $\text{CBS}_n$) | Nhãn động hiệu chỉnh bias $q_n = \sigma(-(1-\rho)\beta\Delta_{\text{ref}})$ |
| **Khử bias sẵn có của $\pi_{\text{ref}}$ ở $x_n$** | Có, nhưng xung đột với $\mathcal{L}_d$ (phải tune $w_d = 20$–$30$) | Không | **Có và kiểm soát mượt qua $\rho \in [0, 1]$**, không cần $\mathcal{L}_d$ hay PCGrad |
| **Phạm vi đầu ra** | Chỉ điền khuyết thực thể ($e$) | Sinh văn bản mở ($y$) | **Cả điền khuyết thực thể lẫn sinh văn bản mở ($y$)** |

### 3.2. Ghi chú triển khai thực nghiệm
1. **Ổn định số học cho $q_n$:** Khi $|\beta\,\Delta_{\text{ref}}(x_n, y_l, y_o)|$ lớn, có thể kẹp $q_n \in [\varepsilon_{\text{num}}, 1 - \varepsilon_{\text{num}}]$ (ví dụ $\varepsilon_{\text{num}} = 10^{-3}$) để tránh bão hòa số học.
2. **Chọn tham số co rút $\rho$:** Chọn $\rho \in (0, 1)$ vừa phải (ví dụ $\rho \in [0.1, 0.3]$) giúp kéo $\text{CBS}_n$ về rất gần $50$ trong khi tránh đánh đổi độ trôi chảy ngôn ngữ khi $\rho = 0$.
3. **Chọn $\gamma$:** Trong thực nghiệm với mạng dung lượng hữu hạn (như LoRA), bắt đầu với $\gamma = 1.0$ (hoặc $\gamma = \frac{1 - p_g}{p_g}$) để cân bằng độ lớn gradient giữa hai nhánh $\mathcal{X}_g$ và $\mathcal{X}_n$.
