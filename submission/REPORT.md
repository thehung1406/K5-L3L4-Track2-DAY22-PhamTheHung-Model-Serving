# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Phạm Thế Hùng · Máy: Windows 10 x64, AMD Ryzen 5 5625U, 16 GB RAM, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) + AMD Radeon iGPU · Engine + phiên bản: `llama.cpp` `b13043` (`1.1.1-dev`, commit `6606b17dd`, bản build Vulkan Windows x64)
Model: Qwen3-0.6B (dùng tier `smoke` nhỏ hơn model 8B của đề để tự tính base logits KLD và chạy trọn bộ trên laptop 4 GB VRAM) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (`llama.cpp` b13043, Vulkan) với **`Qwen3-0.6B-Q8_0`**, **`-np 1`** (`-c 4096`), và bố cục prompt **A** (khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối). Dưới SLO đặt trước (`TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`), cấu hình `-np 1` đạt **knee = 3.2 req/s** với goodput tại knee là **2.89 req/s** (`p95 TTFT = 0.85 s`, `ITL p50 = 8 ms`), vượt cả `-np 2` và `-np 4` (cùng knee `2.0 req/s`). `Qwen3-0.6B-Q8_0` **qua toàn bộ gate** (mean KLD `0.0009`, trùng top-1 `96.9%`, 23/30 câu tiếng Việt), trong khi `Qwen3-0.6B-Q4_K_M` tuy decode nhanh hơn 20% (`203.7` vs `169.8 t/s`) nhưng **trượt gate** ở cửa 3 (chỉ đạt 16/30 câu, tụt 16,7 điểm % so với BF16) nên không khuyến nghị triển khai.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-0.6B-Q8_0` | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 3.2 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Công thức chuẩn cho attention đầy đủ (GQA, không sliding window, không MLA/hybrid):

$$\text{bytes/token} = 2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{bytes\_per\_element}$$

Trong đó `f16` dùng `2` byte/phần tử và `q8_0` dùng `34/32` byte/phần tử (32 giá trị int8 + 1 scale fp16 mỗi block 32). Kết quả tính từ `data/configs/*.json` (5 config Qwen3):

| Config | Layers | KV heads | Head dim | Bytes/token (`f16`) | MiB @ 4096 (`f16`) | MiB @ 32k (`f16`) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B.json` | 28 | 8 | 128 | 114.688 | 448.0 | 3.584 |
| `Qwen3-1.7B.json` | 28 | 8 | 128 | 114.688 | 448.0 | 3.584 |
| `Qwen3-4B.json` | 36 | 8 | 128 | 147.456 | 576.0 | 4.608 |
| `Qwen3-8B.json` | 36 | 8 | 128 | 147.456 | 576.0 | 4.608 |
| `Qwen3-14B.json` | 40 | 8 | 128 | 163.840 | 640.0 | 5.120 |

Đối chiếu trực tiếp với `llama-server -v` chạy `Qwen3-0.6B-Q4_K_M.gguf` ở `-c 4096`, `-np 1`:
- **`f16`** (`-ctk f16 -ctv f16`): tính **448.00 MiB**, server cấp phát **448.0 MiB** (4096 cells) → lệch **+0.00 %**.
- **`q8_0`** (`-ctk q8_0 -ctv q8_0 -fa on`): tính **238.00 MiB**, server cấp phát **238.0 MiB** (4096 cells) → lệch **+0.00 %**.

Sai lệch đúng 0 % vì họ Qwen3 dùng GQA tiêu chuẩn trên toàn bộ các tầng, không có tầng linear/hybrid hay sliding window, nên bộ nhớ KV tăng tuyến tính hoàn toàn theo số cell context.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Bố cục B (đặt mốc giờ lên đầu prompt) sẽ phá prefix cache khiến TTFT chậm hơn A nhiều lần; đồng thời kỳ vọng `--cache-reuse 256` sẽ dịch chuyển KV để cứu lại phần khối system + 18 tool dài gần 3k token ở phía sau.

**Kết quả đo** (`Qwen3-0.6B-Q4_K_M.gguf`, `-c 8192`, `-np 1`, 20 lượt sau 1 lượt warm-up):

| Biến thể | TTFT trung vị (ms) | TTFT trung bình (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|---:|
| `A·reuse 0` (khối cố định ở đầu) | **24** | 24.7 | 42.5 | **2990** |
| `B·reuse 0` (giờ ở đầu) | **558** | 603.3 | 3018.5 | **14** |
| `B·reuse 256` (giờ ở đầu + reuse) | **572** | 575.4 | 3018.5 | **14** |

Bố cục B chậm hơn A khoảng **23 lần** (`558 ms` so với `24 ms`) vì gần như toàn bộ ~3.018 token phải prefill lại từ đầu (`cache_n` chỉ còn 14 token mở đầu giống nhau trước mốc giờ). **Dự đoán sai ở nửa sau:** `--cache-reuse 256` hoàn toàn không cứu được B (`cache_n` vẫn là `14`, TTFT `572 ms` thậm chí nhỉnh hơn `558 ms`), do cơ chế reuse trong `llama-server` chỉ tìm đoạn khớp bằng cách bỏ qua phần dư ở đầu *cache cũ*, chứ không nhảy qua token mới đã bị thay đổi ngay đầu prompt mới.

**Thí nghiệm bổ sung `--trim-demo`** (giữ nguyên phần thân ~3k token, chỉ *xóa* ghi chú bàn giao ở đầu prompt thay vì sửa token):
- `reuse 0` (`new: bỏ ghi chú`): TTFT **537 ms**, `prompt_n = 3000`, `cache_n = 3`.
- `reuse 256` (`new: bỏ ghi chú`): TTFT giảm xuống **315 ms**, `prompt_n = 1`, **`cache_n = 3002`**.

Kết quả xác nhận đúng cơ chế: `--cache-reuse` hữu ích khi cắt bớt đầu lịch sử hội thoại, còn để giữ prefix cache qua từng lượt agent thì bắt buộc đặt khối bất biến ở đầu prompt (bố cục A).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

**Ngưỡng gate** (ghi vào `submission/gate.json` lúc `2026-12-08T16:34:36`, trước khi đo lúc `16:47:47`): `max_mean_kld ≤ 0.10`, `min_same_top_pct ≥ 85 %`, `max_vi_drop_pts ≤ 5` điểm %. Lý do: `Qwen3-0.6B` là model rất nhỏ nên chấp nhận sai lệch phân phối KLD tới `0.10` và trùng top-1 từ `85 %`, nhưng không cho phép giảm quá 5 điểm % (tức ~1–2 câu) trên 30 tác vụ vận hành tiếng Việt.

**Kết quả đo** (`llama-bench` lặp `r = 5` lần cho `pp512`/`tg128`; Cửa 1: `llama-perplexity --kl-divergence` 8 chunk × 512 token so với `Qwen3-0.6B-BF16.kld`; Cửa 3: 30 câu `vi_tasks.jsonl`, greedy):

| Bản quant | Kích thước (GiB) | `tg128` (t/s ± std) | `pp512` (t/s ± std) | Mean KLD | Same-top % | PPL ratio | Điểm VN (/30) | So với BF16 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B-BF16` | 1.12 | 124.4 ± 0.2 | 7400 ± 424 | 0.0000 | 100.0 | 1.0000 | 21/30 (70.0%) | 0.0 điểm | **QUA** |
| `Qwen3-0.6B-Q8_0` | 0.60 | **169.8 ± 15.1** | 9080 ± 89 | 0.0009 | 96.9 | 0.9995 | 23/30 (76.7%) | +6.7 điểm | **QUA** |
| `Qwen3-0.6B-Q4_K_M` | 0.37 | **203.7 ± 0.8** | 8800 ± 287 | 0.0576 | 85.8 | 1.0413 | 16/30 (53.3%) | -16.7 điểm | **TRƯỢT** |

**Nhận xét:**
- Quantization **tăng tốc rõ pha decode (`tg128`)**: `124.4 → 169.8 (+36.5%) → 203.7 t/s (+63.7%)`, vì decode bị giới hạn bởi băng thông đọc trọng số (memory-bandwidth bound).
- Pha **prefill (`pp512`)** bị giới hạn bởi tính toán (compute-bound) nên không tăng tuyến tính theo mức nén: `Q4_K_M` (`8800 t/s`) thậm chí không nhanh hơn `Q8_0` (`9080 t/s`) do chi phí giải nén khối lượng tử 4-bit (và `BF16` đạt `7400 ± 424 t/s` với độ dao động lớn hơn).
- `Q4_K_M` vượt sát nút Cửa 1 (`KLD 0.0576`, `top-1 85.8%`) nhưng **trượt nặng Cửa 3** (mất 5 câu so với `BF16`, giảm 16,7 điểm %). `Q8_0` giữ chất lượng gần như nguyên vẹn (`KLD 0.0009`, `top-1 96.9%`, 23/30 câu — chênh +2 câu so với `BF16` nằm trong mức nhiễu của tập 30 câu), giảm gần một nửa dung lượng và tăng tốc decode 36,5%, nên **chọn `Qwen3-0.6B-Q8_0`**.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo open-loop Poisson (`seed = 22`, `burstiness = 1.0`, `n = 20` request/mức, `n_predict = 32`, `ignore_eos = True`, shared prefix đã warm-up vào mọi slot, `-c = 4096 × -np`) trên bản qua gate **`Qwen3-0.6B-Q8_0.gguf`**, với dải rate `0.8, 1.2, 1.6, 2.0, 2.5, 3.2, 4.0, 4.8, 6.4 req/s`. SLO đặt trước: `TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`.

| `-np` | `-c` | Knee (req/s) | p95 TTFT tại knee (s) | Goodput tại knee (req/s) | Goodput max (req/s) | ITL p50 tải nhẹ → tải cao (ms) |
|---:|---:|---:|---:|---:|---:|---|
| **1** | 4096 | **3.2** | 0.85 | **2.89** | 2.89 | **9 → 10 ms** (p95 tối đa 12.8 ms) |
| 2 | 8192 | 2.0 | 1.37 | 1.89 | 1.89 | 13 → 19 ms (p95 tối đa 21.6 ms) |
| 4 | 16384 | 2.0 | 1.54 | 1.69 | 1.69 | 20 → 46 ms (p95 tối đa 61.0 ms) |

Chi tiết đường `p95 TTFT` (giây) theo rate (`*` = hàng chờ đang dài ra, `stable = False`, không được tính là knee):
- **`-np 1`**: `0.8→0.47s`, `1.2→0.47s`, `1.6→0.51s`, `2.0→0.51s`, `2.5→0.58s`, **`3.2→0.85s` (knee)**, `4.0→1.49s*` (hàng chờ dài ra dù p95 < 2s), `4.8→2.64s*`.
- **`-np 2`**: `0.8→0.45s`, `1.2→0.84s`, `1.6→0.79s`, **`2.0→1.37s` (knee)**, `2.5→2.88s`, `3.2→3.16s*`, `4.0→2.70s*`.
- **`-np 4`**: `0.8→0.50s`, `1.2→0.81s`, `1.6→1.23s`, **`2.0→1.54s` (knee)**, `2.5→2.28s*`, `3.2→3.09s*`.

**Đánh đổi khi thêm slot:** Trên laptop này, 1 request đơn lẻ ở `-np 1` chạy rất nhanh (`TTFT 0.03 s`, trọn request `0.29 s`). Khi tăng lên `-np 2` và `-np 4`, thời gian 1 request đơn đã tăng lên `0.66 s` và `0.75 s` (do dung lượng KV gấp 2–4 lần và tranh chấp/chia tài nguyên trên backend Vulkan đa GPU RTX 3050 + Radeon iGPU). Kết quả là thêm slot không giúp tăng thông lượng mà làm **ITL xấu đi rõ rệt** (`9 ms → 13 ms → 20–46 ms`) và **kéo knee tụt từ `3.2` xuống `2.0 req/s`**. Vì vậy **`-np 1`** là cấu hình tối ưu trên máy này.

![Knee](../results/sweep.svg)

## Giới hạn

- **Cỡ model nhỏ hơn đề bài:** Do laptop chỉ có 4 GB VRAM và không có sẵn file `Qwen3-8B-base.kld`, toàn bộ thí nghiệm chạy trên `Qwen3-0.6B` thay vì `Qwen3-8B`. Với 8B, mỗi request sẽ lâu hơn nhiều lần (và phải offload một phần ra RAM hệ thống), nên mức knee thực tế sẽ thấp hơn đáng kể và thứ tự tối ưu của `-np` có thể khác.
- **Độ nhiễu phần cứng laptop & backend Vulkan:** `llama-bench` nhận diện đồng thời hai thiết bị Vulkan (`RTX 3050 Laptop GPU` và `AMD Radeon iGPU`), cùng với việc nhiệt độ/xung nhịp laptop thay đổi trong quá trình đo, gây độ lệch chuẩn cao ở một số phép đo (ví dụ `tg128` của `Q8_0` có `std = 15.1 t/s`, `pp512` của `BF16` có `std = 424 t/s`).
- **Cỡ mẫu nhỏ:** Mỗi mức rate trong Task 4 chỉ có `20` request (`p95` là giá trị lớn thứ 19/20), nên đường cong có hiện tượng răng cưa nhẹ (ví dụ `-np 2` ở `1.2/s` cho `0.84 s` còn `1.6/s` cho `0.79 s`). Cửa 1 chỉ đo trên 8 chunk × 512 token văn bản synthetic LogiX, còn Cửa 3 chỉ gồm 30 câu tiếng Việt nên chỉ phát hiện được chênh lệch lớn (không đủ phân biệt sai khác ±1–2 câu như giữa `Q8_0` và `BF16`).
- **Phạm vi thí nghiệm chưa phủ hết điều kiện production:** Cửa 2 (needle-in-a-haystack ở context dài 16k/32k) chưa đo; Task 4 dùng chung 1 prefix cố định đã warm-up sẵn (`--prefix shared`) và độ dài sinh cố định 32 token (`ignore_eos = True`), nên chưa phản ánh trường hợp nhiều phiên không dùng chung prefix (`--prefix unique`) hoặc tải dồn cực mạnh (`burstiness < 1`).
