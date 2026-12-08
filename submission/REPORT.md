# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: NguyenTrungAnh-2A202603413 (1 người) · Máy: Intel i5-12400F, 32 GB RAM, NVIDIA RTX 5060 8 GB, Windows 11 · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254), backend Vulkan
Model: Qwen3-8B (Q4_K_M, Q8_0; base logits từ BF16) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama.cpp (Vulkan) với **Qwen3-8B-Q4_K_M, `-np 2`**: knee **2,0 req/s** dưới SLO (p95 TTFT 1,53 s, ITL p50 18 ms), goodput 1,82 req/s. `-np 1` có cùng knee 2,0 trên lưới rate này nhưng goodput thấp hơn (1,65 req/s) và p95 sát SLO hơn (1,67 s); `-np 2` còn chịu được 2,5 req/s với p95 2,01 s, chỉ vượt SLO 10 ms. Q4_K_M **qua gate** (mean KLD 0,0126, 90,4 % trùng token đầu, 24/30 task tiếng Việt, không thấp hơn Q8_0).
Không dùng Q8_0 trên máy này: 8,1 GiB không vừa 8 GB VRAM, decode chỉ 6,7 token/s. Không dùng `-np 4`: KV phình làm llama.cpp đẩy 5/37 layer xuống CPU, ITL tăng 5–10 lần và vượt SLO 100 ms.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q4_K_M.gguf | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2,0 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | mặc định của đề |

## 1 · KV calculator

Công thức: `bytes/token = 2 (K và V) × num_hidden_layers × num_key_value_heads × head_dim × bytes/phần tử` (f16 = 2 byte).

| Config | layers | kv_heads | head_dim | B/token (f16) | MiB @ -c 4096 |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114 688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114 688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147 456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147 456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163 840 | 640 |

So với llama-server (`-v`, `-c 4096`, Qwen3-8B-Q4_K_M): f16 tính 576,0 MiB, server cấp 576,0 MiB; q8_0 tính 306,0 MiB, server cấp 306,0 MiB. **Lệch 0,00 %** ở cả hai, vì llama.cpp cấp đúng `-c` ô cho mỗi layer, không làm tròn thêm. (q8_0: 34 byte cho mỗi khối 32 phần tử ⇒ 1,0625 byte/phần tử.)

## 2 · Thứ tự prompt

Dự đoán: **không ghi trước khi đo**. Phần này đã chạy trước khi nhóm kịp viết dự đoán, nên không nhận là đã đoán trước.

| Biến thể | TTFT trung vị | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|
| A · reuse 0 (giờ ở cuối) | 56 ms | 42 | 2 990 |
| B · reuse 0 (giờ ở đầu) | 1 180 ms | 3 018 | 14 |
| B · reuse 256 | 1 180 ms | 3 018 | 14 |

Đặt giờ ở đầu làm TTFT tăng khoảng 21 lần: chỉ ~14 token đầu khớp cache, mọi token sau chỗ giờ đổi phải tính lại. `--cache-reuse 256` không đổi gì, vì vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới trong prompt. Thí nghiệm `--trim-demo` cho thấy reuse chỉ có tác dụng khi prompt mới *bỏ bớt* một đoạn: với reuse 256, prompt_n là 1 và cache_n là 3 002 (651 ms); với reuse 0, prompt_n là 3 000 (1 240 ms).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,05 · trùng token đầu ≥ 90 % · điểm tiếng Việt giảm ≤ 5 điểm so với Q8_0. Lý do: Q4 chỉ được ship nếu phân phối gần bản 16 bit và trên việc LogiX thật thì không kém rõ rệt.

| Model | GiB | tg128 t/s (5 lần) | pp512 t/s | mean KLD | KLD p99 | same-top % | PPL Q/base | VN | Gate |
|---|---|---|---|---|---|---|---|---|---|
| Q4_K_M | 4,68 | 74,1 ± 0,2 | 3 164 ± 15 | 0,0126 | 0,157 | 90,4 | 1,013 | 24/30 (80 %) | QUA |
| Q8_0 | 8,11 | 6,7 ± 0,2 | 907 ± 26 | 0,0006 | 0,004 | 94,8 | 1,001 | 23/30 (76,7 %) | QUA |

Base logits tự tính từ Qwen3-8B-BF16 (8 chunk × 512 token, cùng `-c` cho mọi bản). Cửa 2 (context dài) chưa chạy.

Trên máy này, số tốc độ **không** đo được tác động thuần của quant. Q8_0 lớn hơn VRAM, nên `llama-bench -fitt 1024` (cùng biên 1 GiB như llama-server) đẩy một phần layer xuống CPU, chạy qua PCIe/RAM. Vì vậy Q8_0 chậm cả prefill (÷3,5) lẫn decode (÷11). Đó là tác động của việc tràn VRAM, không phải của bản quant. Nhận định trong đề (quant chỉ tăng tốc decode) chỉ kiểm được trên máy mà cả hai bản đều nằm gọn trên một thiết bị.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Tải open-loop Poisson, 20 request mỗi mức, rate 0,25 / 0,5 / 1 / 1,5 / 2 / 2,5 / 3 / 4 req/s, cùng seed 22, `n_predict` 32 với `ignore_eos`, prefix dùng chung, `-c = 4096 × -np`, warm-up mọi slot trước khi đo.

| -np | knee (req/s) | p95 TTFT tại knee | goodput tại knee (req/s) | ITL p50 |
|---|---|---|---|---|
| 1 | 2,0 | 1,67 s | 1,65 | 15 ms |
| 2 | **2,0** | 1,53 s | 1,82 | 16–18 ms |
| 4 | 0,5 | 0,66 s | 0,19 | 76–152 ms |

p95 TTFT theo rate: `-np 1` vỡ ở 2,5 req/s (2,75 s, hàng chờ dài ra); `-np 2` vượt sát nút ở 2,5 req/s (2,01 s) và vỡ hẳn ở 3,0 (2,82 s); `-np 4` vỡ ở 1,0 req/s (6,6 s).

Giá của việc thêm slot là ITL. Từ 1 lên 2 slot, ITL tăng 15 → 18 ms và goodput tăng 10 %. Lên 4 slot, KV ở `-c 16384` cộng trọng số vượt 7,1 GiB VRAM trống: log fit của llama.cpp (chạy `-v`) cho thấy chỉ còn 32/37 layer trên GPU, ITL lên 114–152 ms, vượt SLO 100 ms ngay khi tải nhẹ. Knee 0,5 của `-np 4` chỉ xét TTFT; nếu tính cả ITL thì goodput gần như bằng 0. Ở đây giới hạn là VRAM chứ không phải compute. Một lượt chạy nháp có `-np 8` cho ITL khoảng 0,55 s; lượt đó không nằm trong `results/`.

![Knee](../results/sweep.svg)

## Giới hạn

- Máy chạy Windows có app khác mở. Một lượt sweep nháp có đợt khựng 1–3 s ở `-np 2` dù cache vẫn khớp; các lượt sau không còn. Giữa các lượt, knee của `-np 2` dao động 2,0–2,47 req/s tuỳ lưới rate, nên khoảng cách giữa `-np 1` và `-np 2` nhỏ hơn độ phân giải của lưới.
- Sweep chỉ chạy 1 lượt, 20 request mỗi mức: p95 của 20 mẫu thực chất là request chậm thứ 2.
- Tốc độ Q8_0 phản ánh việc tràn VRAM 8 GB của RTX 5060, không áp dụng cho máy có ≥ 12 GB VRAM hay Mac bộ nhớ hợp nhất.
- KLD chỉ dùng 8 chunk × 512 token văn bản; 30 task tiếng Việt cho mỗi câu đúng/sai ≈ 3,3 điểm, nên chênh 1 câu giữa Q4 và Q8 là nhiễu.
- Cửa 2 (needle ở context dài) chưa đo: phải đo trước khi ship thật.
- Dự đoán cho task 2 không được ghi trước khi đo.
- Starter được sửa để chạy trên Windows (`servekit/server.py`: tìm `.exe`, dừng server bằng `terminate()`) và thêm `--bench-extra` cho `steps/3_quant.py` (dùng `-fitt 1024`).
