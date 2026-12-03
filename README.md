# Phát hiện văn bản do mô hình ngôn ngữ lớn sinh ra trên quy mô lớn, có khả năng chống tấn công

Đồ án cuối kỳ môn **Công nghệ dữ liệu lớn (IE212)** · Nguyễn Thanh Sơn (24540022), Huỳnh Ngọc Tài (24540023)

Hệ thống phân loại văn bản tiếng Anh do **người** hay do **mô hình ngôn ngữ lớn (LLM)** viết, xây trên **Apache Spark (PySpark)** chạy trên Google Colab, đánh giá trên benchmark [RAID](https://github.com/liamdugan/raid) (ACL 2024) với 11 kiểu tấn công né máy dò.

- Mô hình chính: TF-IDF (từ đơn + cặp từ, HashingTF 2×2¹⁸) → Logistic Regression có trọng số lớp, Spark ML.
- Phòng thủ: chuẩn hóa ký tự (xóa ký tự vô hình, đổi ký tự giả dạng về Latin, gom khoảng trắng, chữ thường) bằng hàm gốc của Spark.
- So sánh: Naive Bayes (Spark) và RoBERTa tinh chỉnh (PyTorch, GPU).
- Ngưỡng vận hành chọn trên validation sao cho chỉ 5% văn bản người bị báo nhầm; tập test chỉ dùng để báo cáo.

## Kết quả chính

| Thí nghiệm | Kết quả |
|---|---|
| E1 · văn bản sạch (3 seed) | LR: AUROC 0,906; phát hiện 71,7% văn bản AI; báo nhầm 6,3% văn bản người |
| E2 · 11 tấn công RAID | Homoglyph AUROC 0,508 → 0,907 và zero-width 0,537 → 0,920 nhờ chuẩn hóa; paraphrase giảm tỷ lệ phát hiện 0,73 → 0,48 |
| E2b · chuẩn hóa v2 | Thêm chữ HOA Hy Lạp: báo nhầm khi bị homoglyph 0,082 → 0,060 |
| E3 · LLM chưa thấy | Chênh đã thấy / chưa thấy ≤ 0,015 AUROC; chênh chat / base 0,12–0,14 |
| E4, E4b · so sánh mô hình | LR 0,913 · Naive Bayes 0,877 (nhanh hơn 2,6×) · RoBERTa 0,997 |
| E4c · RoBERTa + chuẩn hóa | AUROC ≥ 0,904 trên cả 11 kiểu tấn công; giảm ~5 điểm % tỷ lệ phát hiện trên văn bản sạch |
| E5 · quy mô | ≈ 153 s + 3,8 s / 1.000 dòng; Parquet đọc nhanh hơn CSV 2,5–56× |

Bảng và hình đầy đủ trong [`results/`](results/); nhật ký mọi lần chạy trong [`results/runs.csv`](results/runs.csv).

## Dữ liệu

| Dữ liệu | Nguồn / nơi lưu | Kích thước |
|---|---|---|
| RAID gốc, văn bản sạch (`train_none.csv`) | tải tự động từ `dataset.raid-bench.xyz` (xem `src/aitext/config.py`) | ~800 MB, 467.985 dòng |
| RAID gốc, có tấn công (`train.csv`) | như trên | ~11,8 GB |
| Dữ liệu đã xử lý (Parquet) | Google Drive `AI-Text-Project/data/parquet/` | train 58.987 · val 6.851 · test 15.840 · tấn công ~37.000 |
| Mô hình LR và ngưỡng | Google Drive `AI-Text-Project/models/` (`lr_base`, `lr_def`, `lr_def_v2`, `thresholds.json`) | |

**Dữ liệu đã xử lý, mô hình và kết quả:** [thư mục Google Drive `AI-Text-Project`](https://drive.google.com/drive/folders/1l4a_XusiLnBe3Ib0H22e1E8djbDSkhiN?usp=sharing) (quyền xem).

Dữ liệu gốc quá lớn để đưa lên GitHub. Notebook `01_data_prep` tải RAID, gán nhãn, chia tập theo `source_id` (băm, cố định nên chạy lại cho kết quả giống hệt) và ghi Parquet lên Drive.

## Cấu trúc kho

```
src/aitext/     config · spark_utils · data · textops · models · evaluate · demo
notebooks/      01_data_prep · E1–E5 · E2b · E4b · E4c · 00_quick_demo
results/        bảng (T*.csv, *_notes.md), hình (figures/F*.png), runs.csv
docs/           figure_list.md (mã bảng/hình của từng thí nghiệm) · report_outline.md
```

## Chạy lại

1. Chuẩn bị thư mục `AI-Text-Project` trong My Drive, theo một trong hai cách:
   - **Dùng dữ liệu và mô hình có sẵn** (đủ để chạy demo và đọc kết quả): mở [link Drive](https://drive.google.com/drive/folders/1l4a_XusiLnBe3Ib0H22e1E8djbDSkhiN?usp=sharing), chọn **Organize → Add shortcut → My Drive**, giữ tên `AI-Text-Project`. Link chỉ có quyền xem nên các notebook ghi kết quả (E1–E5) sẽ báo lỗi quyền ghi.
   - **Chạy lại từ đầu:** tạo thư mục trống `AI-Text-Project` trong My Drive rồi chạy `01_data_prep` trước.
2. Trong Colab: **File → Open notebook → GitHub**, nhập `thanhsonnguyen-gif/ai-text-detection`, mở notebook cần chạy rồi **Runtime → Run all**. Ô BOOTSTRAP đầu notebook tự gắn Drive, tải mã, cài thư viện và khởi tạo Spark.
3. Chạy theo thứ tự:

| Notebook | Phần cứng | Thời gian tham khảo | Tạo ra |
|---|---|---|---|
| `01_data_prep` | CPU | ~25 phút + ~1 giờ tải tệp tấn công | `data/parquet/` |
| `E1_baseline` | CPU | ~60 phút | mô hình, `thresholds.json`, T5.1–T5.3b |
| `E2_robustness`, `E2b_normalize_v2` | CPU | ~15 phút mỗi notebook | T5.4, T5.4b, F5.5, T5.7 |
| `E3_generalization`, `E4_model_compare` | CPU | ~10–15 phút | T5.5, T5.5b, T5.6, T5.6a |
| `E4b_roberta`, `E4c_roberta_norm` | **GPU T4** | ~10 / ~30 phút | T5.6b–T5.6e, F5.6 |
| `E5_scaling` | CPU | ~60 phút | T4.2, T4.3 |
| `00_quick_demo` | CPU | ~3 phút | giao diện Gradio (cần E1 trước) |

`E3`, `E4`, `E5` chỉ cần `01`; `E2`, `E2b` và demo cần mô hình của `E1`.

## Demo

Mở `notebooks/00_quick_demo.ipynb`, Run all, bấm vào đường dẫn `https://….gradio.live` ở ô cuối. Dán văn bản, bấm **Chấm điểm**; hoặc chọn kiểu tấn công, bấm **Tấn công văn bản này** rồi chấm lại để so mô hình có và không có chuẩn hóa.

## Tham khảo

Dugan và cộng sự, *RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors*, ACL 2024 · [arxiv.org/abs/2405.07940](https://arxiv.org/abs/2405.07940)
