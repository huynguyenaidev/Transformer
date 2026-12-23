# Transformer

Link Repo hiện tại: https://github.com/huynguyenaidev/Transformer

Repo trước đó đã làm về Transformer trước tháng 12: https://github.com/huynguyenaidev/DATH-GROUP1-TVL

So sánh hiệu năng giữa **LSTM thuần**, **LSTM + Attention** và **Transformer** bằng PyTorch, kèm báo cáo phân tích sâu kiến trúc Transformer.

## Cấu trúc dự án

```text
Transformer/
├── docs/                      # Paper tham khảo
├── report/                    # Báo cáo LaTeX
│   └── Graphics/              # Xuất biểu đồ/attention heatmap trực tiếp vào đây
├── configs/                   # Cấu hình hyperparameter riêng cho từng model
│   ├── lstm.yaml
│   ├── lstm_attn.yaml
│   └── transformer.yaml
├── data/                      # Dữ liệu (nên thêm vào .gitignore)
│   ├── raw/
│   └── processed/
├── src/
│   ├── data/
│   │   ├── dataset.py         # PyTorch Dataset & DataLoader
│   │   ├── vocab.py           # Tokenizer / Vocabulary (nếu làm bài toán NLP)
│   │   └── preprocessing.py   # Làm sạch
│   │
│   ├── models/
│   │   ├── __init__.py        # Factory function: build_model(config)
│   │   ├── lstm.py            # LSTM thuần (encoder-decoder hoặc classifier/regressor)
│   │   ├── lstm_attention.py  # LSTM + Bahdanau / Luong Attention
│   │   └── transformer/       # Tách nhỏ để dễ phân tích & viết ablation trong report
│   │       ├── __init__.py
│   │       ├── embeddings.py  # Token Embedding + Positional Encoding (Sinusoidal / Learned)
│   │       ├── attention.py   # Scaled Dot-Product Attention & Multi-Head Attention
│   │       ├── layers.py      # FFN, EncoderLayer, DecoderLayer, Masking helpers
│   │       └── model.py       # Lắp ráp thành class Transformer hoàn chỉnh
│   │
│   ├── training/
│   │   ├── trainer.py         # Vòng lặp train/val dùng chung cho cả 3 model
│   │   ├── scheduler.py       # Warmup / Noam scheduler (quan trọng với Transformer)
│   │   └── early_stopping.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py         # BLEU / Accuracy / F1 / RMSE... tùy bài toán
│   │   ├── evaluator.py       # Evaluate trên tập test + đo tốc độ inference, số tham số
│   │   └── visualize.py       # Vẽ loss curve, so sánh model, Attention Heatmap
│   │
│   └── utils/
│       ├── seed.py            # Cố định random seed
│       ├── logger.py          # Ghi log CSV / TensorBoard / JSON
│       └── checkpoint.py      # Lưu & nạp model tốt nhất
│
├── notebooks/                 # Jupyter notebooks cho EDA, trực quan hóa & phân tích kết quả
│   └── eda_multi30k.ipynb     # Khám phá & trực quan hóa dữ liệu Multi30k
├── scripts/                   # Entry points để chạy thí nghiệm
│   ├── train.py               # python scripts/train.py --config configs/transformer.yaml
│   ├── evaluate.py            # Chạy đánh giá & xuất bảng so sánh
│   ├── compare.py             # Tổng hợp kết quả 3 model ra CSV + biểu đồ
│   └── analyze_transformer.py # Ablation study & visualize attention / positional encoding
│
├── outputs/                   # (gitignore) Lưu checkpoint, log, predictions theo từng run
│   ├── lstm/
│   ├── lstm_attn/
│   └── transformer/
│
├── requirements.txt
└── README.md
```

## Hướng dẫn chạy

### 1. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### 2. Huấn luyện 3 mô hình

```bash
# LSTM thuần
python scripts/train.py --config configs/lstm.yaml

# LSTM + Attention
python scripts/train.py --config configs/lstm_attn.yaml

# Transformer
python scripts/train.py --config configs/transformer.yaml
```

Tùy chọn hữu ích khi huấn luyện:

```bash
# Tiếp tục train từ checkpoint gần nhất (ví dụ bị gián đoạn)
python scripts/train.py --config configs/transformer.yaml --resume outputs/transformer/last.pt

# Chỉ định thiết bị hoặc bật TensorBoard / build lại vocab
python scripts/train.py --config configs/transformer.yaml --device cuda --use-tensorboard --overwrite-vocabs
```

### 3. Đánh giá trên tập test

```bash
# LSTM thuần
python scripts/evaluate.py --config configs/lstm.yaml --split test

# LSTM + Attention
python scripts/evaluate.py --config configs/lstm_attn.yaml --split test

# Transformer
python scripts/evaluate.py --config configs/transformer.yaml --split test
```

Có thể ghi đè chiến lược giải mã bằng `--beam-size` (ví dụ `--beam-size 1` cho Greedy Search nhanh hơn, mặc định đọc từ config `beam_size: 4`).

### 4. Tổng hợp & vẽ biểu đồ so sánh 3 mô hình

```bash
python scripts/compare.py --split test
```

Kết quả được xuất ra `outputs/comparison_test.csv` và 3 biểu đồ trong `report/Graphics/`:
- `loss_curves.png`
- `model_comparison.png`
- `bleu_by_length.png`

### 5. Phân tích chuyên sâu Transformer (Attention, Positional Encoding & Ablation Study)

```bash
# Vẽ Positional Encoding & Attention Heatmaps (Cross-Attention, Encoder Self-Attention, Multi-Head Grid)
python scripts/analyze_transformer.py --config configs/transformer.yaml

# Chạy thêm Ablation Study (pe_learned, pe_none, post_norm, heads_1)
python scripts/analyze_transformer.py --config configs/transformer.yaml --run-ablation
```

Biểu đồ được lưu vào `report/Graphics/`:
- `transformer_positional_encoding.png`
- `transformer_cross_attention.png`
- `transformer_encoder_self_attention.png`
- `transformer_multihead_attention.png`
- `transformer_ablation.png` và `transformer_ablation_loss_curves.png` (kèm bảng `outputs/ablation_transformer.csv` khi bật `--run-ablation`)

## Ghi chú thiết kế

- **Tách riêng `src/models/transformer/`**: Ánh xạ 1-1 với từng thành phần lý thuyết (*Positional Encoding*, *Scaled Dot-Product Attention*, *Multi-Head Attention*, *Masking*, *FFN*), thuận tiện viết báo cáo và chạy ablation study.
- **Tùy chọn `return_attention=True`**: Nên hỗ trợ trong `attention.py` và `lstm_attention.py` để trích xuất attention weights vẽ heatmap vào `report/Graphics/`.
- **Dùng chung `trainer.py` + `configs/*.yaml`**: Đảm bảo so sánh công bằng giữa cả 3 mô hình trên cùng `Dataset`, `DataLoader`, random seed, metric và logging.
- **Phân tích mở rộng cho báo cáo**: Theo dõi thêm số tham số (`trainable params`), thời gian train/epoch, tốc độ inference, VRAM và hiệu năng theo độ dài chuỗi đầu vào.
