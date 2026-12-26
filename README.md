# ICMR QA

Chạy từ thư mục repo với Python 3.10+. Cài thư viện bằng `python -m pip install -r requirements.txt`.

## Cấu hình Vilao

- `VILAO_API_KEY` là API key cá nhân. `VILAO_BASE_URL` mặc định là `https://api.vilao.ai/v1`, gọi endpoint `POST /chat/completions`.
- Bật model `vgpt/gpt-6.2-sol` cho **P1–P3**. Bật thêm `chib/deepseek-v4.1-flash` nếu dùng `--verify` để chạy **P1–P6**.
- Đặt `HF_TOKEN` nếu cần quyền tải [SEA1000](https://huggingface.co/datasets/HuyNgo/SEA1000). Cả nhóm dùng cùng phiên bản dữ liệu và seed mặc định `42`.

## Chọn cờ phân công

| Người | Lô | Cờ |
| --- | --- | --- |
| HuyPham | 1 | `--huypham` |
| HuyNguyen | 2 | `--huynguyen` |
| ToanPham | 3 | `--toanpham` |
| HungHoang | 4 | `--hunghoang` |
| HuyNgo | 5 | `--huyngo` |

## Chạy nền

**Linux / macOS**

```bash
export VILAO_API_KEY='YOUR_API_KEY'
export VILAO_BASE_URL='https://api.vilao.ai/v1'
nohup python -u generate.py run --huypham > huypham.log 2>&1 &
tail -f huypham.log
```

**Windows PowerShell**

```powershell
$env:VILAO_API_KEY = 'YOUR_API_KEY'
$env:VILAO_BASE_URL = 'https://api.vilao.ai/v1'
Start-Process python -ArgumentList '-u','generate.py','run','--huypham' -WindowStyle Hidden `
  -RedirectStandardOutput 'huypham.log' -RedirectStandardError 'huypham.err.log'
Get-Content -Wait huypham.log
```

Thay `--huypham` và tên log theo người chạy. Thêm `--verify` sau cờ phân công để xác minh. Chạy lại cùng cờ để tiếp tục từ checkpoint. Kết quả nằm trong `runs/worker-NN/audit.jsonl`. Các câu được xác minh `PASS` nằm trong `pass.jsonl` cùng thư mục.
