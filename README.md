# ICMR QA

Chạy từ thư mục repo với Python 3.10+. Cài thư viện bằng `python -m pip install -r requirements.txt`.

## Cấu hình Vilao

- `VILAO_API_KEY` là API key cá nhân. `VILAO_BASE_URL` mặc định là `https://api.vilao.ai/v1`, gọi endpoint `POST /chat/completions`.
- Bật model `GENERATOR` trong `model.py` cho **P1–P3** (mặc định của repo: `vgpt/gpt-6.2-sol`). Khi nhận checkpoint, dùng đúng model đã tạo ra nó. Bật thêm `chib/deepseek-v4.1-flash` nếu dùng `--verify` để chạy **P1–P6**.
- Đặt `HF_TOKEN` nếu cần quyền tải [SEA1000](https://huggingface.co/datasets/HuyNgo/SEA1000). Cả nhóm dùng cùng phiên bản dữ liệu và seed mặc định `42`.

## Chọn cờ phân công

| Người | Lô | Cờ |
| --- | --- | --- |
| HuyPham | 1 | `--huypham` |
| HuyNguyen | 2 | `--huynguyen` |
| ToanPham | 3 | `--toanpham` |
| HungHoang | 4 | `--hunghoang` |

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

Thay `--huypham` và tên log theo người chạy. Thêm `--verify` sau cờ phân công để xác minh. Mỗi entity có 3 ảnh, cần 9 lượt sinh và tối đa 9 lượt xác minh, chưa tính thử lại. Mặc định chạy tối đa 3 request song song (P1/P2/P3), vẫn theo thứ tự ảnh trong từng prompt. Nếu gặp HTTP 429, thêm `--concurrency 1` hoặc `--concurrency 2` sau cờ phân công.

Log ghi thời gian mỗi lần gọi API và cả entity. Trên Windows, xem thêm `huypham.err.log` để biết lý do lỗi, thời gian chờ thử lại và số ảnh phải hoãn. `--attempts` mặc định là 3; `--timeout` mặc định 240 giây cho kết nối hoặc khoảng chờ dữ liệu, không phải giới hạn cho cả entity.

## Dừng và tiếp tục

Mỗi lần log hiện `saved`, kết quả của một ảnh và một prompt đã được ghi vào `runs/worker-NN/checkpoint.sqlite3`. Nhấn **Ctrl+C một lần** và chờ các request đang chạy kết thúc. Nếu tắt cưỡng bức, lần sau có thể phải gọi lại request chưa ghi xong. Không xóa thư mục worker hoặc chạy hai tiến trình cùng lô trên cùng thư mục.

Chạy lại `python -u generate.py run --huypham` để tiếp tục, kể cả với checkpoint từ phiên bản cũ. Có thể đổi API key, `--concurrency`, `--attempts`, `--timeout` hoặc thêm `--verify`. Nếu P2 hoặc P3 lỗi, các ảnh sau của riêng prompt đó sẽ chờ lần chạy tiếp để tránh trùng mục tiêu.

Khi kết thúc, chương trình xuất `audit.jsonl` và các câu `PASS` vào `pass.jsonl`. Nếu tắt đột ngột, dùng `python generate.py export --huypham` để xuất lại từ SQLite mà không cần dataset hay API key.

## Chuyển máy hoặc bàn giao cùng lô

1. Máy cũ: `python generate.py backup --huypham`. Có thể sao lưu khi đang chạy. Để bàn giao toàn bộ tiến độ, dừng worker rồi sao lưu lần cuối.
2. Gửi file `.sqlite3` mà lệnh in ra trong `runs/backups/`. Git không đồng bộ `runs/`. Không gửi `.env` hay API key. Không chép trực tiếp file SQLite đang được ghi.
3. Máy nhận: dùng cùng dữ liệu, seed, cờ phân công, endpoint, model và prompt. Đặt API key của người nhận rồi chạy `python -u generate.py run --huypham --resume-from "duong-dan-ban-sao.sqlite3"`. Lần sau chỉ cần chạy lại cùng cờ phân công.

Bản sao chỉ bổ sung batch hoặc kết quả xác minh còn thiếu. Nếu hai máy có kết quả khác nhau cho cùng một batch, chương trình hủy toàn bộ lần nhập, không ghi đè. Dùng `--out` khác (đặt trước `run`) để giữ riêng hai bộ kết quả.
