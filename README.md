# Day 16 · Đề B · Nhóm 03273 · Tìm tình huống hiếm từ mô tả

**Tình huống:** một người đang đi trên đường hoặc vỉa hè và tự cầm một chiếc ô.
**Kho:** 100 ảnh COCO val2017 · **K = 10** · **Đơn vị đếm:** ảnh.

## Khung báo cáo nộp bài

### Vấn đề và nghiên cứu

**Phạm vi.** Nhóm nghiệp vụ cần tìm "người đi trên đường và tự cầm ô" trong một kho ảnh. Đây là tình huống hiếm: ảnh có ô chỉ chiếm phần nhỏ, và nhiều ảnh có ô vẫn sai tình huống (ô bãi biển, ô che bàn, người ngồi hoặc đứng trong nhà).

**Câu hỏi nghiên cứu.** Tìm theo tên lớp (metadata từ phát hiện vật thể) có đủ không? Có thể tìm đúng hơn nếu tách mô tả thành các tiêu chí nhỏ và kiểm từng tiêu chí không?

**Giả thuyết.** Cách tìm theo tên lớp chỉ biết "có người" và "có ô", không biết ô có đang được cầm hay không, nên sẽ lẫn ảnh sai. Cách tách mô tả thành tiêu chí và kiểm từng tiêu chí sẽ đạt precision@10 cao hơn.

**Tài liệu kỹ thuật đã đọc.**
- Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), cho phần so khớp ảnh với câu mô tả (zero-shot).
- Lin et al. (2014), *Microsoft COCO: Common Objects in Context*, cho nguồn dữ liệu và cách gán nhãn.
- Tài liệu Ultralytics YOLO11, cho phát hiện vật thể (người, ô, xe, đèn giao thông).

**Lý do chọn phương pháp.** Mô tả "người cầm ô trên đường" gồm nhiều ý, nên nhóm tách thành 4 tiêu chí (C1–C4, xem mục "Đối chứng và kết quả"):
- **C1 và C2** dựa trên hình học hộp bao của YOLO. YOLO cho biết vị trí người và ô, nên kiểm được ô có nằm trên hoặc gần người không.
- **C3 và C4** là bối cảnh và hành động, khó biểu diễn bằng tên lớp nên dùng CLIP zero-shot với câu mô tả.

Cách này giải thích được vì sao một ảnh bị loại (tiêu chí nào trượt), điều mà một điểm tương đồng duy nhất không làm được.

### Dữ liệu và quyền sử dụng

**Nguồn và lý do chọn.** COCO 2017 val (`val2017`) là bộ dữ liệu công khai, có lớp `person` và `umbrella`, đủ để dựng kho có cả ảnh đúng lẫn ảnh gây nhiễu.

**Cách dựng kho (chốt trước khi tìm).** Dùng `random.Random(42)` chọn 100 ảnh: **35 ảnh có person và umbrella** và **65 ảnh có person nhưng không có umbrella**. Nhãn COCO chỉ dùng để dựng kho, **không** dùng để xếp hạng hay xác minh. Cả hai cách tìm chạy trên cùng 100 ảnh, cùng K = 10. Tên kho: `coco-val2017-person-umbrella-100img-seed42-a8814a0c2619`. Toàn bộ 100 ảnh có `role=pool`; không có tập huấn luyện vì không huấn luyện mô hình nào.

**Số mẫu và số cảnh.** 100 ảnh. COCO không có mã cảnh nên mỗi ảnh được gán `group_id` riêng (`coco-img-<id>`), tức coi mỗi ảnh là một cảnh độc lập. Đây là giả định, chưa được kiểm chứng. Ở mỗi cách, 10 ảnh được chọn thuộc 10 nhóm khác nhau (`results.csv`, cột `distinct_scenes`).

**Quyền sử dụng.**
- Ảnh: giấy phép Flickr của từng ảnh, ghi trong cột `license_ref` của `data_manifest.csv`. Gồm các loại CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA, CC BY-ND, CC BY-NC-ND và một ảnh "No known copyright restrictions".
- Nhãn COCO: CC BY 4.0.
- Mô hình: YOLO11s của Ultralytics (giấy phép AGPL-3.0, dùng cho mục đích học tập) và CLIP `openai/clip-vit-base-patch32` (giấy phép MIT).
- Mục đích dùng: học tập, phi thương mại, trong lab (`approved_use`).
- Chia sẻ: `share_allowed=no` cho cả 100 ảnh, nên bài nộp chỉ ghi mã ảnh và đường dẫn nguồn, không đăng lại ảnh gốc.

**Giới hạn.**
1. Kho được dựng có chủ đích (35% ảnh có ô), nên precision@10 **không phản ánh** tỷ lệ trong kho thực.
2. Chỉ 100 ảnh và K = 10, nên một ảnh sai làm đổi 10 điểm phần trăm.
3. COCO có thể nằm trong dữ liệu huấn luyện của YOLO và CLIP (nguy cơ rò rỉ), nên kết quả không đại diện cho dữ liệu hoàn toàn mới.
4. Không có mã cảnh thật nên chưa kiểm được các ảnh gần trùng.

### Cài đặt và chạy lại

- **Môi trường:** Google Colab, Python 3. Thư viện: `ultralytics` (mô hình `yolo11s.pt`, ngưỡng tin cậy conf ≥ 0.25), `transformers` và `torch` (CLIP `openai/clip-vit-base-patch32`), `pandas`. `[NHÓM ĐIỀN: số phiên bản in từ lệnh pip show ultralytics transformers torch]`
- **Thứ tự chạy (tên ô theo notebook của nhóm):**
  1. Dựng kho 100 ảnh (`random.Random(42)`) và ghi `evidence/pool.csv`, `data_manifest.csv`.
  2. Chạy YOLO trên 100 ảnh, ghi `evidence/yolo_prelabels.csv`, `evidence/yolo_labels/` và `evidence/metadata.csv`.
  3. Baseline: lọc ảnh có `person` và `umbrella` từ metadata YOLO, xếp theo `min(conf)`, lấy 10 ảnh đầu.
  4. Proposed: tính C1–C4 và điểm cho từng ảnh, ghi `evidence/proposed_scores.csv`, lấy 10 ảnh điểm cao nhất.
  5. Xem từng ảnh được chọn, ghi `evidence/review_sheet.csv`, rồi tổng hợp vào `evidence/selected.csv` và `evidence/results.csv`.
- **Bước chạy lại khi demo:** mở `evidence/proposed_scores.csv`, sắp xếp giảm dần theo cột `score`, lấy 10 dòng đầu. Danh sách này phải trùng `method=proposed` trong `evidence/selected.csv`. Hai cách tìm đều tất định nên `seed` bằng `null`; hạt giống 42 chỉ dùng để dựng kho.

### Đối chứng và kết quả

**Quy tắc xác minh (áp dụng cho mọi ảnh).** Ảnh đúng khi thỏa cả bốn tiêu chí:
- **C1:** có ít nhất một người nhìn rõ.
- **C2:** có một chiếc ô do chính người đó cầm hoặc che trên đầu (không phải ô che bàn, ô bãi biển cắm cố định).
- **C3:** bối cảnh là đường phố, vỉa hè hoặc lối đi ngoài trời (không phải bãi biển, sân, quán, trong nhà).
- **C4:** người đó đang đi hoặc đứng trên đường (không ngồi, không nằm).

**Đối chứng và điều kiện so sánh.**
- **Baseline:** lọc metadata từ YOLO (có `person` và `umbrella`, conf ≥ 0.25), xếp theo `min(conf)`.
- **Proposed:** tách mô tả thành C1–C4: hình học YOLO (người cầm ô) cho C1, C2 và CLIP zero-shot cho C3, C4, xếp theo điểm (`n_pass` rồi `score`).
- Hai cách dùng cùng kho 100 ảnh, cùng K = 10, cùng người xem và cùng quy tắc xác minh. Ảnh xuất hiện ở cả hai danh sách (6 ảnh) dùng chung một kết quả xác minh.

**Kết quả (`evidence/results.csv`, `evidence/selected.csv`).**

| Cách | Số ảnh đúng | K | precision@10 | Số cảnh khác nhau |
| --- | --- | --- | --- | --- |
| Baseline (lọc tên lớp) | 7 | 10 | **7/10 (70%)** | 10 |
| Proposed (tiêu chí C1–C4) | 8 | 10 | **8/10 (80%)** | 10 |

Chênh lệch: **+10 điểm phần trăm**, tức 1 ảnh trên 10.

**Kết quả theo thứ hạng (để đọc đúng chênh lệch).**
- Trong kho chỉ có **7 ảnh thỏa cả 4 tiêu chí** theo điểm (`n_pass = 4`). Proposed xếp đúng cả 7 ảnh này ở hạng 1–7, và cả 7 đều được xác minh là đúng (precision@7 = 7/7).
- Ba vị trí còn lại (hạng 8–10) buộc phải lấy ảnh chỉ thỏa 3 tiêu chí; trong đó có 1 ảnh đúng (`coco-7088`) và 2 ảnh sai (`coco-488592`, `coco-121417`).
- Baseline, trong 7 ảnh đầu, có 5 ảnh đúng (5/7).

**Bằng chứng.** `evidence/selected.csv` (danh sách và `verified` từng ảnh), `evidence/review_sheet.csv` (kết quả xem từng ảnh, cột `note`), `evidence/proposed_scores.csv` (điểm C1–C4 từng ảnh), `evidence/results.csv` (tổng hợp), `evidence/metadata.csv` và `evidence/yolo_prelabels.csv` (đầu ra YOLO).

**Kết luận.** Cách tách tiêu chí cho precision@10 cao hơn baseline 1 ảnh, nhưng chênh lệch nhỏ với K = 10 trên một kho dựng sẵn, nên chỉ coi là **kết quả sơ bộ**, chưa đủ để khẳng định chắc chắn một cách tốt hơn.

### Phân tích lỗi và bước tiếp theo

**Các ca sai.** Baseline sai 3 ảnh (`coco-121417`, `coco-143961`, `coco-339823`), proposed sai 2 ảnh (`coco-488592`, `coco-121417`). Điểm từng tiêu chí trong `proposed_scores.csv` gợi ý nguyên nhân:

| Ảnh | Cách sai | Tiêu chí điểm thấp | Điểm | Nguyên nhân dự kiến `[NHÓM XÁC NHẬN BẰNG MẮT]` |
| --- | --- | --- | --- | --- |
| `coco-121417` | baseline, proposed | C4 | 0,11 | Có 11 người và 1 ô, nhưng người không đi hoặc đứng trên đường đúng nghĩa (ví dụ đang ngồi hoặc đứng thành nhóm) |
| `coco-488592` | proposed | C3 | 0,33 | Bối cảnh không rõ là đường phố (có 4 xe nhưng CLIP chấm "đường" thấp) |
| `coco-339823` | baseline | C3, C4 | 0,07 / 0,28 | Có 1 người và 1 ô (YOLO nhận đúng) nhưng không phải cảnh đi trên đường |
| `coco-143961` | baseline | C3, C4 | 0,01 / 0,00 | Đám đông 16 người ở nơi không phải đường phố (có bàn hoặc bãi) |

**Ca sai điển hình để giải thích khi demo: `coco-121417`.** Cả hai cách đều chọn ảnh này. YOLO thấy có người và ô nên baseline chọn; ở proposed ảnh qua C1, C2, C3 nhưng điểm C4 chỉ 0,11, và nó vẫn lọt vào top 10 chỉ vì kho không còn đủ ảnh thỏa cả 4 tiêu chí.

**Giới hạn của phương pháp.**
1. K = 10 lớn hơn số ảnh thỏa cả 4 tiêu chí (7), nên các vị trí cuối buộc lấy ảnh thỏa 3 tiêu chí và có thể sai.
2. C3 và C4 phụ thuộc điểm CLIP zero-shot, vốn nhạy với cách viết câu mô tả. Cảnh đông người làm điểm "một người đang đi" kém ổn định.
3. Ngưỡng và trọng số dùng để tính `score` do nhóm chọn thủ công, chưa được kiểm trên tập tách riêng.
4. Kho nhỏ, dựng sẵn.

**Cách xử lý và kiểm chứng tiếp.**
- Đặt K = 7 hoặc cho phép trả về ít hơn K kết quả khi không đủ ảnh thỏa cả 4 tiêu chí.
- Thêm quy tắc hình học chặt hơn: hộp ô nằm phía trên hộp của đúng người đó, không chỉ chồng lấn.
- Thử nhiều câu mô tả CLIP khác nhau và so sánh độ ổn định của thứ hạng.
- Kiểm trên một kho khác (ảnh COCO train hoặc KITTI, BDD100K) và kho không dựng sẵn, với K lớn hơn, rồi mới kết luận.

### Demo và đóng góp

- **Đóng góp từng thành viên:**
  - Trần Đức Kỳ và Nguyễn Văn Nhất: dựng kho 100 ảnh, kiểm quyền sử dụng, hoàn thiện `data_manifest.csv` và `submission.json`.
  - Nguyễn Văn Nhất: chạy YOLO gán nhãn trước, tạo `metadata.csv` và cách baseline.
  - Nguyễn Ngọc Đồng, Đặng Thu Thúy: viết tiêu chí C1–C4 và cách proposed (YOLO hình học + CLIP), tạo `proposed_scores.csv`.
  - Đặng Thu Thúy, Trần Đức Kỳ, Nguyễn Văn Nhất, Nguyễn Ngọc Đồng: xem từng ảnh, ghi `review_sheet.csv`, tính `results.csv` và viết phần phân tích lỗi.
- **Bước đã demo:** chạy lại bước xếp hạng (sắp xếp `evidence/proposed_scores.csv` theo `score` giảm dần, lấy 10 dòng đầu) và đối chiếu với `evidence/selected.csv`; sau đó mở `evidence/review_sheet.csv` để xem kết quả xác minh từng ảnh.
- **Lời giải thích một ca sai:** ca `coco-121417` ở phần "Phân tích lỗi": có người và ô nên baseline chọn; proposed cũng lọt vì thiếu ảnh thỏa cả 4 tiêu chí, nhưng điểm C4 chỉ 0,11 cho thấy ảnh không đúng "đang đi hoặc đứng trên đường".
- **Thử thách bổ sung:** không có.
