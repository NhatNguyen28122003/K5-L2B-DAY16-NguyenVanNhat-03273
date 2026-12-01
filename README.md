# Day 16 · Đề B · Nhóm 03273 · Tìm tình huống hiếm từ mô tả

**Tình huống:** một người đang đi trên đường hoặc vỉa hè và tự cầm một chiếc ô.
**Thành viên:** Nguyễn Ngọc Đồng – **2A202603291** (nhóm 03273).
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

- **Notebook:** [Colab gốc](https://colab.research.google.com/drive/14rSDHCqbyXZz0fCGR-n3Li8ALfGx3zq6?usp=sharing), bản mã nguồn đã bổ sung ghi chú tại [`notebooks/day16_B_umbrella_colab.ipynb`](notebooks/day16_B_umbrella_colab.ipynb). Mở bản trong repo bằng Colab để chạy lại.
- **Môi trường ghi trong output notebook gốc:** Python 3.13.16; `ultralytics==8.3.40`; `torch==2.14.1+cu130`; `transformers==5.22.1`; `pandas==2.2.3`; CUDA khả dụng. YOLO dùng `yolo11s.pt`, `conf=0.25`, `imgsz=640`; CLIP dùng `openai/clip-vit-base-patch32`. Đây là thông tin của lần chạy được lưu, không phải xác nhận đã chạy lại toàn bộ trong lần rà soát này.
- **Cài đặt:** ô Bước 0 cài rõ Ultralytics, Transformers, pandas và các thư viện hỗ trợ. Giữ Torch/CUDA của Colab và in phiên bản thực tế sau cài đặt. `requirements-colab.txt` ghi các phụ thuộc Python; chưa phải khóa đầy đủ môi trường GPU.
- **Thứ tự chạy (tên ô theo notebook của nhóm):**
  1. Dựng kho 100 ảnh (`random.Random(42)`) và ghi `evidence/pool.csv`, `data_manifest.csv`.
  2. Chạy YOLO trên 100 ảnh, ghi `evidence/yolo_prelabels.csv`, `evidence/yolo_labels/` và `evidence/metadata.csv`.
  3. Baseline: lọc ảnh có `person` và `umbrella` từ metadata YOLO, xếp theo `min(conf)`, lấy 10 ảnh đầu.
  4. Proposed: tính C1–C4 và điểm cho từng ảnh, ghi `evidence/proposed_scores.csv`, xếp `n_pass` giảm dần, `score` giảm dần, rồi `sample_id` tăng dần và lấy 10 ảnh đầu.
  5. Xem từng ảnh được chọn, ghi `evidence/review_sheet.csv`, rồi tổng hợp vào `evidence/selected.csv` và `evidence/results.csv`.
- **Bước chạy lại khi demo:** mở `evidence/proposed_scores.csv`, sắp xếp `n_pass` giảm dần, `score` giảm dần, `sample_id` tăng dần, lấy 10 dòng đầu. Danh sách này phải trùng `method=proposed` trong `evidence/selected.csv`. Hai luật xếp hạng đều tất định trên điểm đã lưu nên `seed` bằng `null`. Hạt giống 42 dùng để dựng kho và khởi tạo Python/NumPy/Torch; phiếu kiểm được xáo bằng hạt giống 43. Chạy suy luận lại trên GPU hoặc môi trường khác có thể tạo sai khác số thực.

**Chi tiết tính điểm (đúng theo Bước 6 của notebook).**

| Điểm | Định nghĩa | Ngưỡng đạt |
| --- | --- | --- |
| `c1_person` | Confidence lớn nhất của các box `person` | ≥ 0.40 |
| `c2_hold` | Lấy giá trị lớn nhất của `min(conf_person, conf_umbrella)` qua các cặp box đạt điều kiện hình học | ≥ 0.25 |
| `c3_street` | Softmax CLIP của câu đầu tiên trong `SCENES` | ≥ 0.40 |
| `c4_action` | Softmax CLIP của câu đầu tiên trong `ACTION` | ≥ 0.40 |

Với box người `(px1, py1, px2, py2)`, `pw = px2-px1`, `ph = py2-py1`, box ô `(ux1, uy1, ux2, uy2)` và `ucx = (ux1+ux2)/2`, một cặp đạt hình học khi đồng thời:

- `px1 - 0.3*pw <= ucx <= px2 + 0.3*pw`;
- `uy2 <= py1 + 0.5*ph` và `uy1 < py1 + 0.2*ph`;
- `ux2 - ux1 <= 3.0*pw`.

Không có cặp đạt thì `c2_hold = 0`. Quy tắc này chỉ xấp xỉ quan hệ cầm/che ô; chưa xác minh bàn tay chạm cán ô.

`n_pass` là số điểm đạt ngưỡng. `score = c1_person * max(c2_hold, 0.05) * c3_street * c4_action`. Xếp `n_pass` giảm dần, `score` giảm dần, rồi `sample_id` tăng dần. Điểm CLIP là softmax trong từng bộ câu so sánh, không phải xác suất đúng đã được hiệu chuẩn.

Các câu CLIP giữ nguyên thứ tự trong mã nguồn:

```python
SCENES = ['a photo of a city street or sidewalk', 'a photo of a beach', 'a photo of an outdoor cafe, patio or yard', 'a photo of a park or a field', 'a photo taken indoors']
ACTION = ['a photo of a person walking on a street holding an umbrella', 'a photo of people sitting under a beach umbrella', 'a photo of an umbrella over a table', 'a photo of a person sitting with an umbrella', 'a photo of people on a street without umbrellas']
```

### Đối chứng và kết quả

**Quy tắc xác minh (áp dụng cho mọi ảnh).** Ảnh đúng khi thỏa cả bốn tiêu chí:
- **C1:** có ít nhất một người nhìn rõ.
- **C2:** có một chiếc ô do chính người đó cầm hoặc che trên đầu (không phải ô che bàn, ô bãi biển cắm cố định).
- **C3:** bối cảnh là đường phố, vỉa hè hoặc lối đi ngoài trời (không phải bãi biển, sân, quán, trong nhà). Khi rà soát, nhóm xác nhận không tính lối mua sắm có mái che ở `coco-488592` là bối cảnh hợp lệ. Đây là cách diễn giải cần công bố; nếu đổi cách diễn giải thì phải kiểm lại nhãn và tính lại kết quả.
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

**Các ca sai.** Baseline sai 3 ảnh (`coco-121417`, `coco-143961`, `coco-339823`), proposed sai 2 ảnh (`coco-488592`, `coco-121417`). Các lý do dưới đây đã được Nguyễn Ngọc Đồng xác nhận sau khi xem lại 4 ảnh ngày 01/12/2026. Điểm mô hình dùng để đối chiếu, không thay thế quan sát ảnh:

| Ảnh | Cách sai | Tiêu chí điểm thấp | Điểm | Lý do sau khi xem lại ảnh và xác nhận |
| --- | --- | --- | --- | --- |
| `coco-121417` | baseline, proposed | C4 | 0,11 | Không đạt C4: người cầm ô đang ngồi trên ghế cạnh đường, không đi hoặc đứng trên đường. |
| `coco-488592` | proposed | C3 | 0,33 | Không đạt C3: lối mua sắm có mái che; nhóm không xếp bối cảnh này vào đường phố, vỉa hè hoặc lối đi ngoài trời theo quy tắc xác minh. |
| `coco-339823` | baseline | C3, C4 | 0,07 / 0,28 | Không đủ bằng chứng đạt C3 và C4: ảnh chân dung chụp góc thấp, không thấy rõ đường/vỉa hè hoặc việc người đang đi/đứng trên đường. |
| `coco-143961` | baseline | C3, C4 | 0,01 / 0,00 | Không đạt C3 và C4: mọi người ngồi trên bãi cỏ dưới ô lớn, không phải người đi/đứng trên đường phố hoặc vỉa hè. |

**Ca sai điển hình để giải thích khi demo: `coco-121417`.** Cả hai cách đều chọn ảnh này. YOLO thấy có người và ô nên baseline chọn; ở proposed ảnh qua C1, C2, C3 nhưng điểm C4 chỉ 0,11, và nó vẫn lọt vào top 10 chỉ vì kho không còn đủ ảnh thỏa cả 4 tiêu chí.

**Giới hạn của phương pháp.**
1. K = 10 lớn hơn số ảnh thỏa cả 4 tiêu chí (7), nên các vị trí cuối buộc lấy ảnh thỏa 3 tiêu chí và có thể sai.
2. C3 và C4 phụ thuộc điểm CLIP zero-shot, vốn nhạy với cách viết câu mô tả. Cảnh đông người làm điểm "một người đang đi" kém ổn định.
3. Ngưỡng và trọng số dùng để tính `score` do nhóm chọn thủ công, chưa được kiểm trên tập tách riêng.
4. Kho nhỏ, dựng sẵn.

**Cách xử lý và kiểm chứng tiếp.**
- Đặt K = 7 hoặc cho phép trả về ít hơn K kết quả khi không đủ ảnh thỏa cả 4 tiêu chí.
- Kiểm tra quan hệ bàn tay–cán ô và người đang được che. Hình học hiện tại đã kiểm vị trí tâm ô, nửa trên người và tỷ lệ chiều rộng, nhưng vẫn có thể ghép sai người trong cảnh đông.
- Thử nhiều câu mô tả CLIP khác nhau và so sánh độ ổn định của thứ hạng.
- Kiểm trên một kho khác (ảnh COCO train hoặc KITTI, BDD100K) và kho không dựng sẵn, với K lớn hơn, rồi mới kết luận.

### Demo và đóng góp

- **Đóng góp từng thành viên:**
  - Trần Đức Kỳ và Nguyễn Văn Nhất: dựng kho 100 ảnh, kiểm quyền sử dụng, hoàn thiện `data_manifest.csv` và `submission.json`.
  - Nguyễn Văn Nhất: chạy YOLO gán nhãn trước, tạo `metadata.csv` và cách baseline.
  - Nguyễn Ngọc Đồng (2A202603291), Đặng Thu Thúy: viết tiêu chí C1–C4 và cách proposed (YOLO hình học + CLIP), tạo `proposed_scores.csv`.
  - Đặng Thu Thúy, Trần Đức Kỳ, Nguyễn Văn Nhất, Nguyễn Ngọc Đồng: xem từng ảnh, ghi `review_sheet.csv`, tính `results.csv` và viết phần phân tích lỗi.
- **Tình trạng demo:** nhóm đã chạy notebook để làm bài, chưa trình bày trực tiếp cho thầy/lớp.
- **Quy trình demo dự kiến:** chạy lại bước xếp hạng (sắp xếp `evidence/proposed_scores.csv` theo `n_pass` giảm dần, `score` giảm dần và `sample_id` tăng dần, lấy 10 dòng đầu) và đối chiếu với `evidence/selected.csv`; sau đó mở `evidence/review_sheet.csv` để xem kết quả xác minh từng ảnh.
- **Lời giải thích một ca sai:** ca `coco-121417` ở phần "Phân tích lỗi": có người và ô nên baseline chọn; proposed cũng lọt vì thiếu ảnh thỏa cả 4 tiêu chí, nhưng điểm C4 chỉ 0,11 cho thấy ảnh không đúng "đang đi hoặc đứng trên đường".
- **Thử thách bổ sung:** không có.
