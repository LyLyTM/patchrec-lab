# patchrec-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **khi một bản sửa đã đạt mục tiêu nhưng gây
regression, vì sao phục hồi hoàn toàn lại khó — và khó ở khâu nào:
thư viện bản sửa ứng viên, chính sách chọn, hay chính trạng thái
thành công một phần?**

Lấy cảm hứng từ abstract của *Patch-Conditioned Regression Recovery
from Partial Success in Coding Agents* (Lang Hong Nguyet Anh, Ho Viet
Duc Luong, arXiv:2612.41320, nộp 24/12/2026). Lab này chỉ đọc abstract,
**không tái lập** benchmark Repair-the-Repair của tác giả (khẳng định
của tác giả: 67 trạng thái thành công một phần từ 43 issue SWE-bench,
Recovery@1 chỉ 11,9–23,9%; mô hình thường giữ bản sửa mục tiêu nhưng
để regression chưa sửa hơn là sửa regression rồi mất bản sửa; nêu rõ
hai nghĩa vụ luôn tăng sửa regression nhưng ảnh hưởng giữ bản sửa /
phục hồi hoàn toàn phụ thuộc mô hình; cùng một issue, kết quả phục
hồi khác nhau theo trạng thái ứng viên). Mọi số dưới đây là của mô
hình tự hình thức hoá trong repo này.

## Mô hình

- `n` test, `t` test đầu là *mục tiêu* (target), còn lại là
  *regression*. Trạng thái = bitmask test đang pass. *Thành công một
  phần*: mọi test mục tiêu pass, ít nhất một test regression fail.
  *Phục hồi hoàn toàn*: mọi test pass. Mặc định `n=5, t=2` (7 trạng
  thái một phần).
- Một *edit* là mặt nạ lật bit: áp dụng thì các test đó đổi
  pass/fail. Agent chọn một edit từ *thư viện* ứng viên. Census: mọi
  thư viện cỡ `m` lấy từ pool edit lật tối đa `k` test (mặc định
  `k=2`, pool 15 edit), trọng số đều, nhân với mọi trạng thái một
  phần trọng số đều.
- Chính sách (phá hoà đều, kỳ vọng exact): `uniform`,
  `greedy_total` (tối đa số test pass), `greedy_or_abstain`,
  `target_lex`, `regression_lex`, `two_obligation` (ràng buộc cứng:
  không bao giờ phá bản sửa mục tiêu, trong số đó tối đa regression
  pass, không có thì bỏ cuộc), `two_obligation_forced`,
  `obligation_count` (hai nghĩa vụ dạng nổi bật: tối đa số nghĩa vụ
  thoả mãn rồi mới tới tổng pass), `conservative` (không phá test nào
  đang pass), `oracle`.
- Lớp kết quả: `full`, `keep_fix` (giữ mục tiêu, regression còn
  hỏng), `fix_reg_lose_fix` (regression sạch, mất mục tiêu),
  `both_broken`.

## Phát hiện chính (benchmark 10 bảng, ~48 giây)

- **Recovery@1 bị chặn bởi thư viện, không phải chính sách**: xác
  suất thư viện chứa edit phục hồi hoàn toàn là đúng `2m/35`
  (m=1: 0,0571 → m=6: 0,3429; trạng thái hỏng cả 3 regression cần
  edit lật 3 bit, ngoài pool). Mọi chính sách không-ngẫu-nhiên đều
  đạt đúng trần này ở `full` (m=4: 0,2286) — chính sách chỉ quyết
  định *hình dạng thất bại*: greedy thất bại kiểu `keep_fix` 0,4959
  / `fix_reg_lose_fix` 0,1242 / `both_broken` 0,1513, trong khi
  `two_obligation` dồn toàn bộ thất bại vào `keep_fix` 0,7714 +
  bỏ cuộc 0,0923. Cùng chiều cấu trúc thất bại trong abstract, ở mô
  hình này nó là hệ quả của trần thư viện + thứ tự ưu tiên.
- **Hai nghĩa vụ tường minh: dạng ràng buộc cứng đánh đổi, dạng nổi
  bật thì không**: so greedy từng instance (m=4), `two_obligation`
  giữ mục tiêu tốt hơn ở 35,86% instance, không bao giờ tệ hơn,
  nhưng sửa sạch regression tệ hơn ở 15,89% và `full` bằng nhau
  100%. `obligation_count` giữ mục tiêu tốt hơn ở 13,59%, sửa
  regression bằng greedy ở **100%** instance (tổng đều đúng
  321/910), `full` vẫn bằng nhau 100%. "Nêu rõ hai nghĩa vụ" giúp
  hay hại tuỳ nó đi vào quyết định dạng ràng buộc hay dạng trọng
  số nổi bật — một cơ chế khả thi cho tính phụ thuộc mô hình mà
  abstract báo cáo.
- **Ép phải edit thì hại**: `greedy_or_abstain` và `conservative`
  cùng đạt E[pass] = 982/245 ≈ 4,0082, cao hơn greedy ép edit
  3,9328; conservative bỏ cuộc tới 48,29% instance (đúng tỉ lệ
  không tồn tại edit an toàn cải thiện regression). Ở m=4, 48,29%
  instance không có edit nào vừa giữ mục tiêu vừa cải thiện
  regression, và 9,23% mọi edit đều phá mục tiêu.
- **Nhiều vòng: khoảng cách thư viện là trần cứng**: m=3, khoảng
  cách BFS tới full là 1/2/3 ở 0,1714/0,1027/0,0276 và
  không-tới-được ở 69,83% instance (span của 3 edit phủ tối đa
  8/32 trạng thái). Oracle 4 vòng 0,3017; greedy lặp 0,2868;
  `two_obligation` lặp chỉ 0,2311 và conservative 0,1943 — ràng
  buộc an toàn từng bước đóng luôn các đường vòng qua trạng thái
  phá mục tiêu tạm thời.
- **Phụ thuộc trạng thái ứng viên rất mạnh**: cùng một thư viện
  ("issue"), 81,54% thư viện phục hồi được từ một số trạng thái một
  phần nhưng không phải mọi trạng thái; 0% phục hồi được từ mọi
  trạng thái; 18,46% không trạng thái nào. Bẫy thành công một phần:
  trong các instance so được khoảng cách (cả trạng thái một phần lẫn
  trạng thái tiền-bản-sửa đều tới được full, 177/3.185), trạng thái
  một phần *xa* full hơn trạng thái tiền-bản-sửa ở 22,03%, gần hơn
  chỉ 20,34%, và 10,17% có nhiều test pass hơn mà vẫn xa hơn.
- **Trọng số chấm**: agent tối đa `ρ·target_pass + regression_pass`.
  `ρ=0` (chỉ nhìn regression) làm `full` tụt dưới trần
  (0,2053 < 0,2286) vì phá hoà giữa các edit cùng sạch regression;
  mọi `ρ ≥ 1/4` đều chạm trần. Giữ mục tiêu tăng đơn điệu theo ρ
  (0,4813 → 0,9077 ở ρ=4), sửa sạch regression giảm đơn điệu
  (0,3874 → 0,2571): đường đánh đổi là thật, nhưng trần `full`
  không đổi dọc đường.
- **Edit nhiễu + feedback**: edit có tác dụng phụ lật thêm một bit
  ngẫu nhiên với xác suất `eps`, horizon 3, m=3. Tối ưu có feedback
  *tăng* theo nhiễu tới eps=1/4 (0,3017 → 0,3217) rồi giảm
  (eps=1/2: 0,3109) — tác dụng phụ khám phá ngoài span thư viện.
  Chuỗi mù tiền cam kết đỉnh ở eps=1/10 (0,3043) rồi sụp
  (0,2657); khoảng cách feedback–blind nở 0 → 0,0452. Greedy biết
  nhiễu và greedy danh nghĩa trùng nhau exact ở mọi eps (kỳ vọng
  pass sau nhiễu là hàm affine tăng của pass danh nghĩa khi
  eps < n/2) và đều thua tối ưu có feedback.
- **Ghép nối biến code**: chương trình `v` biến, lật biến `j` lật
  một cột mặt nạ trên các test; census mọi chương trình. `n=5, v=3`:
  79,47% chương trình có hạng 3 nhưng chỉ 19,89% instance tới được
  full bao giờ, `full@1` 0,0909, không edit an toàn cải thiện ở
  74,49%. `n=4, v=4`: tới được 59,94%, `full@1` 0,2275. Hạng đầy đủ
  không cứu được: span vẫn là tập con nhỏ của không gian trạng
  thái, và cột lật chạm cả test mục tiêu lẫn regression.
- **Giá trị quan sát**: agent phải cam kết một edit cho mỗi lớp quan
  sát (m=3). Biết toàn trạng thái: `full` 0,1714 (= trần). Chỉ biết
  bit regression: bằng hệt (bit mục tiêu đã biết pass ở trạng thái
  một phần). Chỉ biết số regression hỏng: 0,1476. Không biết gì:
  0,1165. Tỉ lệ giữ mục tiêu bất biến 0,8154 ở mọi mức quan sát
  trong census này.
- **Thang đo**: tăng `n` ở m=4 làm trần sụp (n=4: 0,4000; n=5:
  0,2286; n=6,t=2: 0,1270). Edit lớn hơn ở ngân sách ứng viên cố
  định làm trần *giảm* vì pool loãng: pool lật ≤1/≤2/≤3 cho trần
  0,3429/0,2286/0,1600 và tỉ lệ không edit an toàn cải thiện tăng
  0,0857 → 0,4829 → 0,5973. Ứng viên nhỏ mà đúng chỗ thắng ứng
  viên lớn mà loãng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 benchmarks/run.py               # 10 bảng census exact, ~48 s
```

## Giới hạn

Edit lật bit là trừu tượng hoá mạnh: edit thật có hiệu ứng phụ thuộc
trạng thái, thư viện ứng viên thật do mô hình sinh ra chứ không đều
trên pool, và test thật không độc lập. Census đều trên mọi thư viện
là thước đo cấu trúc (trần, đánh đổi, bất biến), không phải ước lượng
tỉ lệ trên benchmark thật. Hướng v0.2: đọc toàn văn đối chiếu định
nghĩa Recovery@1/điều kiện phục hồi gốc, edit hiệu ứng phụ thuộc
trạng thái qua biến code + hàm test affine, thư viện sinh bởi chính
sách đề xuất có tương quan, chi phí edit dị thể, nhiều issue chia sẻ
thư viện.

## English summary

Exact `Fraction` census (no Monte Carlo, standard library only) of
patch-conditioned regression recovery: `n` tests (`t` target, rest
regression), partial-success states (target passing, some regression
failing), flip-mask edits, every size-`m` candidate library from a
pool of flips of at most `k` tests crossed with every partial state.
Recovery@1 is capped by the library (exactly `2m/35` at `n=5,t=2,
k=2`); every non-uniform policy hits that cap and policies only shape
the failure mode. Explicit two obligations as a hard constraint trade
regression repair for target preservation (better keep in 35.86% of
instances, worse regression repair in 15.89%, full always equal),
while as salience (`obligation_count`) they improve preservation in
13.59% with regression repair identical to greedy in 100% of
instances. Forced editing hurts (abstaining greedy and conservative
both reach E[pass] = 982/245 > forced greedy). Multi-round recovery
is capped by edit-span reachability (69.83% unreachable at `m=3`);
81.54% of libraries recover from some but not all partial states of
the same "issue". Noisy edits help optimal feedback up to `eps=1/4`
(side effects explore outside the span) while blind sequences decay.
Larger edits at fixed candidate budget dilute the pool and lower the
cap (0.3429 / 0.2286 / 0.1600 for flip<=1/2/3). Inspired by the
abstract of arXiv:2612.41320; the authors' benchmark is not
reproduced.
