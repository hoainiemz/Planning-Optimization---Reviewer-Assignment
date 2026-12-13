# IT4663 – Mini-project 14: Paper Reviewer Assignment

## 1. Bài toán


- N paper, M reviewer, mỗi paper cần đúng b reviewer khác nhau.
- L(i) là tập reviewer sẵn sàng review paper i.
- Nghiệm S = (S₁, …, Sₙ), với Sᵢ ⊆ L(i) và |Sᵢ| = b.
- Workload wⱼ = số paper phân cho reviewer j.
- Hàm mục tiêu: **minimize z = maxⱼ wⱼ**.

## 2. Baselines (đã chốt)

| ID | Phương pháp | Phân loại | Implementation |
|---|---|---|---|
| B01 | Integer Linear Programming (ILP) | Exact | OR-Tools MPSolver – SCIP |
| B02 | Constraint Programming (CP) | Exact | OR-Tools CP-SAT |
| B03 | Branch and Bound | Exact | Tự cài đặt |
| B04 | Greedy Algorithm | Heuristic | Literature-based, Python |
| B05 | Local Search | Heuristic / bounded search | Literature-based, Python |
| B06 | Tabu Search (TS) | Metaheuristic | Literature-based, Python |
| B07 | Simulated Annealing (SA) | Metaheuristic | Literature-based, Python |
| B08 | Variable Neighborhood Search (VNS) | Metaheuristic | Literature-based, Python |
| B09 | LP Relaxation + Integer Recovery | Exact cho bài toán gốc | OR-Tools GLOP |
| B10 | Maximum Flow + Binary Search | Exact | OR-Tools SimpleMaxFlow |

B01–B08 bám sát các slide Modelling, Integer Programming, Constraint Programming, Heuristic và Metaheuristic. B09 kết hợp kiến thức LP với tính nguyên của mạng luồng; B10 là baseline đồ thị mở rộng. Chỉ sử dụng một baseline thuộc họ flow.

### 2.1. Baseline có mô hình toán học tường minh

**B01 – ILP.** Tạo biến nhị phân xᵢⱼ cho các cặp j ∈ L(i), biến nguyên z. Ràng buộc ∑ⱼ xᵢⱼ = b cho mỗi paper, ∑ᵢ xᵢⱼ ≤ z cho mỗi reviewer. Minimize z. Dùng biểu diễn sparse ngay từ đầu, không tạo biến cho cặp không hợp lệ chỉ để làm yếu đối chứng.

**B02 – CP.** Dùng b biến nguyên rᵢₖ ∈ L(i) cho mỗi paper; các reviewer phải khác nhau. Có thể sắp thứ tự tăng dần giữa các slot để phá đối xứng. Đếm workload bằng các indicator được reify trong CP-SAT, dùng MaxEquality hoặc ràng buộc tương đương để tối thiểu hóa tải lớn nhất. Báo cáo cả số biến phụ và thời gian xây dựng model.

**B03 – Branch and Bound.** Phân nhánh theo paper/slot chưa gán; ưu tiên paper ít lựa chọn; bỏ nhánh nếu lower bound không tốt hơn incumbent hợp lệ. Cận cơ bản là max(workload hiện tại, ceil(Nb/M)). Có thể lấy incumbent từ B04; tính thời gian khởi tạo. Đây là baseline tự cài đặt để minh họa nội dung môn học; không kỳ vọng giải hết dữ liệu lớn.

**B09 – LP Relaxation + Integer Recovery.** Relax xᵢⱼ ∈ [0,1], z liên tục. Với z_LP là giá trị tối ưu LP chính xác, z* = ceil(z_LP), nhờ tính nguyên của polytope b-matching khi giới hạn tải là số nguyên. Giải LP lần hai với z cố định bằng z*, lấy nghiệm đỉnh bằng simplex. Kiểm tra sai số số học, tính nguyên và tính khả thi bằng validator độc lập; không làm tròn tùy ý từng xᵢⱼ, không tuyên bố optimal nếu chưa kiểm chứng được cận và nghiệm. Ghi riêng thời gian cả hai lần giải.

**B10 – Maximum Flow + Binary Search.** Tạo cạnh source → paper capacity b; paper → reviewer capacity 1 chỉ với j ∈ L(i); reviewer → sink capacity K. Khả thi khi max flow = Nb. Binary search K trong [ceil(Nb/M), N] nếu instance khả thi. Lưu nghiệm ở K nhỏ nhất đã chứng minh khả thi. Đây là đối chứng chính xác chủ lực; không dùng min-cost flow làm baseline thứ hai. Dùng API thêm cạnh theo mảng nếu phiên bản OR-Tools hỗ trợ, tránh chi phí Python không cần thiết.

### 2.2. Baseline dựa trên literature

Với B04–B08, **không chọn thuật toán tùy ý chỉ dựa trên tên họ phương pháp**. Chọn một thuật toán cụ thể đã công bố cho Reviewer Assignment hoặc bài toán phân công tương tự; ưu tiên source code chính thức, sau đó pseudocode trong bài. Giữ cơ chế gốc tối đa, điều chỉnh objective và constraints cho đề tài 14. Các nguồn dưới đây là reference ứng viên đã xác định được, cần đọc đầy đủ phần thuật toán và khóa specification trước khi cài đặt; chưa phải tuyên bố reproduction thành công.

| ID | Reference chính | Cơ chế cần tái triển khai / thích nghi |
|---|---|---|
| B04 | Harvey et al. (2006), *Semi-matchings for bipartite graphs and load balancing* | Greedy initial assignment cho semi-matching, ưu tiên tải nhỏ; mở rộng từ một phân công sang b reviewer phân biệt. Kiểm tra quy tắc gốc trong paper trước khi khóa. |
| B05 | Harvey et al. (2006), cùng công trình | Cost-reducing alternating paths; chuyển tải từ reviewer tải cao sang reviewer tải thấp thông qua chuỗi phân công hợp lệ. Dùng bản tìm kiếm có giới hạn thời gian; không giả định chỉ đổi một reviewer là đủ. |
| B06 | Kolasa & Król (2011), *A Survey of Algorithms for Paper-reviewer Assignment Problem* | Tabu Search dành cho reviewer assignment (Algorithm 9); giữ quy tắc sinh láng giềng, tabu memory và lựa chọn bước đi sau khi đọc bản đầy đủ; thay fitness bằng mục tiêu đề tài. |
| B07 | *A simulated annealing approach to the student-project allocation problem* (2018) | SA cho phân công có giới hạn tải supervisor; giữ cơ chế trial move và annealing schedule của bài, thích nghi miền hợp lệ và năng lượng theo workload reviewer. |
| B08 | Lusa & Potts (2008), *A variable neighbourhood search algorithm for the constrained task allocation problem* | VNS cho bài toán phân công task–processor; giữ cấu trúc neighborhood, shaking và local improvement của bài trong phạm vi tương thích. |

**Nguồn đọc:**

- B04/B05: [Harvey et al., Journal of Algorithms 59(1), 2006](https://doi.org/10.1016/j.jalgor.2005.01.003) · [Bản toàn văn của tác giả](https://people.csail.mit.edu/nickh/Publications/SemiMatching/SemiMatching-JofA.pdf). Bản gốc xét semi-matching với một cạnh mỗi đối tượng phía paper. Mọi extension sang b > 1 phải tránh reviewer trùng. Cost-reducing paths là cơ chế có tính chất tối ưu trong bài gốc; không mặc định phiên bản chuyển đổi hoặc bị giới hạn thời gian có cùng bảo đảm.
- B06: [Kolasa & Król, IETE Technical Review 28(2), 2011](https://doi.org/10.4103/0256-4602.78092) · [Bản có mô tả thuật toán](https://www.researchgate.net/publication/216129260_A_Survey_of_Algorithms_for_Paper-reviewer_Assignment_Problem).
- B07: [American Journal of Physics, 2018](https://doi.org/10.1119/1.5045331) · [arXiv:1810.11370](https://arxiv.org/abs/1810.11370). Tham khảo bổ sung: [Osman, Heuristics for the Generalised Assignment Problem: Simulated Annealing and Tabu Search Approaches, 1995](https://kar.kent.ac.uk/19427/), không mặc định là SA thuần vì paper có phương pháp hybrid.
- B08: [Lusa & Potts, Journal of the Operational Research Society 59(6), 812–822, 2008](https://doi.org/10.1057/palgrave.jors.2602413) · [Bản có toàn văn](https://www.researchgate.net/publication/40597112_A_variable_neighbourhood_search_algorithm_for_the_constrained_task_allocation_problem).
- Tham khảo Greedy trực tiếp cho reviewer assignment: [Payan & Zick, I Will Have Order! Optimizing Orders for Fair Reviewer Assignment, IJCAI 2022](https://justinpayan.github.io/publications/ijcai2022) · [Official code](https://github.com/justinpayan/ReviewerAssignmentCode). Mục tiêu gốc là fairness về affinity, không trùng min-max workload; chỉ dùng như reference bổ sung, không thêm baseline thứ 11.

**Yêu cầu adaptation:** lưu một bản mô tả cho mỗi B04–B08 gồm paper, thuật toán/section, representation, initialization, move generation, acceptance rule, stopping condition, hyperparameters và bảng đối chiếu giữa bản gốc và bản chuyển đổi. Nếu không đủ chi tiết để tái hiện, ghi rõ và tìm reference thay thế trước khi chạy test. Không gọi các bản chuyển đổi là bản tái hiện nguyên xi.

## 3. Real-world benchmarks (đã chốt)

| ID | Dataset | Papers | Reviewers | Vai trò |
|---|---|---:|---:|---|
| D01 | MIDL | 118 | 177* | Nhỏ; debug và kiểm chứng |
| D02 | AAMAS 2021 | 526 | 667 (596 PC + 71 SPC) | Vừa; bidding thực tế |
| D03 | ICLR 2018 | 911 | 2.435 | Vừa; similarity/conflict |
| D04 | CVPR 2018 | 5.062 | 2.840 | Lớn; benchmark chính |
| D05 | OmniReview | TBD | TBD | Optional; chỉ dùng nếu D04 chưa đủ khó |


### 3.1. Nguồn và cách chuẩn hóa

| Dataset | Nguồn dữ liệu | Chuyển đổi sang L(i) |
|---|---|---|
| D01 | [fair-matching/data/midl](https://github.com/iesl/fair-matching/tree/master/data/midl) | Chọn top-K reviewer theo affinity, chỉ từ các cặp hợp lệ. |
| D02 | [PrefLib – AAMAS Bidding Data 00037](https://preflib.github.io/PrefLib-Jekyll/dataset/00037) | Giữ Yes/Maybe; loại No, Conflict, No response. Đề xuất chỉ dùng 596 PC nếu metadata cho phép nhận diện vai trò; nếu không, báo cáo rõ tập 667 người và hạn chế. |
| D03 | [StrategyProof_Conference_Review](https://github.com/xycforgithub/StrategyProof_Conference_Review), `iclr2018.npz` | Đọc similarity, loại conflict theo dữ liệu gốc, rồi chọn top-K. Xác minh schema và chiều ma trận. |
| D04 | [fair-matching/data/cvpr2018](https://github.com/iesl/fair-matching/tree/master/data/cvpr2018), `scores.zip` | Giải nén scores, chọn top-K từ cặp hợp lệ; kiểm tra cách mã hóa cặp không hợp lệ. `covs.npy`, `loads.npy`, `loads-lb.npy` là dữ liệu ràng buộc gốc, không áp đặt trực tiếp vì đề tài 14 có b chung và tự tối ưu tải. |
| D05 | [OmniReview – Hugging Face](https://huggingface.co/datasets/HYHPING2023/OmniReview) · [Official code](https://github.com/hyhping2023/OmniReview) | Không có L(i) sẵn theo nghĩa đề bài. Nếu kích hoạt, tạo danh sách ứng viên từ hồ sơ chuyên môn / retrieval, dùng cùng một cohort và quy tắc loại conflict nếu có metadata. Không coi review lịch sử là toàn bộ tập reviewer đủ điều kiện. |

Nguồn kiểm tra kích thước: [Stelmakh, luận án 2022, bảng MIDL/CVPR](https://www.ml.cmu.edu/research/phd-dissertation-pdfs/istelmak_phd_mld_2022.pdf#page=55); [Mitigating Manipulation in Peer Review, NeurIPS 2020, thực nghiệm ICLR](https://proceedings.neurips.cc/paper_files/paper/2020/file/93fb39474c51b8a82a68413e2a5ae17a-Paper.pdf#page=8); PrefLib 00037. MIDL/CVPR có hướng dẫn tái sử dụng trong [ReviewerAssignmentCode](https://github.com/justinpayan/ReviewerAssignmentCode).

OmniReview là benchmark **reviewer recommendation**, không phải reviewer assignment; [paper arXiv:2602.08896](https://arxiv.org/abs/2602.08896) công bố 202.756 bản ghi review, không phải số paper. N và M duy nhất chỉ xác nhận sau khi đọc dữ liệu và chọn cohort; không chốt trước con số ~150.000 reviewer chưa kiểm chứng. Đây là benchmark dẫn xuất từ dữ liệu thật, không phải đồ thị bidding của một hội nghị duy nhất.

## 4. Fair evaluation protocol

### 4.1. Nguyên tắc

- Mọi baseline giải cùng bài toán, cùng dữ liệu, cùng objective z. Nếu heuristic dùng hàm phụ (ví dụ tổng bình phương tải để phân biệt nghiệm cùng z), công bố rõ và chỉ đánh giá kết quả theo z; nghiệm trả về phải là nghiệm tốt nhất theo mục tiêu chính đã gặp.
- B04–B08 ưu tiên tái sử dụng implementation literature. Dùng chung parser, validator, cấu trúc dữ liệu sparse và incremental workload nếu phù hợp; không ép cùng neighborhood nếu làm mất đặc trưng phương pháp.

### 4.2. Chỉ số

| Metric | Định nghĩa |
|---|---|
| Feasibility | Nghiệm có thỏa mãn tất cả ràng buộc không. |
| Maximum load | Giá trị hàm mục tiêu, càng thấp càng tốt. |
| Optimality gap | Khoảng cách so với nghiệm tối ưu đã được chứng minh. |
| Runtime | Tổng thời gian xây dựng mô hình, giải và trích xuất nghiệm. |
| Peak memory | 	Dung lượng bộ nhớ lớn nhất được sử dụng. |

### 4.3. Thứ tự triển khai

1. Tải, xác nhận kích thước, chuẩn hóa D01–D04; viết validator và unit tests (bao gồm ví dụ trong đề tài).
2. Khóa reference và adaptation của B04–B08; triển khai B01–B10 với cùng interface.
3. Pilot trên D01–D04; kiểm tra sự nhất quán B09/B10 và phân tích runtime/model build/memory/optimality gap.
4. Chỉ kích hoạt D05 nếu D04 chưa bộc lộ được giới hạn cần nghiên cứu, kể cả ở cấu hình mật độ lớn hơn. Tiêu chí kích hoạt phải được ghi trước thực nghiệm chính.
5. Xác định bottleneck thực tế và nghiên cứu Proposed Method. B09 và B10 là hai đối chứng chính về efficiency; B04–B08 là đối chứng quality–runtime.