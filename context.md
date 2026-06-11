## 1\. TỔNG QUAN HỆ THỐNG

### 1.1. Stack kỹ thuật

```
Streamlit >= 1.28        # Web app framework
Python 3.10+
numpy >= 1.24
pandas >= 2.0
scipy >= 1.10
plotly >= 5.17           # Interactive charts (KHÔNG dùng matplotlib cho UI)
pulp >= 2.7              # LP / MIP solver (CBC backend)
cvxpy >= 1.4             # Convex optimization (alternative solver)
pyomo >= 6.6             # Stochastic programming
pymoo >= 0.6.1           # NSGA-II multi-objective
gymnasium >= 0.29        # RL environment
stable-baselines3 >= 2.1 # DQN (bài mở rộng)
google-generativeai      # Gemini API cho AI analysis panel
python-dotenv            # Load .env cho API key
```

### 1.2. Cấu trúc thư mục chuẩn

```
project/
├── app.py               # Entry point Streamlit
├── style.css            # Global CSS (glassmorphism dark theme)
├── .env                 # GEMINI\\\_API\\\_KEY=...
├── requirements.txt
├── data/
│   ├── vietnam\\\_macro\\\_2020\\\_2025.csv
│   ├── vietnam\\\_sectors\\\_2024.csv
│   ├── vietnam\\\_regions\\\_2024.csv
│   └── vietnam\\\_priorities.csv
├── core/
│   ├── \\\_\\\_init\\\_\\\_.py      # Re-export tất cả
│   ├── data\\\_loader.py   # @st.cache\\\_data loaders
│   ├── ai\\\_agent.py      # Gemini wrapper
│   └── visualization.py # Plotly helpers
└── modules/
    ├── \\\_\\\_init\\\_\\\_.py
    ├── mod01\\\_production.py
    ├── mod02\\\_lp\\\_simple.py
    ├── ...
    └── mod12\\\_integration.py
```

### 1.3. Routing pattern trong app.py

```python
st.set\\\_page\\\_config(page\\\_title="...", layout="wide", page\\\_icon="🇻🇳")
# Load CSS từ file
# Sidebar: st.selectbox chọn module → MODULES dict → page key
# if page == "mod01": from modules import mod01; mod01.run()
```

\---

## 2\. DỮ LIỆU ĐẦU VÀO

### 2.1. vietnam\_macro\_2020\_2025.csv (6 rows × 19 cols)

|Cột|Mô tả|Đơn vị|
|-|-|-|
|year|2020–2025|—|
|GDP\_trillion\_VND|\[8044.4, 8487.5, 9513.3, 10221.8, 11511.9, 12847.6]|Nghìn tỷ VND|
|GDP\_billion\_USD|—|Tỷ USD|
|GDP\_growth\_pct|—|%|
|GDP\_per\_capita\_USD|—|USD|
|population\_million|—|Triệu|
|agriculture\_share\_pct, industry\_share\_pct, services\_share\_pct, taxes\_share\_pct|Cơ cấu GDP|%|
|agri\_growth\_pct, industry\_growth\_pct, services\_growth\_pct|Tăng trưởng khu vực|%|
|inflation\_CPI\_pct|—|%|
|FDI\_disbursed\_billion\_USD|—|Tỷ USD|
|exports\_billion\_USD, imports\_billion\_USD|—|Tỷ USD|
|digital\_economy\_share\_GDP\_pct|—|%|
|labor\_productivity\_million\_VND|—|Triệu VND/người|

**Hard-coded arrays dùng trong code** (lấy từ nguồn MoST/GSO, không hoàn toàn trùng CSV):

```python
K  = \\\[16500, 17800, 19600, 21300, 23500, 25900]  # Vốn tích lũy (nghìn tỷ VND)
L  = \\\[53.6, 50.5, 51.7, 52.4, 52.9, 53.4]        # Lao động (triệu người)
D  = \\\[12.0, 12.7, 14.3, 16.5, 18.3, 19.5]         # KTS/GDP (%)
AI = \\\[55.6, 60.2, 65.4, 67.0, 73.8, 80.1]         # DN công nghệ số (nghìn)
H  = \\\[24.1, 26.1, 26.2, 27.0, 28.4, 29.2]         # LĐ qua đào tạo (%)
```

### 2.2. vietnam\_sectors\_2024.csv (10 rows × 14 cols)

10 ngành: Nông-Lâm-Thủy sản, CN chế biến chế tạo, Xây dựng, Khai khoáng, Bán buôn-bán lẻ, Tài chính-Ngân hàng, Logistics-Vận tải, CNTT-Truyền thông, Giáo dục-Đào tạo, Y tế.

Cột quan trọng: `sector\\\_id`, `sector\\\_name\\\_vi`, `sector\\\_name\\\_en`, `gdp\\\_share\\\_2024\\\_pct`, `growth\\\_rate\\\_2024\\\_pct`, `labor\\\_million`, `labor\\\_share\\\_pct`, `export\\\_billion\\\_USD`, `digital\\\_index\\\_0\\\_100`, `ai\\\_readiness\\\_0\\\_100`, `fdi\\\_attraction\\\_billion\\\_USD`, `spillover\\\_coef\\\_0\\\_1`, `automation\\\_risk\\\_pct`, `rd\\\_intensity\\\_pct`

### 2.3. vietnam\_regions\_2024.csv (6 rows × 15 cols)

6 vùng: Trung du miền núi phía Bắc, Đồng bằng sông Hồng, Bắc Trung Bộ + DH Trung Bộ, Tây Nguyên, Đông Nam Bộ, Đồng bằng sông Cửu Long.

Cột quan trọng: `region\\\_id`, `region\\\_name\\\_vi`, `population\\\_million`, `grdp\\\_trillion\\\_VND`, `grdp\\\_growth\\\_pct`, `grdp\\\_per\\\_capita\\\_million\\\_VND`, `fdi\\\_registered\\\_billion\\\_USD`, `exports\\\_billion\\\_USD`, `digital\\\_index\\\_0\\\_100`, `ai\\\_readiness\\\_0\\\_100`, `trained\\\_labor\\\_pct`, `gini\\\_coef`, `rd\\\_intensity\\\_pct`, `internet\\\_penetration\\\_pct`

### 2.4. vietnam\_priorities.csv (5 rows × 10 cols)

Trọng số ưu tiên chính sách: `priority\\\_id`, `policy\\\_name\\\_vi/en`, `w\\\_gdp\\\_growth`, `w\\\_digital`, `w\\\_ai`, `w\\\_labor`, `w\\\_equity`, `w\\\_green`, `w\\\_export`

\---

## 3\. CÁC MODULE — MÔ HÌNH TOÁN HỌC \& THAM SỐ

### Module 1 — Cobb-Douglas mở rộng

**Công thức**: `Y\\\_t = A\\\_t · K\\\_t^α · L\\\_t^β · D\\\_t^γ · AI\\\_t^δ · H\\\_t^θ`

**Tham số đề xuất**: α=0.33, β=0.42, γ=0.10, δ=0.08, θ=0.07 (tổng = 1.0, CRS)

**Điều kiện lợi suất**: Tổng α+β+γ+δ+θ = 1 → CRS; >1 → IRS; <1 → DRS

**TFP tính ngược**: `A\\\_t = Y / (K^α · L^β · D^γ · AI^δ · H^θ)`

**Growth Accounting**: `Δln Y = Δln A + α·Δln K + β·Δln L + γ·Δln D + δ·Δln AI + θ·Δln H`

**Dự báo 2030**: D→30%, AI→100 nghìn DN, H→35%, K\&L +6%/năm, TFP +1.2%/năm

**UI**: 4 tabs — TFP trend, Growth decomposition (stacked bar + waterfall), Forecast 2030, 3D production surface (D×AI)

**Sidebar controls**: 5 sliders α/β/γ/δ/θ (0.01–0.6), hiển thị RTS badge

\---

### Module 2 — LP Đơn Giản

**Biến**: x1=Hạ tầng số, x2=AI\&Dữ liệu, x3=Nhân lực số, x4=R\&D (đơn vị: nghìn tỷ VND)

**Hàm mục tiêu**: `max Z = 0.85x1 + 1.20x2 + 0.95x3 + 1.35x4`

**Ràng buộc**:

* x1+x2+x3+x4 ≤ B (ngân sách tổng, default 100)
* x1 ≥ 25, x2 ≥ 15, x3 ≥ 20, x4 ≥ 10 (sàn tối thiểu)
* x2+x4 ≥ 0.35·(x1+x2+x3+x4) (35% công nghệ chiến lược)
* xi ≥ 0

**Solver**: PuLP CBC

**Output cần thiết**: Shadow price của ràng buộc ngân sách, độ nhạy Z\*(B) khi B từ 70→150

**UI**: 3 tabs — Phân bổ tối ưu + Gauge chart, Đường cong Z\*(B), Shadow prices table

\---

### Module 3 — MCDM (WSM)

**Công thức**: `Priority\\\_i = Σ\\\_j w\\\_j · x̃\\\_ij`

**7 tiêu chí**:

|Tiêu chí|Cột CSV|Loại|
|-|-|-|
|Tăng trưởng|growth\_rate\_2024\_pct|Benefit|
|Năng suất (GDP share)|gdp\_share\_2024\_pct|Benefit|
|Lan tỏa|spillover\_coef\_0\_1|Benefit|
|Xuất khẩu|export\_billion\_USD|Benefit|
|Việc làm|labor\_million|Benefit|
|AI Readiness|ai\_readiness\_0\_100|Benefit|
|Rủi ro TĐH|automation\_risk\_pct|Cost (đảo ngược)|

**Chuẩn hóa Min-Max**: Benefit: `(x-min)/(max-min)`, Cost: `(max-x)/(max-min)`

**Trọng số mặc định**: a1=0.15, a2=0.15, a3=0.20, a4=0.15, a5=0.10, a6=0.20, a7=0.15

**3 kịch bản**: Tùy chỉnh (sliders), Tăng trưởng (ưu tiên Growth 30%, Năng suất 25%, Xuất khẩu 30%), Bao trùm (Lan tỏa 30%, Việc làm 30%, Giảm rủi ro 30%)

**UI**: 4 tabs — Xếp hạng + Bar chart, Radar top 3, Heatmap chuẩn hóa, Parallel Coordinates top 5

\---

### Module 4 — LP Đa Vùng

**Biến**: x\_v (phân bổ cho vùng v), v=1..6

**Hàm mục tiêu**: `max Σ\\\_v g\\\_v · x\\\_v` (g\_v = grdp\_growth\_pct/100)

**Ràng buộc**:

* Σx\_v ≤ B (budget, default 150 nghìn tỷ)
* x\_v ≥ min\_alloc (default 10)
* x\_v ≤ max\_alloc (default 40)
* Fairness: M - m ≤ max\_gap (M=max(x\_v), m=min(x\_v), dùng biến phụ)
* Optional: Tây Nguyên (region\_id=4) ≥ min\_alloc \* 1.5

**Linearization fairness**: Thêm biến phụ M, m:

```python
for v: x\\\_v <= M; x\\\_v >= m
prob += M - m <= max\\\_gap
```

**UI**: 3 tabs — Kết quả + Treemap, Grouped bar so sánh Fairness ON/OFF + "Price of Fairness", Heatmap đa tiêu chí

\---

### Module 5 — MIP Knapsack

**Biến**: y\_i ∈ {0,1}, i=1..15

**Hàm mục tiêu**: `max Σ B\\\_i · y\\\_i` (hoặc kỳ vọng Σ p\_i·B\_i·y\_i)

**15 dự án** (ID, tên, lĩnh vực, cost tỷ VND, benefit NPV, cost năm 1-2):

```
P1: Trung tâm dữ liệu Hòa Lạc    - Hạ tầng  - 12000 - 21500 - 8500
P2: Trung tâm dữ liệu phía Nam   - Hạ tầng  - 11500 - 20800 - 7500
P3: 5G toàn quốc                 - Hạ tầng  - 18000 - 32500 - 12000
P4: VNeID 2.0                    - CP số    - 4500  - 9200  - 3500
P5: Cổng DV công v3              - CP số    - 3200  - 6800  - 2500
P6: Y tế số                      - Y tế     - 5800  - 11400 - 4000
P7: Giáo dục số K-12             - Giáo dục - 6500  - 12200 - 4500
P8: AI quốc gia + supercomputing - AI       - 15000 - 28500 - 9000
P9: Fintech sandbox              - Tài chính- 2500  - 5800  - 1800
P10: Logistics thông minh        - Logistics- 7200  - 13800 - 5000
P11: Nông nghiệp số ĐBSCL        - Nông nghiệp- 4800- 8500  - 3500
P12: Đào tạo 50k kỹ sư AI        - Nhân lực - 8500  - 16200 - 5500
P13: Khu CN bán dẫn BB-BG        - Bán dẫn  - 20000 - 35000 - 13000
P14: An ninh mạng SOC            - An ninh  - 3800  - 7500  - 2800
P15: Open Data quốc gia          - Dữ liệu  - 1500  - 3800  - 1200
```

**Xác suất** (dùng khi use\_expected=True): Hạ tầng 0.85, CP số 0.75, AI/bán dẫn 0.65, còn lại 0.80

**Ràng buộc**:

* C1: Σ C\_i·y\_i ≤ budget\_5y (default 80000)
* C2: Σ C1\_i·y\_i ≤ budget\_2y (default 40000)
* C3: y1+y2 ≤ 1 (hoặc cả hai nếu force\_p1\_p2=True)
* C4: y8 ≤ y12 (AI cần đào tạo)
* C5: y13 ≤ y12 (Bán dẫn cần đào tạo)
* C6: y4+y5 ≥ 1 (ít nhất 1 CP số); y14 ≥ 1 nếu force\_p14
* C7: min\_proj ≤ Σy\_i ≤ max\_proj

**UI**: 4 tabs — Danh mục chọn/loại, Waterfall lợi ích, Network graph quan hệ, ROI theo lĩnh vực

\---

### Module 6 — TOPSIS

**Quy trình 5 bước**:

1. Chuẩn hóa vector: `r\\\_ij = x\\\_ij / sqrt(Σ x\\\_ij²)`
2. Ma trận trọng số: `v\\\_ij = w\\\_j · r\\\_ij`
3. Ideal A\*: max(v\_ij) cho benefit, min(v\_ij) cho cost
4. Anti-ideal A⁻: ngược lại
5. C\*: `S⁻ / (S\\\* + S⁻)` → rank descending

**8 tiêu chí** (7 benefit + 1 cost):

|Tiêu chí|w chuyên gia|
|-|-|
|GRDP/người|0.10|
|FDI|0.10|
|Digital Index|0.15|
|AI Readiness|0.20|
|LĐ đào tạo|0.15|
|R\&D|0.15|
|Internet|0.05|
|Gini (cost)|0.10|

**Entropy weights** (khách quan):

```python
P = X\\\_norm / X\\\_norm.sum(axis=0)
k = 1 / ln(n)
E = -k · Σ(P · ln(P + 1e-12))
d = 1 - E
w = d / d.sum()
```

**UI**: 3 tabs — Xếp hạng + Bubble chart (C\* vs GRDP, size=FDI), Slope chart (so sánh 2 bộ trọng số), Phân phối trọng số

\---

### Module 7 — NSGA-II Pareto

**24 biến**: x\_jr (6 vùng × 4 hạng mục: I, D, AI, H), xl=0, xu=12000

**4 mục tiêu**:

* f1: max GDP gain = `Σ β\\\_jr · x\\\_jr` (pymoo dùng min → negated)
* f2: min Gini (MAD) = `mean(|sums\\\_r - mean(sums)|)`
* f3: min CO2 = `Σ e\\\_r · (x\\\_I,r + x\\\_AI,r)`
* f4: min Rủi ro ròng = `Σ ρ\\\_r · x\\\_AI,r - Σ σ\\\_r · x\\\_H,r`

**Tham số**:

```python
beta = \\\[\\\[1.15,0.85,0.55,1.30],\\\[0.95,1.25,1.40,1.05],\\\[1.05,0.95,0.85,1.15],
        \\\[1.20,0.75,0.45,1.35],\\\[0.90,1.30,1.55,1.00],\\\[1.10,0.85,0.65,1.25]]
e   = \\\[0.42, 0.55, 0.48, 0.32, 0.62, 0.38]
rho = \\\[0.18, 0.45, 0.28, 0.12, 0.52, 0.22]
sig = \\\[0.32, 0.28, 0.30, 0.35, 0.25, 0.30]
```

**14 ràng buộc bất phương trình** (G):

* Tổng ngân sách ≤ 50000
* Sàn nhân lực H ≥ 12000
* Sàn vùng ≥ 5000 (×6)
* Trần vùng ≤ 12000 (×6)

**Chọn nghiệm thỏa hiệp**: TOPSIS trên tập Pareto với w=(0.40, 0.25, 0.20, 0.15)

**Phân tích MRS** (Marginal Rate of Substitution): Δf1/Δf2 khi sắp xếp theo f2

**UI**: 3 tabs — Scatter 3D (f1/f2/f3, màu=f4), MRS table + Parallel Coordinates, Nghiệm thỏa hiệp + phân bổ

\---

### Module 8 — Tối Ưu Động (NLP)

**Biến quyết định**: 40 biến — I\_K\[0..9], I\_D\[0..9], I\_AI\[0..9], I\_H\[0..9]

**Welfare**: `max Σ\\\_t ρ^t · ln(C\\\_t)`, ρ=0.97

**Hàm sản xuất**: `Y\\\_t = A\\\_t · K\\\_t^0.33 · L^0.42 · D\\\_t^0.10 · AI\\\_t^0.08 · H\\\_t^0.07` (L=54 cố định)

**Động học**:

```
K\\\_{t+1} = (1-0.05)·K\\\_t + I\\\_K,t
D\\\_{t+1} = (1-0.12)·D\\\_t + I\\\_D,t
AI\\\_{t+1}= (1-0.15)·AI\\\_t + I\\\_AI,t
H\\\_{t+1} = H\\\_t + 0.8·I\\\_H,t - 0.02·H\\\_t
A\\\_{t+1} = A\\\_t · (1 + 0.003·D\\\_t + 0.002·AI\\\_t + 0.004·H\\\_t)
```

**Điều kiện ban đầu 2026**: K0=27500, L0=53.9, D0=20.3, AI0=86, H0=30 (A0 tự tính để Y0≈10000)

**Ràng buộc**: C\_t ≥ 0.1·Y\_t (tiêu dùng tối thiểu 10% GDP)

**Solver**: scipy.optimize.minimize với SLSQP, bounds=(100, 10000) cho mỗi biến

**Cú sốc**: Năm 2028 Y \*= (1 - shock\_pct/100)

**UI**: 3 tabs — Quỹ đạo Y\&C, Area chart + Animated bar phân bổ đầu tư, So sánh với baseline

**Lưu ý**: Dùng `st.session\\\_state` cache kết quả tối ưu để tránh re-run mỗi lần

\---

### Module 9 — Mô Phỏng Lao Động (NetJob)

**Model**:

```
NetJob\\\_i = NewJob\\\_i + Upgrade\\\_i - Displaced\\\_i
NewJob\\\_i = a1\\\_i · x\\\_AI\\\_i
Upgrade\\\_i = b1\\\_i · x\\\_H\\\_i
Displaced\\\_i = c1\\\_i · risk\\\_i · x\\\_AI\\\_i
RetrainCap\\\_i = d1\\\_i · x\\\_H\\\_i
```

**LP**: max Σ NetJob\_i, s.t. Σ(x\_AI+x\_H) ≤ budget (30000 tỷ)

**Ràng buộc**: NetJob\_i ≥ 0, Displaced\_i ≤ RetrainCap\_i, mỗi ngành nhận 3%-25% ngân sách

**8 ngành** (bỏ Khai khoáng và Y tế):

|Ngành|LĐ(tr)|Risk|a1|b1|c1|d1|
|-|-|-|-|-|-|-|
|Nông-Lâm-TS|13.2|0.18|8.5|45|5.2|50|
|CN CBCT|11.5|0.42|32.5|28|62.4|32|
|Xây dựng|4.8|0.25|12.8|35|18.5|42|
|BB-BL|7.8|0.38|22.4|32|48.2|38|
|TC-NH|0.55|0.52|45.8|22|72.5|26|
|Logistics|1.95|0.35|28.5|30|42.8|36|
|CNTT|0.62|0.28|62.5|20|32.5|24|
|Giáo dục|2.15|0.22|18.5|55|12.5|62|

**UI**: 4 tabs — Stacked bar NetJob, Sankey dịch chuyển lao động (top 3 ngành), Phân tích ngành CBCT, Job Polarization curve (chuông → chữ U)

\---

### Module 10 — Stochastic LP (Two-Stage)

**Stage 1** (here-and-now): x=(x\_I, x\_D, x\_AI, x\_H), Σx ≤ 65000

**Stage 2** (wait-and-see): y^s, Σy^s ≤ 15000, y^s\_AI ≤ 0.5·x\_H

**4 kịch bản**:

|s|Tên|p\_s|
|-|-|-|
|s1|Lạc quan|0.30|
|s2|Cơ sở|0.45|
|s3|Bi quan|0.20|
|s4|Khủng hoảng|0.05|

**Hệ số β^s\_j**:

||I|D|AI|H|
|-|-|-|-|-|
|β cơ bản|1.00|1.10|1.25|0.95|
|s1|1.25|1.35|1.55|1.05|
|s2|1.00|1.10|1.25|0.95|
|s3|0.75|0.85|0.90|1.00|
|s4|0.40|0.50|0.55|1.10|

**3 chỉ số đánh giá**:

* **WS** (Wait-and-See): Giải riêng từng kịch bản → lấy kỳ vọng có trọng số
* **SP** (Stochastic): Lời giải bài toán ngẫu nhiên chính
* **EEV** (Expected EV): Dùng quyết định EV áp vào thực tế ngẫu nhiên
* **EVPI** = WS - SP
* **VSS** = SP - EEV

**UI**: 3 tabs — So sánh Stage 1 SP vs EV, Stacked bar Stage 2 + Box plot, Bảng EVPI \& VSS

\---

### Module 11 — Q-Learning (RL)

**MDP**:

* **State space**: 3^4 = 81 (GDP growth × Digital × AI capacity × Unemployment, mỗi cái {0,1,2})
* **Action space**: 5 chiến lược (Truyền thống, Cân bằng, Số hóa nhanh, AI dẫn dắt, Bao trùm)
* **Reward**: `R = 0.40·ΔGDP - 0.25·ΔUnemploy - 0.20·CyberRisk - 0.15·Emission`
* **Episode**: T=10 năm

**5 actions** (phân bổ ngân sách 1000 nghìn tỷ/năm):

```python
a0: \\\[0.70, 0.10, 0.10, 0.10]  # K, D, AI, H
a1: \\\[0.40, 0.25, 0.15, 0.20]
a2: \\\[0.25, 0.45, 0.15, 0.15]
a3: \\\[0.20, 0.20, 0.45, 0.15]
a4: \\\[0.30, 0.20, 0.10, 0.40]
```

**Hyperparameters**: α=0.1, γ=0.95, ε-greedy giảm từ 1.0 → 0.05 trong 5000 episode đầu

**State update logic**:

```python
state\\\[0] = 0 if dGDP < 5.5 else (2 if dGDP > 7.0 else 1)
state\\\[1] = 0 if D < 30 else (2 if D > 50 else 1)
state\\\[2] = 0 if AI < 150 else (2 if AI > 300 else 1)
state\\\[3] = 0 if dUnemploy < 0 else (2 if dUnemploy > 1.5 else 1)
```

**UI**: 3 tabs — Learning curve (MA), So sánh chính sách bar chart + Policy trajectory, Bảng hành vi tại 4 trạng thái đặc biệt

\---

### Module 12 — Đồ Án Tổng Hợp

**5 kịch bản** (tỷ lệ I:D:AI:H):

```
S1 Cơ sở:        0.40 : 0.30 : 0.10 : 0.20
S2 Đột phá AI:   0.20 : 0.20 : 0.45 : 0.15
S3 Cân bằng vùng: Tự tính bằng LP (mỗi hạng mục ≥ 20% budget)
S4 Xanh hóa:     0.15 : 0.25 : 0.25 : 0.35
S5 Khủng hoảng:  Giống S1 nhưng Y \\\*= (1 - shock%)
S6 Custom:       Người dùng tự đặt slider
```

**7 KPI tổng hợp**:

```
GDP 2030 (tỷ USD)
Tăng trưởng TB (%/năm)
NetJob (Nghìn)
Chỉ số Xanh
Bao trùm vùng (Điểm)
Rủi ro Cyber
Rủi ro Xã hội
```

**AIDEOM-VN Index** (0-100): Chuẩn hóa MinMax rồi tổng hợp có trọng số:

```
GDP: 30%, NetJob: 20%, Xanh: 15%, Bao trùm: 15%
Cyber (đảo): 10%, XH (đảo): 10%
```

**UI**: 7 tabs — Architecture diagram (Mermaid), KPI ranking table, Phân bổ ngân sách, Radar 5 kịch bản, Risk matrix, Tornado chart, Monte Carlo fan chart

\---

## 4\. AI AGENT (GEMINI)

```python
# core/ai\\\_agent.py
import google.generativeai as genai

def get\\\_client():
    api\\\_key = os.getenv("GEMINI\\\_API\\\_KEY")
    if not api\\\_key: return None
    genai.configure(api\\\_key=api\\\_key)
    return genai.GenerativeModel("gemini-2.5-flash")

def analyze\\\_result(module\\\_name, results\\\_summary, extra\\\_context=""):
    # Prompt gồm: policy context VN + module name + kết quả + câu hỏi thảo luận
    # Trả về Markdown tiếng Việt, 3-5 đoạn
    ...

def render\\\_ai\\\_panel(module\\\_name, prompt):
    with st.expander("🤖 Phân tích AI (Gemini)", expanded=False):
        if st.button(f"▶ Chạy", key=f"ai\\\_{module\\\_name}"):
            with st.spinner("Đang phân tích..."):
                result = analyze\\\_result(module\\\_name, prompt)
            st.session\\\_state\\\[f"ai\\\_{module\\\_name}"] = result
        if key in st.session\\\_state:
            st.markdown(st.session\\\_state\\\[key])
```

**Policy context** cần inject vào mọi prompt:

* NQ 57-NQ/TW (12/2024): Đột phá KH-CN, AI, CĐS QG; mục tiêu 2030 Top 3 ĐNA về AI, KTS >30% GDP
* QĐ 749/QĐ-TTg (06/2020): Chuyển đổi số QG
* QĐ 127/QĐ-TTg (01/2021): Chiến lược AI quốc gia
* QĐ 411/QĐ-TTg (03/2022): Kinh tế số
* NQ 81/2023/QH15: Quy hoạch tổng thể quốc gia

\---

## 5\. VISUALIZATION HELPERS

```python
# core/visualization.py — Plotly-only (không dùng matplotlib trong UI)
COLORS = {
    "primary": "#6366f1",   # Indigo
    "secondary": "#a855f7", # Purple
    "accent": "#06b6d4",    # Cyan
    "success": "#10b981",
    "warning": "#f59e0b",
    "danger": "#ef4444",
    "bg": "#0f1117",
    "card": "#1a1f2e",
    "muted": "#94a3b8",
}
GRADIENT = \\\["#6366f1", "#8b5cf6", "#a855f7", "#c026d3", "#06b6d4"]

LAYOUT\\\_BASE = dict(
    paper\\\_bgcolor="rgba(15,17,23,0)",
    plot\\\_bgcolor="rgba(26,31,46,0.6)",
    font=dict(family="Inter", color="#e2e8f0"),
    xaxis=dict(gridcolor="rgba(99,102,241,0.15)"),
    yaxis=dict(gridcolor="rgba(99,102,241,0.15)"),
)
# Các hàm: bar\\\_chart, line\\\_chart, scatter\\\_pareto, radar\\\_chart, heatmap, pie\\\_chart, histogram\\\_chart
```

\---

## 6\. DARK GLASSMORPHISM UI — DESIGN SYSTEM

### 6.1. CSS Variables

```css
:root {
    --bg-1: #0f1117;
    --bg-2: #161b22;
    --primary: #6366f1;   /\\\* Indigo \\\*/
    --accent: #a855f7;    /\\\* Purple \\\*/
    --cyan: #06b6d4;
    --glass-bg: rgba(22,27,34,0.6);
    --glass-border: rgba(99,102,241,0.2);
    --text-primary: #f0f6fc;
    --text-secondary: #8b949e;
}
```

### 6.2. Key UI Patterns

**Animated gradient header** (H1):

```css
h1 {
    background: linear-gradient(90deg, #6366f1, #a855f7, #06b6d4, #6366f1);
    background-size: 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradient-shift 5s ease infinite;
}
```

**Glassmorphism sidebar**:

```css
\\\[data-testid="stSidebar"] {
    background: rgba(15,17,23,0.7) !important;
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(99,102,241,0.2);
}
```

**Metric cards hover**:

```css
div\\\[data-testid="metric-container"]:hover {
    transform: translateY(-5px) scale(1.02);
    border-color: rgba(99,102,241,0.5);
    box-shadow: 0 10px 40px rgba(99,102,241,0.2);
}
```

**Buttons**:

```css
.stButton > button {
    background: linear-gradient(135deg, rgba(99,102,241,0.9), rgba(168,85,247,0.9));
    border-radius: 10px; font-weight: 600;
    transition: all 0.3s ease;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(168,85,247,0.4);
}
```

**AI Analysis box** (custom class):

```css
.ai-box {
    background: linear-gradient(135deg, rgba(6,182,212,0.05), rgba(99,102,241,0.1));
    border-left: 4px solid #06b6d4;
    border-radius: 12px;
    padding: 1.5rem;
}
```

**Tabs**:

```css
.stTabs \\\[aria-selected="true"] {
    background: linear-gradient(135deg, #6366f1, #a855f7) !important;
    color: white !important;
}
```

### 6.3. Module Card HTML (Trang chủ)

```python
st.markdown(f"""
<div style='background: linear-gradient(135deg, rgba(99,102,241,0.1), rgba(168,85,247,0.08));
            border: 1px solid rgba(99,102,241,0.25); border-radius: 12px;
            padding: 1.2rem; margin-bottom: 1rem; min-height: 140px;'>
    <div style='font-size:1.8rem;'>{icon}</div>
    <div style='color:#a5b4fc; font-size:0.8rem; font-weight:600;'>{bai}</div>
    <div style='color:#e2e8f0; font-weight:600; font-size:0.95rem; margin:0.3rem 0;'>{title}</div>
    <div style='color:#64748b; font-size:0.78rem;'>{desc}</div>
</div>""", unsafe\\\_allow\\\_html=True)
```

\---

## 7\. PATTERNS KỸ THUẬT QUAN TRỌNG

### 7.1. Session State cho heavy computations

```python
# Không re-run tối ưu khi sidebar thay đổi
params\\\_key = f"result\\\_{param1}\\\_{param2}"
if "result" not in st.session\\\_state or st.session\\\_state.get("key") != params\\\_key:
    with st.spinner("Đang tính toán..."):
        result = solve(...)
    st.session\\\_state\\\["result"] = result
    st.session\\\_state\\\["key"] = params\\\_key
result = st.session\\\_state\\\["result"]
```

### 7.2. PuLP Solver Pattern

```python
prob = pulp.LpProblem("name", pulp.LpMaximize)
x = pulp.LpVariable("x", lowBound=0)
prob += objective\\\_expr
prob += constraint\\\_expr
prob.solve(pulp.PULP\\\_CBC\\\_CMD(msg=0))  # msg=0: im lặng

if prob.status == 1:  # Optimal
    val = pulp.value(x)
    obj = pulp.value(prob.objective)
    shadow\\\_price = prob.constraints\\\["Name"].pi
    slack = prob.constraints\\\["Name"].slack
```

### 7.3. Linearization Fairness (Min-Max gap)

```python
M = pulp.LpVariable("M\\\_max", lowBound=0)
m = pulp.LpVariable("m\\\_min", lowBound=0)
for i in range(n):
    prob += x\\\[i] <= M
    prob += x\\\[i] >= m
prob += M - m <= max\\\_gap
```

### 7.4. NSGA-II với pymoo

```python
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize as pymoo\\\_minimize

class MyProblem(ElementwiseProblem):
    def \\\_\\\_init\\\_\\\_(self):
        super().\\\_\\\_init\\\_\\\_(n\\\_var=24, n\\\_obj=4, n\\\_ieq\\\_constr=14,
                         xl=np.zeros(24), xu=np.ones(24)\\\*12000)
    def \\\_evaluate(self, x, out, \\\*args, \\\*\\\*kwargs):
        out\\\["F"] = \\\[f1, f2, f3, f4]
        out\\\["G"] = \\\[g1, g2, ...]  # ≤ 0 means feasible

algo = NSGA2(pop\\\_size=50, crossover=SBX(eta=15), mutation=PM(eta=20))
res = pymoo\\\_minimize(problem, algo, ("n\\\_gen", 50), seed=42, verbose=False)
F = res.F  # Shape (n\\\_solutions, 4)
X = res.X  # Shape (n\\\_solutions, 24)
```

### 7.5. SciPy NLP (Module 8)

```python
from scipy.optimize import minimize

def objective(I\\\_flat, shock\\\_year=None):
    # Simulate và trả về -welfare
    ...

bounds = \\\[(100, 10000) for \\\_ in range(4 \\\* T)]
cons = {'type': 'ineq', 'fun': lambda x: constraint(x)}
res = minimize(objective, x0, method='SLSQP',
               bounds=bounds, constraints=cons,
               options={'maxiter': 200, 'ftol': 1e-4})
```

\---

## 8\. DATA LOADER PATTERN

```python
# core/data\\\_loader.py
from pathlib import Path
DATA\\\_DIR = Path(\\\_\\\_file\\\_\\\_).parent.parent / "data"

@st.cache\\\_data
def load\\\_macro(): return pd.read\\\_csv(DATA\\\_DIR / "vietnam\\\_macro\\\_2020\\\_2025.csv").dropna(how="all")

@st.cache\\\_data
def load\\\_sectors(): return pd.read\\\_csv(DATA\\\_DIR / "vietnam\\\_sectors\\\_2024.csv").dropna(how="all")

@st.cache\\\_data
def load\\\_regions(): return pd.read\\\_csv(DATA\\\_DIR / "vietnam\\\_regions\\\_2024.csv").dropna(how="all")
```

\---

## 9\. RUBRIC \& SCORING (Bài 12)

|Hạng mục|Trọng số|
|-|-|
|Mô hình toán học (đúng đắn, ràng buộc đầy đủ)|20%|
|Chất lượng mã nguồn (modular, test, version control)|20%|
|Dữ liệu Việt Nam (≥3 nguồn chính thức, đúng ngữ cảnh)|15%|
|Phân tích chính sách (liên hệ NQ/QĐ)|20%|
|Dashboard (≥4 tab, interactive parameters)|15%|
|Báo cáo \& thuyết trình|10%|

**Sản phẩm bàn giao Bài 12**:

* Mã nguồn ≥1500 dòng trên GitHub + README + requirements.txt
* Dashboard chạy local hoặc deploy Streamlit Cloud
* Báo cáo 15-25 trang + 5 hình + 4 bảng kết quả
* Slide 15 slides + thuyết minh 20 phút
* Video demo 3-5 phút

\---

## 10\. SIDEBAR DESIGN STANDARD

Mỗi module cần có sidebar controls gồm:

1. **Section header**: `st.sidebar.markdown("### ⚙️ Tham số")`
2. **Number inputs** cho budget/threshold
3. **Sliders** cho hệ số/tham số
4. **Checkboxes** cho enable/disable scenarios
5. **Radio** cho lựa chọn strategy

Format nhất quán:

```python
st.sidebar.markdown("### ⚙️ Tham số \\\[Tên Module]")
budget = st.sidebar.number\\\_input("Label (đơn vị)", min, max, default, step, key="unique\\\_key")
param = st.sidebar.slider("Label", min, max, default, step, key="unique\\\_key")
toggle = st.sidebar.checkbox("Label", value=False, key="unique\\\_key")
```

\---

## 11\. POLICY REFERENCES (Dùng trong mọi thảo luận)

|Văn bản|Nội dung chính|Liên quan module|
|-|-|-|
|NQ 57-NQ/TW (12/2024)|Đột phá KH-CN, AI; Top 3 ĐNA về AI vào 2030; KTS >30% GDP|M1, M3, M5, M12|
|QĐ 749/QĐ-TTg (2020)|Chuyển đổi số QG 2025-2030|M2, M3|
|QĐ 127/QĐ-TTg (2021)|Chiến lược AI quốc gia đến 2030|M6, M7|
|QĐ 411/QĐ-TTg (2022)|Kinh tế số và xã hội số|M2, M4|
|NQ 81/2023/QH15|Quy hoạch tổng thể QG, phát triển vùng|M4, M7|
|Cam kết COP26|Net zero 2050|M7, M12|

\---

## 12\. NÂNG CẤP SÁNG TẠO (Đã implement, có thể tái dùng)

|Module|Visualization sáng tạo|
|-|-|
|M1|Waterfall chart phân rã tăng trưởng 2024-2025|
|M2|Gauge chart "Cam kết tối thiểu / Tổng ngân sách"|
|M4|Treemap phân bổ ngân sách vùng|
|M5|Network graph quan hệ dự án (nodes + edges)|
|M6|Bubble chart TOPSIS (x=C\*, y=GRDP, size=FDI)|
|M7|MRS (Marginal Rate of Substitution) table|
|M8|Animated bar chart phân bổ đầu tư theo năm (px.bar + animation\_frame)|
|M9|Job Polarization curve (bell → U-shape)|
|M10|Box plot phân tán rủi ro Stage 2|
|M11|Policy trajectory chart (sequence of actions 2026-2035)|
|M12|Tornado chart + Monte Carlo fan chart (P10/P50/P90)|

\---

## 13\. LƯU Ý KỸ THUẬT QUAN TRỌNG

1. **Tất cả charts dùng Plotly** với `paper\\\_bgcolor="rgba(0,0,0,0)"` và `plot\\\_bgcolor="rgba(0,0,0,0)"` để trong suốt trên nền dark
2. **Không dùng form tags** trong Streamlit — dùng st.button + on\_click
3. **Unique keys** cho mọi widget: `key=f"module\\\_param"` để tránh DuplicateWidgetID
4. **st.cache\_data** cho data loading, `st.session\\\_state` cho heavy computation results
5. **PuLP msg=0** để không print log ra Streamlit
6. **pymoo verbose=False** và `seed=42` cho reproducibility
7. **AI Panel**: Chỉ gọi Gemini khi user bấm button, store result in session\_state
8. **Gradient colors** cho colorscale Plotly: `\\\[\\\[0, "#0f1117"], \\\[0.5, "#6366f1"], \\\[1, "#06b6d4"]]`
9. **NSGA-II**: `eliminate\\\_duplicates=True` để tránh nghiệm trùng lặp
10. **SciPy SLSQP**: `ftol=1e-4` và `maxiter=200` cho bài toán NLP 40 biến có thể chấp nhận được

You are an expert UI/UX Frontend Developer. Build a web dashboard/interface based on the strict design system and color palette provided below.

1. Global Color Palette (Hex Codes):
Please set up the following CSS variables for the theme:

--color-base-1: #FF6347 (Darkest, use for Primary actions, active states, key highlights)

--color-base-2: #FF714C (Use for hover states on primary buttons)

--color-base-3: #FF7F50 (Use for secondary elements, badges)

--color-base-4: #FF9F7C (Use for borders, dividers, subtle accents)

--color-base-5: #FFBFA8 (Use for secondary backgrounds, card headers)

--color-base-6: #FFDFD4 (Lightest, use for main surface areas, card backgrounds)

--text-dark: #3A1A14 (Must use a very dark warm brown/black for text readability against the bright palette).

2. Background Settings:

The global background of the body/main container must use this specific image: background-image: url('https://i.pinimg.com/736x/ce/b5/5c/ceb55c4a6aa4f9ff7463e66d210b0d0e.jpg');

Set background-size: cover;, background-position: center;, background-attachment: fixed;.

Crucial UI Rule: Because the background is an image, all UI elements (Cards, Containers, Sidebar, Header) MUST have a solid or semi-transparent background to ensure text readability. Use background-color: rgba(255, 223, 212, 0.9); (based on --color-base-6) or solid white #FFFFFF for content cards. Add a subtle box-shadow to separate cards from the background.

3. Data Visualization / Chart Rules:
All charts (Bar, Pie, Line, Doughnut) must strictly use the palette colors. To prevent colors from blending together and to maintain high readability, apply the colors in this specific alternating contrast sequence:

Data point 1: #FF6347 (Darkest)

Data point 2: #FFDFD4 (Lightest)

Data point 3: #FF7F50 (Medium Dark)

Data point 4: #FFBFA8 (Medium Light)

Data point 5: #FF714C (Dark)

Data point 6: #FF9F7C (Light)

Chart tooltips and gridlines should use --color-base-4 or --color-base-5 with low opacity.

4. Styling & Components:

Buttons: Background --color-base-1, Text White. Hover: --color-base-2.

Border radius: Use soft, rounded corners (e.g., 12px or 16px) to match the warm, coral tones.

Typography: Clean sans-serif font (Inter or Roboto).

Task: Generate a responsive web interface (e.g., a dashboard layout with at least 2 charts, stats cards, and a sidebar/navbar) strictly following these rules.
