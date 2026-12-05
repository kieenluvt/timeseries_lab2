# Bài tập nâng cao: Mô hình SARIMA trên dataset AirPassengers

## 1. Giới thiệu

Tài liệu này mô tả quy trình xây dựng mô hình **SARIMA** để dự báo số hành khách hàng không quốc tế theo tháng (**Dataset 2 – AirPassengers**), đồng thời đối chiếu và so sánh hiệu quả dự báo với mô hình **ARIMA** thông thường.

| Thông tin | Giá trị |
| :--- | :--- |
| **Dataset** | AirPassengers – Monthly Airline Passengers |
| **Giai đoạn** | 1949 – 1960 |
| **Số quan sát** | 144 |
| **Tần suất** | Hàng tháng (Monthly) |
| **Chu kỳ mùa vụ** | $s = 12$ |
| **Nguồn dữ liệu** | `https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv` |

* **Tham số gợi ý của đề bài:** $s = 12$, $d = 1$ (loại xu hướng/trend), $D = 1$ (loại mùa vụ/seasonality).

---

## 2. Cấu trúc thư mục

```text
notebooks/
├── 01_ve_chuoi_thoi_gian.ipynb
├── 02_adf_chuoi_goc.ipynb
├── 03_sai_phan.ipynb
├── 04_acf_pacf.ipynb
├── 05_fit_sarima.ipynb
├── 06_forecast_danh_gia.ipynb
└── 07_so_sanh_arima.ipynb
sarima_airpassengers.py        # bản gộp toàn bộ 7 bước trong một file
```

> **Lưu ý:** Mỗi notebook được thiết kế để chạy độc lập; phần đầu của mỗi notebook đã có sẵn đoạn mã tải dữ liệu và chia tập huấn luyện/kiểm tra (`train`/`test`). Cần có kết nối internet để tải dataset trực tiếp từ GitHub.

---

## 3. Mô tả dữ liệu

* **Dataset:** AirPassengers — số hành khách hàng không quốc tế theo tháng.
* **Thời gian & quy mô:** Giai đoạn `01/1949 – 12/1960`, gồm `144` quan sát với tần suất hàng tháng.
* **Cấu trúc dữ liệu:** Gồm 2 cột chính là `Month` (tháng) và `Passengers` (số hành khách), không có giá trị thiếu.
* **Đặc điểm chuỗi thời gian:**
  * **Xu hướng:** Tăng đều theo thời gian, từ khoảng `110` lên hơn `600` hành khách.
  * **Mùa vụ:** Lặp lại theo chu kỳ `12` tháng (đỉnh thường rơi vào khoảng tháng 7–8, đáy khoảng tháng 11). Biên độ mùa vụ tăng dần theo thời gian, cho thấy đặc trưng **mùa vụ nhân** (*multiplicative*).
  * **Tính dừng:** Chuỗi gốc không dừng (kiểm định ADF không bác bỏ giả thuyết $H_0$).
* **Ý nghĩa & định hướng xử lý:** Cần sử dụng mô hình SARIMA ($s = 12$) kết hợp sai phân $d = 1$, $D = 1$. Việc lấy logarit tự nhiên cũng là một hướng cải thiện đáng cân nhắc để ổn định phương sai.
* **Chia dữ liệu:** Chia theo thứ tự thời gian, gồm:
  * **Tập `train`:** 120 tháng đầu (1949–1958).
  * **Tập `test`:** 24 tháng cuối (1959–1960).

---

## 4. Quy trình thực hiện

### Bước 1. Vẽ chuỗi thời gian và nhận diện mùa vụ
* **Notebook:** `01_ve_chuoi_thoi_gian.ipynb`
* Vẽ biểu đồ chuỗi thời gian gốc và thực hiện phân rã (`seasonal_decompose`) thành các thành phần: xu hướng (`trend`), mùa vụ (`seasonal`), và phần dư (`residual`).
* Nhận diện chuỗi có xu hướng tăng và mùa vụ lặp lại mỗi 12 tháng.
* Xác nhận biên độ mùa vụ tăng dần theo thời gian $\rightarrow$ mô hình mùa vụ **nhân** (*multiplicative*).

### Bước 2. Kiểm định ADF trên chuỗi gốc
* **Notebook:** `02_adf_chuoi_goc.ipynb`
* Giả thuyết $H_0$: chuỗi có nghiệm đơn vị (chuỗi không dừng).
* Nếu `p-value > 0.05`: không bác bỏ $H_0$, kết luận chuỗi **không dừng**.
* Với AirPassengers, chuỗi gốc không dừng nên cần thực hiện phép lấy sai phân.

### Bước 3. Sai phân thường và sai phân mùa vụ
* **Notebook:** `03_sai_phan.ipynb`
* Thực hiện sai phân thường `diff(1)` để loại bỏ xu hướng ($d = 1$).
* Thực hiện sai phân mùa vụ `diff(12)` để loại bỏ yếu tố mùa vụ ($D = 1$, $s = 12$).
* Chạy lại kiểm định ADF trên chuỗi sau khi lấy sai phân; kỳ vọng `p-value < 0.05` để xác nhận chuỗi đã **dừng**.

### Bước 4. ACF / PACF và xác định $(p, q, P, Q)$
* **Notebook:** `04_acf_pacf.ipynb`
* Vẽ đồ thị ACF và PACF của chuỗi đã lấy sai phân ($d = 1, D = 1$) với 36 độ trễ (`lags = 36`).

| Quan sát | Kết luận |
| :--- | :--- |
| ACF có spike rõ tại lag 1 | $q = 1$ |
| ACF có spike rõ tại lag 12 | $Q = 1$ |
| PACF giảm dần, không cắt rõ | $p = 0, P = 0$ |

* **Mô hình đề xuất:** $\text{SARIMA}(0,1,1)(0,1,1)_{12}$, hay còn gọi là mô hình *"airline"*.

### Bước 5. Fit mô hình SARIMA
* **Notebook:** `05_fit_sarima.ipynb`
* Chia dữ liệu: `train` gồm 120 tháng đầu, `test` gồm 24 tháng cuối.
* Huấn luyện mô hình bằng `statsmodels.tsa.statespace.sarimax.SARIMAX`:

```python
SARIMAX(
    train,
    order=(0, 1, 1),
    seasonal_order=(0, 1, 1, 12),
    enforce_stationarity=False,
    enforce_invertibility=False,
).fit(disp=False)
```

* Kiểm tra phần dư bằng `plot_diagnostics()`: phần dư kỳ vọng có tính chất tương tự nhiễu trắng (không tự tương quan, phân phối gần chuẩn).

### Bước 6. Dự báo và đánh giá
* **Notebook:** `06_forecast_danh_gia.ipynb`
* Dự báo cho 24 tháng trên tập `test`, đi kèm khoảng tin cậy.
* Đánh giá chất lượng dự báo qua hai thước đo:

$$\text{MAE} = \frac{1}{n} \sum_{t=1}^{n} |y_t - \hat{y}_t|$$

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{t=1}^{n} (y_t - \hat{y}_t)^2}$$

### Bước 7. So sánh với ARIMA
* **Notebook:** `07_so_sanh_arima.ipynb`
* Lựa chọn mô hình $\text{ARIMA}(p,1,q)$ với $p, q \in \{0,\dots,3\}$ có chỉ số **AIC** thấp nhất trên tập `train`.
* Do không có thành phần mùa vụ, dự báo của ARIMA thường có xu hướng tiệm cận gần giống một đường xu hướng.
* So sánh **MAE** và **RMSE** của hai mô hình trên cùng tập `test` và vẽ biểu đồ dự báo chung để trực quan hóa.

| Mô hình | MAE | RMSE |
| :--- | :--- | :--- |
| $\text{ARIMA}(p,1,q)$ | *(điền sau khi chạy)* | *(điền sau khi chạy)* |
| $\text{SARIMA}(0,1,1)(0,1,1)_{12}$ | *(điền sau khi chạy)* | *(điền sau khi chạy)* |

---

## 5. Nhận xét kỳ vọng

* **SARIMA** bám sát các đỉnh và đáy theo chu kỳ mùa vụ nên đạt sai số thấp hơn **ARIMA** rõ rệt.
* **ARIMA** chỉ nắm bắt được xu hướng chung và bỏ qua biến động mùa vụ.
* **Kết luận chính:** Với các chuỗi dữ liệu có tính mùa vụ mạnh như AirPassengers, cần sử dụng mô hình có thành phần mùa vụ như SARIMA để đạt độ chính xác dự báo tốt hơn.