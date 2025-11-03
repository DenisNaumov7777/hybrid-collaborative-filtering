# 🎬 Hybrid Collaborative Filtering Recommender System  
### From Linear Ratings to Logistic Engagement Modeling  
_Author: **Denis Naumov**_

---

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue" alt="Python"/>
  <img src="https://img.shields.io/badge/Numpy-Scientific%20Computing-orange" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-green" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="License"/>
</p>

---

## 🧭 Overview

This project implements a **hybrid recommender system** combining two key approaches:  
- 🎬 **Linear Collaborative Filtering (MSE-based)** — predicts *ratings* (1–5 stars).  
- 🧠 **Binary Collaborative Filtering (Logistic-based)** — predicts *engagement probability* (like / click / view).  

It explores how modern recommender systems evolve  
from explicit feedback (ratings) → to implicit feedback (user behavior).  
Used in platforms like **Netflix**, **YouTube**, and **Amazon**.

---

## 🧩 1. Linear Collaborative Filtering

### 🔹 Prediction Formula

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?\hat{y}^{(i,j)}=w^{(j)}\cdot%20x^{(i)}+b^{(j)}" alt="Linear CF formula"/>
</p>

Each user **j** has preference vector \( w^{(j)} \),  
each movie **i** has feature vector \( x^{(i)} \).  
Their dot product gives the **predicted rating**.

---

### 🔹 Cost Function

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?J(X,W,b)=\frac{1}{2}\sum_{(i,j):r(i,j)=1}\left(w^{(j)}\cdot%20x^{(i)}+b^{(j)}-y^{(i,j)}\right)^2+\frac{\lambda}{2}\left(\sum_i\|x^{(i)}\|^2+\sum_j\|w^{(j)}\|^2\right)" alt="Linear CF cost function"/>
</p>

This minimizes the **Mean Squared Error (MSE)**  
between predicted and actual user ratings.

---

## 🧠 2. Binary Collaborative Filtering (Logistic Model)

Many platforms don’t collect ratings — instead, they infer user interest:  

| User Action | Label |
|--------------|--------|
| Clicked / Liked / Watched | 1 |
| Ignored | 0 |
| Not Shown | ? |

We now model the probability of user engagement:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?P(y^{(i,j)}=1)=g(w^{(j)}\cdot%20x^{(i)}+b^{(j)}),\quad%20g(z)=\frac{1}{1+e^{-z}}" alt="Logistic probability model"/>
</p>

---

### 🔹 Logistic Cost Function

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?J(X,W,b)=-\sum_{(i,j):r(i,j)=1}\Big[y^{(i,j)}\log(\hat{y}^{(i,j)})+(1-y^{(i,j)})\log(1-\hat{y}^{(i,j)})\Big]+\frac{\lambda}{2}\left(\sum_i\|x^{(i)}\|^2+\sum_j\|w^{(j)}\|^2\right)" alt="Logistic CF cost"/>
</p>

This uses **binary cross-entropy**  
to measure how well predicted engagement probabilities match actual user actions.

---

## ⚙️ 3. Training via Gradient Descent

Both models are optimized by minimizing cost  
with respect to:
- 🎞️ Movie features → \( x^{(i)} \)  
- 👤 User preferences → \( w^{(j)} \)  
- ⚖️ User biases → \( b^{(j)} \)

until convergence of the cost function.

---

## 💻 Implementation Example

```python
=== 🎬 Linear CF Training ===
[Linear] Iter    0 | Cost = 48.7003
[Linear] Iter  500 | Cost = 6.3102
[Linear] Iter 1000 | Cost = 5.0259

=== 🧠 Binary CF Training ===
[Binary] Iter    0 | Cost = 5.1756
[Binary] Iter  500 | Cost = 1.4021
[Binary] Iter 1000 | Cost = 1.1839

✅ Final Linear CF Cost: 5.0259
✅ Final Binary CF Cost: 1.1839


📊 4. Visualization

Training convergence example:

<p align="center"> <img src="assets/plot_costs.png" alt="Training Curve" width="550"/> </p>

| Model        | Type     | Target         | Cost Function | Final Cost |
| ------------ | -------- | -------------- | ------------- | ---------- |
| 🎬 Linear CF | Explicit | Ratings (1–5)  | MSE           | ≈ 5.0      |
| 🧠 Binary CF | Implicit | Likes / Clicks | Cross-Entropy | ≈ 1.1      |


🧮 5. Example Dataset

Synthetic 3×2 dataset used in training:

| Movie           | User1 | User2 |
| --------------- | ----- | ----- |
| Love at Last    | 5     | 4     |
| Romance Forever | 4     | 5     |
| Car Chases      | 1     | 0     |


🧰 Technologies

🐍 Python 3.11+

⚙️ NumPy – vectorized linear algebra

📈 Matplotlib – cost visualization

🧾 LaTeX (Codecogs) – math rendering for GitHub


🚀 How to Run

git clone https://github.com/DenisNaumov7777/hybrid-collaborative-filtering.git
cd hybrid-collaborative-filtering
python3 train_collaborative_filtering.py


🧩 Future Work

Implement matrix factorization with momentum

Add adaptive learning rates (Adam / RMSProp)

Extend to Neural Collaborative Filtering (NCF)

Integrate with MovieLens dataset

Visualize learned embeddings in 2D latent space



📜 License

Released under the MIT License
.
© 2025 Denis Naumov