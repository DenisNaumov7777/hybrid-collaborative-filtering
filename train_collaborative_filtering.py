"""
🎬 Hybrid Collaborative Filtering Recommender System
---------------------------------------------------
Author: Denis Naumov
Description:
    Unified training script for Linear (rating-based)
    and Binary (logistic) collaborative filtering models.
"""

import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# 🧩 Common helpers
# =========================================================

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def plot_costs(costs_linear, costs_binary):
    plt.figure(figsize=(8, 5))
    plt.plot(costs_linear, label="🎬 Linear CF (MSE)", linewidth=2)
    plt.plot(costs_binary, label="🧠 Binary CF (Cross-Entropy)", linewidth=2)
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.title("📉 Collaborative Filtering Training Dynamics")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# =========================================================
# 🎬 Linear Collaborative Filtering (MSE)
# =========================================================

def compute_cost_linear(X, W, b, Y, R, lambd=0.1):
    predictions = X @ W.T + b
    error = (predictions - Y) * R
    J = 0.5 * np.sum(error ** 2) + (lambd / 2) * (np.sum(W ** 2) + np.sum(X ** 2))
    return J


def gradient_descent_linear(X, W, b, Y, R, alpha=0.01, lambd=0.1, num_iters=1000):
    cost_history = []
    for it in range(num_iters):
        predictions = X @ W.T + b
        error = (predictions - Y) * R

        dX = error @ W + lambd * X
        dW = error.T @ X + lambd * W
        db = np.sum(error, axis=0)

        X -= alpha * dX
        W -= alpha * dW
        b -= alpha * db

        if it % 50 == 0 or it == num_iters - 1:
            cost = compute_cost_linear(X, W, b, Y, R, lambd)
            cost_history.append(cost)
            print(f"[Linear] Iter {it:4d} | Cost = {cost:.4f}")

    return X, W, b, cost_history


# =========================================================
# 🧠 Binary Collaborative Filtering (Logistic)
# =========================================================

def compute_cost_binary(X, W, b, Y, R, lambd=0.1):
    Z = X @ W.T + b
    A = sigmoid(Z)
    eps = 1e-8
    term = -(Y * np.log(A + eps) + (1 - Y) * np.log(1 - A + eps))
    J = np.sum(term * R) + (lambd / 2) * (np.sum(W ** 2) + np.sum(X ** 2))
    return J


def gradient_descent_binary(X, W, b, Y, R, alpha=0.05, lambd=0.1, num_iters=1000):
    cost_history = []
    for it in range(num_iters):
        Z = X @ W.T + b
        A = sigmoid(Z)
        error = (A - Y) * R

        dX = error @ W + lambd * X
        dW = error.T @ X + lambd * W
        db = np.sum(error, axis=0)

        X -= alpha * dX
        W -= alpha * dW
        b -= alpha * db

        if it % 50 == 0 or it == num_iters - 1:
            cost = compute_cost_binary(X, W, b, Y, R, lambd)
            cost_history.append(cost)
            print(f"[Binary] Iter {it:4d} | Cost = {cost:.4f}")

    return X, W, b, cost_history


# =========================================================
# 🚀 Main Training Function
# =========================================================

def main():
    np.random.seed(7)

    # Synthetic dataset (3 movies × 2 users)
    Y = np.array([[5, 4],
                  [4, 5],
                  [1, 0]], dtype=float)
    R = (Y != 0).astype(int)

    # Random init
    X = np.random.randn(3, 2)
    W = np.random.randn(2, 2)
    b = np.zeros(2)

    print("\n=== 🎬 Linear CF Training ===")
    X_lin, W_lin, b_lin, costs_linear = gradient_descent_linear(
        X.copy(), W.copy(), b.copy(), Y, R, alpha=0.005, num_iters=1000
    )

    # Convert to binary (implicit feedback)
    Y_bin = (Y >= 3).astype(float)

    print("\n=== 🧠 Binary CF Training ===")
    X_bin, W_bin, b_bin, costs_binary = gradient_descent_binary(
        X.copy(), W.copy(), b.copy(), Y_bin, R, alpha=0.05, num_iters=1000
    )

    print("\n✅ Final Linear CF Cost:", round(costs_linear[-1], 4))
    print("✅ Final Binary CF Cost:", round(costs_binary[-1], 4))

    # Plot training dynamics
    plot_costs(costs_linear, costs_binary)


if __name__ == "__main__":
    main()
