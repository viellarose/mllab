import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression
from sklearn.tree import DecisionTreeRegressor

X, y = make_regression(n_samples=100, n_features=1, noise=10)

regressor = DecisionTreeRegressor()

regressor.fit(X, y)

y_pred = regressor.predict([[1]])

print("Prediction:", y_pred)

X_grid = np.arange(X.min(), X.max(), 0.01)
X_grid = X_grid.reshape(len(X_grid), 1)

plt.scatter(X, y, color='red')

plt.plot(X_grid,
         regressor.predict(X_grid),
         color='blue')

plt.title("Decision Tree Regression")
plt.xlabel("X")
plt.ylabel("Y")

plt.show()