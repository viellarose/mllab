import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression

X, y = make_regression(n_samples=50, n_features=1, noise=10)

X = X.reshape(-1,1)

liner = LinearRegression()

liner.fit(X,y)

y_pred = liner.predict(X)

plt.scatter(X,y)
plt.plot(X,y_pred,color='red')
plt.show()