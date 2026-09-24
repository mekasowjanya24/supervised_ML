from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures#=ym1x+m2x^2+c
import numpy as np
import matplotlib.pyplot as plt


x=np.array([[1],[2],[3],[4],[5]])
y=np.array([50,20,175,10,1444])#irregular(non-straightline)

#normal dat to ploynomail data
poly=PolynomialFeatures(degree=2)
x_poly=poly.fit_transform(x)#(fit=pretrain &transform(converting)) [[1],[2],[3]....]--->[[1,1,1],[2,2,4],[3,3,9]....]degrees of data

model=LinearRegression()
model.fit(x_poly,y)
print(model.coef_[0])
print(model.intercept_)

prediction=model.predict(poly.transform(np.array([[6]])))
print(prediction[0])
x_line=np.array([[1],[2],[3],[4],[5],[6],[7]])
y_line=model.predict(poly.transform(x_line))
plt.plot(x_line,y_line)
plt.scatter(x_line,y_line,s=10)
plt.show()
