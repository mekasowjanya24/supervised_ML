from sklearn.linear_model import LinearRegression#y=mx+c,y=m1x1+m2x2+m3x3+c
import numpy as np
import matplotlib.pyplot as plt

#(dist,pass,waiting)
x=np.array([[2,1,0],
            [3,2,5],
            [5,1,2],
            [6,3,5],
            [8,2,10]])#n0.0f km,no.of.passengers,no.of.waiting
#cost of travelling(fare)
y=np.array([70,100,130,160,210])


model=LinearRegression()
model.fit(x,y)

print(f"dist slope(m1): {model.coef_[0]}")
print(f"pass slope(m2): {model.coef_[1]}")
print(f"waiting slope(m3): {model.coef_[2]}")
print(f"const /bais: {model.intercept_}")

prediction=model.predict([[7,2,5]])

print(f"predicted output for[7,2,5]: {prediction[0]}")


x_line=np.array([[2,1,0],
            [3,2,5],
            [5,1,2],
            [6,3,5],
            [8,2,10],[7,2,5]])
y_line=model.predict(x_line)
y_pred = model.predict(x_line)
plt.scatter(range(len(y_pred)), y_pred, color='blue')

plt.show()
