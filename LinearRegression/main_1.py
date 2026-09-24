from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt

#feature (input)
x=np.array([[1],[2],[3],[4],[5]])
#label(output)
y=np.array([[50],[70],[90],[110],[130]])

model=LinearRegression()
model.fit(x,y)

print(model.coef_[0])#slope
print(model.intercept_)#const

prediction1=model.predict([[6]])
print(prediction1)
prediction2=model.predict([[7]])
print(prediction2)

plt.scatter(x,y,label="actaul data")
x_line=np.array([[1],[2],[3],[4],[5],[6],[6],[7],[8]])
y_line=model.predict(x_line)
plt.plot(x_line,y_line)


#marking new one
plt.scatter(6,prediction1[0],marker="*",s=100,label=f"prediction price:{prediction1[0][0]:.0f}")
plt.show()