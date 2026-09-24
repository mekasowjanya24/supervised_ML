from sklearn.linear_model import LinearRegression
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df=pd.read_csv("fare.csv")
x=df[["distance"]]
y=df[["fare"]]
'''print(x)
print(y)'''

model=LinearRegression()
model.fit(x,y)
print(f"slope/m/coef{model.coef_[0]}")
print(f"intercept/const{model.intercept_}")

prediction=model.predict([[6]])
print(prediction[0])

#scater
plt.scatter(x,y,label="actual data")
#plt.plot(x,y) for 5 records
x_line=np.array([[1],[2],[3],[4],[5],[6],[7],[8]])
y_line=model.predict(x_line)


plt.plot(x_line,y_line,label="regression_line")
plt.scatter(6,prediction[0],marker="*",s=100,c="red",label="fare")
plt.show()
