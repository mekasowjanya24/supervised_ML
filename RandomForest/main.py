from sklearn.datasets import load_iris
#load_iris is predefined fun and provides ready made dataset(flowers)
from sklearn.model_selection import train_test_split
#train_test_split() predefined fun used to divide train(80%)&test(20%)
from sklearn.ensemble import RandomForestClassifier
#RandomForestClassifier is model to build randomforest application->(scikit-learn{avg,std dev,wt.std dev,reduction stdev})
from sklearn.metrics import accuracy_score,classification_report
#accuracy,precision,recall,f1 score

iris=load_iris();
print(iris)

x=iris.data#sepal-len,width &petal-len,width
y=iris.target#3 flowers(setosa,versicolor,virginica)

print("features: ")
print(iris.feature_names)

print("classes: ")
print(iris.target_names)


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#random_state=every time same randonm set

print("training sample: ",len(x_train))
print("test sample: ",len(x_test))

model=RandomForestClassifier(n_estimators=100,max_features="sqrt",bootstrap=True,random_state=42)
#n_estimator=no.of decision trees,max_features=no.of inputs randomly selected,bootstrap=This creates different trees and contributes to the diversity of the Random Forest

model.fit(x_train,y_train)
print("\ntraining done ")

y_pred=model.predict(x_test)

accuracy=accuracy_score(y_test,y_pred)
print("\n accuracy:",accuracy)

print("classification_report: ")
print(classification_report(y_test,y_pred,target_names=iris.target_names))
#target_names=iris.target_names=>actual names


#Prints each feature and its importance.
for name,importance in zip(
    iris.feature_names,
    model.feature_importances_
):
    print(f"{name}:{importance:.3f}")

#predicytion for new data

sepal_length=float(input("\n enter sepal len: "))
sepal_width=float(input("\n enter sepal width: "))
petal_length=float(input("\n enter petal len: "))
petal_width=float(input("\n enter petal width: "))

new_flower=[[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]]

prediction=model.predict(new_flower)

print("\n predicted flowwr:" ,iris.target_names[prediction[0]])