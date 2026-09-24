from sklearn.ensemble import RandomForestClassifier

x = [
    [1,20],
    [2,30],
    [3,40],
    [4,50],
    [5,60],
    [6,65],
    [7,70],
    [8,74],
    [4,75],
    [5,80],
    [6,85],
    [7,90],
    [8,95]
]#no.of studied,attende

y = [0,0,0,0,0,0,0,0,1,1,1,1,1]#fail/pass

model=RandomForestClassifier(n_estimators=11,random_state=42)

model.fit(x,y)

prediction=model.predict([[5,26]])
print(prediction[0])