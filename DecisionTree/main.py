#BaseModel-define schema((rules&regulations)
from pydantic import BaseModel
from sklearn.tree import DecisionTreeClassifier#ml algo
import pandas as pd
import matplotlib.pyplot as plt
from fastapi import FastAPI

data=pd.read_excel("DecisionTreeDATASET.xlsx")
df=pd.DataFrame(data)
print(df.head())

x=df[["weather","temperature"]]
y=df["play"]

model=DecisionTreeClassifier()
model.fit(x,y)#this cal gini val(0.98)
'''
here in decisiontreeclasifier-gini val is calculated
gini=1-(prob(play)^2-prob(play)^2)
if gini is
        0(all are play or al are not play)
        1(same paly &not play)
        other val-->impure data
model trains using this gini val
'''

plt.scatter(df["weather"],df["play"],color="black")#(weather->0=rainy,1=cloudy,2=sunny)(paly->1=play,0=notplay)
#plt.show()

class Game(BaseModel):
    weather:int
    temperature:int


app = FastAPI()
@app.post("/game")
def game(input:Game):
    res=model.predict([[input.weather,input.temperature]])
    return {
        "decision":int(res[0])
    }

#to run program
'''
python -m uvicorn main:app --reload(command)
output-(http://127.0.0.1:8000/docs)
put weather,temp-check decision

'''