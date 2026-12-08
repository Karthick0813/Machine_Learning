import pandas as pd
data=pd.read_csv("/Users/karthickb/Downloads/suv_data.csv")
print(data.head())
x=data.iloc[:,[2,3]]
y=data.iloc[:,4]
from sklearn.model_selection import train_test_split
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=0)
from sklearn.linear_model import LogisticRegression
logmodel=LogisticRegression(random_state=0)
logmodel.fit(xtrain,ytrain)
res=logmodel.predict([[32,150000]])
if res[0]==1:
    print('Buy')
else:
    print("Don't Buy")
pre=logmodel.predict(xtest)
from sklearn.metrics import accuracy_score
print(accuracy_score(ytest,pre))