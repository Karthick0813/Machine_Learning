import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
cancer=load_breast_cancer()
df1=pd.DataFrame(cancer['data'],columns=cancer['feature_names'])
df2=pd.DataFrame(cancer['target'],columns=['Cancer'])
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
sc.fit(df1)
dfsc=sc.transform(df1)
df3=pd.DataFrame(dfsc,columns=df1.columns)
print(df3.head())
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df3,df2, test_size=0.25, random_state=0)
from sklearn.neighbors import KNeighborsClassifier
k=KNeighborsClassifier(n_neighbors=39)
k.fit(X_train,y_train)
pre=k.predict(X_test)
from sklearn.metrics import accuracy_score
print(accuracy_score(pre,y_test))
'''
from sklearn.metrics import accuracy_score
for i in range(1,40):
    k=KNeighborsClassifier(n_neighbors=i)
    k.fit(X_train,y_train)
    pre=k.predict(X_test)
    print(accuracy_score(pre,y_test),end=' ')
'''