import pandas as pd
data=pd.read_csv('penguins_size.csv')
print(data.head())
data.dropna(inplace=True)
#print(data.isnull().sum())
sex=pd.get_dummies(data['sex'],drop_first=True)
df=pd.get_dummies(data['island'],drop_first=True)
data=pd.concat([data,sex,df],axis=1)
#print(data.head())
data.drop(['sex','island'],inplace=True,axis=1)
y=data['species']
y=y.map({'Adelie':0,'Chinstrap':1,'Gentoo':2})
#print(y.head())
data.drop(['species'],inplace=True,axis=1)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(data, y, test_size=0.10, random_state=0)
from sklearn.ensemble import RandomForestClassifier
rcla=RandomForestClassifier(criterion='entropy',n_estimators=7,random_state=0)
rcla.fit(X_train,y_train)
pre=rcla.predict(X_test)
from sklearn.metrics import accuracy_score
print(accuracy_score(pre,y_test))