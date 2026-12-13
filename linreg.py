import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
data=pd.read_csv('sample.csv')
print(data.head())
x=data.values('x')
y=data.values('y')
xmean=np.mean(x)
ymean=np.mean(y)
num,dnom=0,0
for i in range(len(data)):
    num+=(x[i]-xmean)*(y[i]-ymean)
    dnom+=(x[i]-xmean)**2
m=num/dnom
c=ymean-m*xmean
print(m,c)
maxx=np.max(x)+100
minn=np.min(x)-100
x1=np.linspace(maxx,minn,1000)
y1=m*x+c
plt.plot(x1,y1,color='g',label='Reg')
plt.scatter(x,y,color='r',label='Scatter')
plt.xlabel('x')
plt.ylabel('y')
plt.show()
plt.legend()