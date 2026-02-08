import random
import copy
import numpy as np
import math
import pickle
import os
from scipy.io import savemat
from params import*
from operator import itemgetter
import time
start_time = time.time()

def round_sig_numpy(matrix, sig):
    def round_sig(x, sig):
        if x == 0:
            return 0
        return round(x, sig - int(np.floor(np.log10(abs(x)))) - 1)

    # 将矩阵转换为 NumPy 数组，逐元素处理
    matrix = np.array(matrix)
    return np.vectorize(round_sig)(matrix, sig)


st=fr'D:\科研\量子启发求解无人机问题\sm4'
str1='P-n40-k5'
import vrplib
instance = vrplib.read_instance(fr"{st}\{str1}\{str1}.vrp")
Params.r=instance['demand']
Params.r=Params.r*2.5*4/sum(Params.r)
Params.d=instance['edge_weight']
Params.N=len(Params.d)
l=sorted(Params.r)
Params.P=2
flag=0
for i in range(1,len(l)):
    flag=flag+Params.r[i]
    if flag<Params.C:
        Params.P += 1
    else:
        break
Params.P=Params.P+2
Params.d=Params.d*0.1
Params.r_av=sum(Params.r)/(Params.N-1)
Params.coeCapacity =0.5 #1
Params.coeCharge =0.5 #0.001
nbGranular=1*Params.N//4
Params.d=np.round(Params.d,2)
Params.eta= 1 / (Params.d + 1e-10)+0.1
for i in range(Params.N):
    Params.eta[i,i]=0


ap.clients = [Node() for i in range(ap.N)]
ap.routes = [Route() for i in range(ap.K)]
ap.depots = [Node() for i in range(ap.K)]
ap.depotsEnd = [Node() for i in range(ap.K)]
ap.population=[]
ap.xx=[np.ones((ap.K,ap.P,ap.N))*0.25 for _ in range(ap.mu)]
from population import*
from split import*

orderProximity=[[]for i in range(ap.N)]
correlatedVertices = [[] for i in range(ap.N)]
for i in range(1,ap.N):
    for j in range(1,ap.N):
        orderProximity[i].append((ap.d[i,j],j))
    orderProximity[i] = sorted(orderProximity[i], key=itemgetter(0))
    correlatedVertices[i]=[orderProximity[i][ii][1] for ii in range(ap.N-1)]
    correlatedVertices[i].remove(i)

distance_map = {}
for i in range(ap.N):
    # 对correlatedVertices[i]中的每个城市j，记录其在列表中的索引（即距离顺序）
    for idx, j in enumerate(correlatedVertices[i]):
        if i not in distance_map:
            distance_map[i] = {}
        distance_map[i][j] = idx
Params.distance_map=distance_map

for i in range(1,ap.N):
    correlatedVertices[i]=[orderProximity[i][ii][1] for ii in range(nbGranular)]

orderu=[i for i in range(1,ap.N)]
orderRoutes=[i for i in range(ap.K)]

from qih_sub import*
str2=fr'{st}\{str1}'
num=55
all_time1=0
H_Min= [[] for i in range(num)]
bestway=[[]for i in range(num)]
for i in range(num):
    print("i=",i)
    H_Min[i],bestway[i],all_time2=run()
    all_time1 =all_time1+all_time2
    print(all_time2)
    with open(fr'{str2}\H_Min_ha', 'wb') as f:  # 注意是二进制写入 'wb'
        pickle.dump(H_Min, f)
    with open(fr'{str2}\bestway_ha', 'wb') as f:  # 注意是二进制写入 'wb'
        pickle.dump(bestway, f)
indiv=Individual()
i=0
l=[]
for way in bestway:
    indiv.chromR=way
    indiv.evaluateCompleteCost()
    print(i,indiv.isFeasible)
    if not indiv.isFeasible:
        l.append(i)
    i=i+1
H_Min=np.array(H_Min)
H_Min1=np.delete(H_Min,l,axis=0)
H_Min2=copy.copy(H_Min1)
H_lqa_hg=sum(H_Min2)/(len(H_Min2))
end_time = time.time()
np.save(fr'{str2}\H_ha',H_Min)
np.save(fr'{str2}\H_ha1',H_Min1)
print(fr'{str1[the_choice]}')