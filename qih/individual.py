import random
import copy
import numpy as np
from params import *
_K = ap.K
_N = ap.N
_gam = ap.gam
_C = ap.C
_W = ap.W
_r = ap.r
_d = ap.d
_PH = ap.PH
_B = ap.B
class Individual:
    def __init__(self):
        self.penalizedCost = 0.
        self.nbRoutes = 0
        self.T = 500000000.
        self.capacityExcess = 0.
        self.chargeExcess = 0.
        self.isFeasible = False
        self.divers = 0
        self.indivsPerProximity = dict()#存储与该indiv具有相似性的个体，{相似度：个体}，并根据相似度升序排序
        self.BF = 0
        self.chromT = [i + 1 for i in range(_N - 1)]
        ll = sorted(random.sample(range(_N - 1), _K - 1))  # 随机生成序列，根据序列将chromT划分成K段以生成初始解chromR
        self.chromR = [[] for _ in range(_K)]
        self.routeR = [Route() for _ in range(_K)]
        random.shuffle(self.chromT)
        if _K > 1:
            for k in range(_K - 1):
                if k == 0:
                    self.chromR[k] = self.chromT[:ll[k]]
                else:
                    self.chromR[k] = self.chromT[ll[k - 1]:ll[k]]
            self.chromR[_K - 1] = self.chromT[ll[_K - 2]:]

        if _K == 1:
            self.chromR[_K - 1] = copy.copy(self.chromT)

        self.successors = [i for i in range(_N)]
        self.predecessors = [i for i in range(_N)]

    def evaluateCompleteCost(self):  # 该函数实现将新建类中初始化的参数具体给出
        self.nbRoutes = 0
        self.T=0
        self.chromT = []
        self.capacityExcess = 0.
        self.chargeExcess = 0.
        for k in range(_K):
            self.routeR[k] = Route()
            if len(self.chromR[k]) != 0:  # 如果第r辆车的路线是非空的#
                self.routeR[k].position=self.chromR[k]
                kl = len(self.chromR[k])
                T = np.array([0. for _ in range(kl)])
                reT = np.array([0. for _ in range(kl)])
                L =np.array( [0. for _ in range(kl)])
                reL = np.array([0. for _ in range(kl)])
                excessC=0.
                excessB=0.
                ###计算distance、L、T，以及设置前驱、后继
                distance = [0. for i in range(kl)]
                distance[kl - 1] = _d[self.chromR[k][kl - 1], 0]
                L[kl - 1] = _r[self.chromR[k][kl - 1]]
                T[kl - 1] = distance[kl - 1] * _gam * _W
                self.successors[self.chromR[k][kl - 1]] = 0  ##结点chromR[k][-1]的后继结点设置成0，也就是depot
                for i in range(kl - 2, -1, -1):  # chromR中对应的元素
                    L[i] = L[i + 1] + _r[self.chromR[k][i]]
                    distance[i] = distance[i + 1] + _d[self.chromR[k][i], self.chromR[k][i + 1]]
                    T[i] = T[i + 1] + (distance[i] - distance[i + 1]) * _gam * (_W + L[i + 1])
                    self.predecessors[self.chromR[k][i + 1]] = self.chromR[k][i]  # 设置前驱
                    self.successors[self.chromR[k][i]] = self.chromR[k][i + 1]  # 设置后继
                self.predecessors[self.chromR[k][0]] = 0  # 设置前驱

                ###计算reL、reT
                reL[0] = _r[self.chromR[k][0]]
                reT[0] = _d[self.chromR[k][0], 0] * _gam * _W
                for i in range(1, kl):  # chromR中对应的元素
                    reL[i] = reL[i - 1] + _r[self.chromR[k][i]]
                    reT[i] = reT[i - 1] + (distance[i - 1] - distance[i]) * _gam * (_W + reL[i - 1])
                self.routeR[k].cour=k
                self.routeR[k].reT = reT
                self.routeR[k].reL = reL
                self.routeR[k].T = T
                self.routeR[k].L = L
                self.routeR[k].distance = distance
                self.routeR[k].nbCustomers = kl
                # self.routeR[k].position=copy.copy(self.chromR[k])
                self.nbRoutes += 1
                wholeT = T[0] + _d[0, self.chromR[k][0]] * _gam * (_W + L[0])
                self.routeR[k].wholeT=wholeT
                if L[0]-_C>0:
                    excessC=L[0] - _C
                    self.capacityExcess += L[0] - _C
                if _PH * wholeT > _B:
                    excessB = _PH * wholeT - _B
                    self.chargeExcess += _PH * wholeT - _B
                self.routeR[k].penalty=excessC * ap.coeCapacity + excessB* ap.coeCharge
                self.T=self.T+wholeT
                self.chromT.extend(self.chromR[k])
        self.penalizedCost = self.T + self.capacityExcess * ap.coeCapacity + self.chargeExcess * ap.coeCharge
        self.isFeasible = (self.capacityExcess < 0.000000001 and self.chargeExcess < 0.000000001)




