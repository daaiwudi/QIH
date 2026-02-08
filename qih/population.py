from params import *
import numpy as np
import copy
from split import*
import individual
import random
import time
_K = ap.K
_N = ap.N
_gam = ap.gam
_C = ap.C
_W = ap.W
_r = ap.r
_d = ap.d
_PH = ap.PH
_B = ap.B
_pe = ap.pe
_lam = ap.lam
_coeCapacity = ap.coeCapacity
_coeCharge = ap.coeCharge
_clients = ap.clients
_routes = ap.routes
_depots = ap.depots
_depotsEnd = ap.depotsEnd
_pop=ap.population
_mu=ap.mu

def pop_generate():
    for _ in range(_mu):
        indiv = Individual()
        indiv.evaluateCompleteCost()
        addindividual(indiv)

def find_position(matrix, target):
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if value == target:
                return i, j  # 返回找到的行列索引
    return None


def mutate(indiv1):
    #交换
    ll=copy.deepcopy(indiv1.chromR)
    U=random.sample(range(1,_N+_K),1)[0]
    if U > _N - 1 :
        k=U%_N
        U = 0
        V=random.choices([i for i in range(_N)],ap.eta[U,:]**2,k=1)[0]
        Vk, Vp = find_position(ll, V)
        ll[k].append(V)
        ll[Vk].remove(V)
        indiv = Individual()
        indiv.chromR = ll
        indiv.evaluateCompleteCost()
        return indiv
    p=ap.eta[U,:]**2
    p=p/sum(p)
    [V1,V2]=np.random.choice([i for i in range(_N)],replace=False,size=2,p=p)
    if V1==0:
        V=V2
    else:
        V=V1
    Uk,Up=find_position(ll, U)
    Vk, Vp = find_position(ll, V)
    rand_a=random.random()
    if Uk==Vk:
        if rand_a<0.4:# 插入
            ll[Uk].remove(U)
            ll[Uk].insert(Vp+1,U)
        if 0.4<rand_a<0.8:# 交换
            if Up<Vp:
                ll[Vk].remove(V)
                ll[Uk].insert(Vp,U)
                ll[Uk].remove(U)
                ll[Uk].insert(Up, V)
            else:
                ll[Uk].remove(U)
                ll[Uk].insert(Up, V)
                ll[Vk].remove(V)
                ll[Uk].insert(Vp, U)
        if 0.8<rand_a:#逆序
            a,b=sorted([Up,Vp])
            l=ll[Uk][a:b+1]
            l.reverse()
            ll[Uk][a:b+1]=l
    else:
        if rand_a<0.45:# 插入
            ll[Uk].remove(U)
            ll[Vk].insert(Vp+1,U)
        if 0.45<rand_a<0.9:# 交换
            ll[Vk].remove(V)
            ll[Uk].insert(Vp,U)
            ll[Uk].remove(U)
            ll[Uk].insert(Up, V)
        if 0.9<rand_a:#逆序
            gene11 = ll[Uk][:Up]
            gene12=ll[Uk][Up:]
            gene21 = ll[Vk][:Vp]
            gene22 = ll[Vk][Vp:]
            gene11.extend(gene22)
            gene21.extend(gene12)
            ll[Uk]=gene11
            ll[Vk] = gene21
    indiv=Individual()
    indiv.chromR=ll
    indiv.evaluateCompleteCost()
    return indiv

def addindividual(indiv):
    # global population
    # global _best
    if len(_pop) == 0:
        if indiv.isFeasible:
            ap.bestIndive = indiv
        _pop.append(indiv)
        return
    if len(_pop) > 0:
        for indiv2 in _pop:
            myDistance = brokenPairsDistance(indiv, indiv2)
            indiv2.indivsPerProximity.update({indiv: myDistance})
            indiv.indivsPerProximity.update({indiv2: myDistance})
        flag=0
        for i in range(len(_pop) - 1, -1, -1):#将新加入的indiv个体根据penalizedCost按照从小到大的排列顺序插入到种群间正确的位置
            if _pop[i].penalizedCost < indiv.penalizedCost:
                _pop.insert(i+1, indiv)
                flag=1
                break
        if flag==0:
            _pop.insert(0,indiv)
        if indiv.isFeasible and ap.bestIndive.penalizedCost>indiv.penalizedCost:
            ap.bestIndive=indiv


def averageBrokenPairsDistanceClosest(indiv, nbClosest):#求与indiv最相近（差异度最小）的maxSize个个体的平均差异度
    result = 0
    maxSize = min(nbClosest, len(indiv.indivsPerProximity))
    l = sorted(list(indiv.indivsPerProximity.values()))
    for i in range(maxSize):
        result+=l[i]
    return result/maxSize

def brokenPairsDistance(indiv1, indiv2):#计算差异性，等于0时表示两个个体完全相同，等于1时表示两个个体完全不同
    differences = 0
    for j in range(_N):
        if indiv1.successors[j] != indiv2.successors[j]:
            differences += 1
        if indiv1.predecessors[j] == 0 and indiv2.predecessors[j] != 0 :
            differences += 1
    return differences / _N

def getBinaryTournament(cost_best,indiv_best):
    p=np.array(cost_best)
    maxp=max(p)
    p=maxp-p
    maxp = max(p)
    p = maxp/(_mu) + p+1e-5
    indiv1,indiv2 = random.choices(indiv_best, p,k=2)
    return indiv1,indiv2

def crossoverOX(indiv1, indiv2):#将indiv2中的r1:r2段tempGene交叉拼接到indiv1中的r3处,如果在r3之前存在与tempGene相同的元素，则删除以免重复
    # print('cross_start')
    r2 = np.random.randint(1, _N-1)
    r1 = np.random.randint(r2)
    r3 = np.random.randint(0, _N-1)
    tempGene = indiv1.chromT[r1:r2]  # 交叉的基因片段
    newGene = []
    flag = 0
    for g in indiv2.chromT:
        if flag == r3:
            newGene.extend(tempGene)  # 插入基因片段
            flag += 1
        if g not in tempGene:
            newGene.append(g)
            flag += 1
    nn = len(newGene)
    if nn<_N-1:
        newGene.extend(tempGene)
    if nn > _N-1:
        print('error')
    indiv3 = Individual()
    indiv3.chromT = newGene
    indiv3.chromR[0] = copy.copy(indiv3.chromT)
    splitLF(indiv3)
    indiv3.evaluateCompleteCost()
    return indiv3

def removeWorstBF():
    worstfitness = -50000
    for i in range(len(_pop)):
        isClone = (averageBrokenPairsDistanceClosest(_pop[i], 2) < 0.02)
        if isClone:
            indiv1=_pop[i]
            _pop.remove(_pop[i])
            for indiv2 in _pop:
                for keys,values in indiv2.indivsPerProximity.items():
                    if keys == indiv1:
                        del indiv2.indivsPerProximity[keys]
                        break
            return
        elif _pop[i].penalizedCost > worstfitness and _pop[i]!=ap.bestIndive:
            worstfitness = _pop[i].penalizedCost
            indiv1 = _pop[i]
    _pop.remove(indiv1)
    for indiv2 in _pop:
        for keys,values in indiv2.indivsPerProximity.items():
            if keys == indiv1:
                del indiv2.indivsPerProximity[keys]
                break
    return