import random
import copy
import numpy as np
import math
import time
from params import*
from individual import *
from population import*
from numba import jit, prange
import numexpr as ne
_pop=ap.population
_K = ap.K
_P=ap.P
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
_mu=ap.mu
_distance_map = ap.distance_map
_coeCapacity = ap.coeCapacity
_coeCharge = ap.coeCharge
_clients = ap.clients
_routes = ap.routes
_depots = ap.depots
_depotsEnd = ap.depotsEnd
_eta= ap.eta
_beta = 2
indiv=Individual()
indiv.evaluateCompleteCost()
ap.bestIndive=indiv
A1 = 1
A2 = 10  # 每个城市被且仅被访问一次
A3 = 2  # 每一步只能访问一个城市
A4 = 0.00  # 容量限制
A5 = 0.0
yita = 0.1  # 0.01
u = 0.1  # 0.01
gamma = 1
it = 5050
pi=math.pi

def round_sig_numpy(matrix, sig):

    def round_sig(x, sig):
        if x == 0:
            return 0
        return round(x, sig - int(np.floor(np.log10(abs(x)))) - 1)

    # 将矩阵转换为 NumPy 数组，逐元素处理
    matrix = np.array(matrix)
    return np.vectorize(round_sig)(matrix, sig)

def count_city(indiv):
    count=0
    for l in indiv.chromR:
        count=count+len(l)
    return count
def way_to_w(l):
    w=-np.ones((_K,_P,_N))*1
    for k in range(len(l)):
        w[k,0,0]=1
        p=1
        for i in l[k]:
            w[k,p,i]=1
            p=p+1
            if p==_P-1:
                break
        for pp in range(p,_P):
            w[k,pp,0]=1
    return w

def run():
    all_time=0
    Params.coeCapacity = 0.5
    Params.coeCharge = 0.5
    w = [0.5 - np.random.random((_K, _P, _N)) for _ in range(_mu)]
    v = [np.zeros((_K, _P, _N)) for _ in range(_mu)]
    w_best=[np.zeros((_K, _P, _N)) for _ in range(_mu)]
    cost_best=[1e20]*_mu
    way_best=[[]]*_mu
    indiv_best = [Individual()] * _mu
    for indiv in indiv_best:
        indiv.evaluateCompleteCost()
    for i in range(_mu):
        cost_best[i]=indiv_best[i].penalizedCost
    all_best=[min(cost_best)]
    for i in range(it):
        t = (i + 1) / it
        tt=(i + 1)/it
        Params.coeCapacity = 0.5+2*tt**2
        Params.coeCharge = 0.5+2*tt**2
        # print(Params.coeCapacity)
        if (i)%ap.la==0:
            _pop.clear()
            for indiv in indiv_best:
                addindividual(indiv)
            for _ in range(_mu):
                indiv1, indiv2=getBinaryTournament(cost_best,indiv_best)
                indiv3=crossoverOX(indiv1, indiv2)
                addindividual(indiv3)
            while len(_pop)>_mu:
                removeWorstBF()
            for j in range(_mu):
                indiv_best[j] = _pop[j]
                if _pop[j].penalizedCost<cost_best[j]:
                    cost_best[j] = _pop[j].penalizedCost
                    way_best[j]=_pop[j].chromR
                w_best[j] = way_to_w(_pop[j].chromR)
        else:
            for j in range(_mu):
                start_time = time.time()
                www1=w[j].copy()
                vvv1=v[j].copy()
                w[j], v[j] = solve_dt_optimized(www1, vvv1, t)
                # w[j], v[j] = solve_dt(w[j], v[j], t)

                end_time = time.time()
                all_time=all_time+end_time -start_time
                z = np.sin(pi / 2 * np.tanh(w[j]))
                indiv = xx_to_way6((z + 1) / 2)
                if count_city(indiv) == (_N - 1) and indiv.penalizedCost < cost_best[j]:
                    indiv_best[j] = indiv
                    cost_best[j] = indiv.penalizedCost
                    w_best[j] = way_to_w(indiv.chromR)
                    way_best[j] = indiv.chromR
                # st=time.time()
                indiv2 = mutate(indiv_best[j])
                # et=time.time()
                # print("time=",et-st)
                if count_city(indiv2) == (_N - 1) and indiv2.penalizedCost < cost_best[j]:
                    indiv_best[j] = indiv2
                    cost_best[j] = indiv2.penalizedCost
                    w_best[j] = way_to_w(indiv2.chromR)
                    way_best[j] = indiv2.chromR
                w[j] = (0.9 - t * 0.5) * w[j] + (0.1 + t * 0.5) * (w_best[j]+way_to_w(indiv.chromR)+way_to_w(indiv2.chromR))
                # w[j] = (0.5 ) * w[j] + (
                #             0.5*w_best[j] )
        all_best.append(min(cost_best))
        print("i=",_mu*i,'cost_best=',all_best[-1])
    return all_best,way_best[np.argmin(cost_best)],all_time


@jit(nopython=True, parallel=True, fastmath=True)
def calculate_term1_vectorized_optimized(xx, _d, _r, _W, _lam, _K, _P, _N, A1):
    term1 = np.zeros((_K, _P, _N))

    # 预计算常用结果避免重复计算
    xx_dot_r = np.zeros((_K, _P))
    xx_dot_d = np.zeros((_K, _P, _N))

    # 使用einsum优化矩阵运算（在Numba中直接实现类似逻辑）
    for k in prange(_K):
        for q in range(_P):
            for i in range(_N):
                # 向量化计算xx与r的点积
                xx_dot_r[k, q] = 0.0
                for j in range(_N):
                    xx_dot_r[k, q] += xx[k, q, j] * _r[j]

                # 向量化计算xx与d的点积
                for j in range(_N):
                    xx_dot_d[k, q, i] += xx[k, q, j] * _d[j, i]

    # 优化term11-term14的计算
    for k in prange(_K):
        for q in range(1, _P - 1):
            for i in range(_N):
                # 使用预计算结果避免重复计算
                term11_val = (xx_dot_d[k, q + 1, i] * _W +
                              xx_dot_d[k, q - 1, i] * _W)

                # 计算累加和
                sum_q1 = 0.0
                for j in range(q + 1, _P):
                    sum_q1 += xx_dot_r[k, j]

                sum_q = 0.0
                for j in range(q, _P):
                    sum_q += xx_dot_r[k, j]

                term12_val = xx_dot_d[k, q + 1, i] * sum_q1
                term13_val = xx_dot_d[k, q - 1, i] * sum_q

                # 优化term14的计算
                term14_val = 0.0
                for p in range(q):
                    dot_product = 0.0
                    for j1 in range(_N):
                        for j2 in range(_N):
                            dot_product += xx[k, p, j1] * _d[j1, j2] * xx[k, p + 1, j2]
                    term14_val += dot_product * _r[i]

                term1[k, q, i] = A1 * (term11_val + term12_val + term13_val + term14_val) / _lam

    # 处理边界情况q=0和q=_P-1
    for k in prange(_K):
        # q = 0
        q = 0
        for i in range(_N):
            sum_q1 = 0.0
            for j in range(q + 1, _P):
                sum_q1 += xx_dot_r[k, j]

            term1[k, q, i] = A1 * (xx_dot_d[k, q + 1, i] * _W +
                                   xx_dot_d[k, q + 1, i] * sum_q1) / _lam

        # q = _P - 1
        q = _P - 1
        for i in range(_N):
            sum_q = 0.0
            for j in range(q, _P):
                sum_q += xx_dot_r[k, j]

            term14_val = 0.0
            for p in range(q):
                dot_product = 0.0
                for j1 in range(_N):
                    for j2 in range(_N):
                        dot_product += xx[k, p, j1] * _d[j1, j2] * xx[k, p + 1, j2]
                term14_val += dot_product * _r[i]

            term1[k, q, i] = A1 * (xx_dot_d[k, q - 1, i] * _W +
                                   xx_dot_d[k, q - 1, i] * sum_q +
                                   term14_val) / _lam

    return term1


def solve_dt_optimized(w, v, t):
    local_pi = np.pi
    local_gamma = gamma
    local_yita = yita
    local_u = u
    w_0_slice = w[:, 0, :]
    w_0_slice[:] = -10
    w_0_0_slice = w[:, 0, 0]
    w_0_0_slice[:] = 10

    w_end_slice = w[:, -1, :]
    w_end_slice[:] = -10
    w_end_0_slice = w[:, -1, 0]
    w_end_0_slice[:] = 10

    z = ne.evaluate("sin(pi/2 * tanh(w))", local_dict={'w': w, 'pi': local_pi})

    xx = ne.evaluate("(z + 1) / 2")
    xx = round_sig_numpy(xx, 2)  # 假设这个函数也已经优化

    x = ne.evaluate("cos(pi/2 * tanh(w))", local_dict={'w': w, 'pi': local_pi})

    tanh_w = np.tanh(w)
    aw = ne.evaluate("1 - tanh_w**2", local_dict={'tanh_w': tanh_w})

    mx = np.einsum('kpn,n->kp', xx, _r, optimize=True)  # 替代np.dot

    mx_cumsum = np.cumsum(mx[:, ::-1], axis=1)[:, ::-1]
    Lkq = mx_cumsum[:, 1:_P]

    Lk0 = np.sum(mx, axis=1)


    mx_dot = np.einsum('kpn,nm->kpm', x, _d, optimize=True)  # 替代np.dot

    dkq = np.einsum('kpm,kpm->kp',
                    mx_dot[:, :_P - 1, :],
                    x[:, 1:_P, :],
                    optimize=True)

    term1 = calculate_term1_vectorized_optimized(xx, _d, _r, _W, _lam, _K, _P, _N, A1)


    term2 = np.ones((_K, _P, _N))
    term2[:, :, 0] = 0


    sum_xx = np.einsum('kpn->n', xx, optimize=True)  # 对所有k,p求和

    for i in range(1, _N):
        factor = 2 * A2 * (sum_xx[i] - 1)
        # 使用广播和原地操作
        term2_slice = term2[:, :, i]
        np.multiply(term2_slice, factor, out=term2_slice)

    term3 = np.ones((_K, _P, _N))

    sum_xx_q = np.einsum('kpn->kp', xx, optimize=True)  # 对n求和

    factor = 2 * A3 * (sum_xx_q - 1)
    factor_expanded = factor[:, :, np.newaxis]
    np.multiply(term3, factor_expanded, out=term3)
    deltaz = np.empty((_K, _P, _N))
    np.add(term1, term2, out=deltaz)
    np.add(deltaz, term3, out=deltaz)
    np.divide(deltaz, 2, out=deltaz)

    if t < 1:
        random_term = (1 - t) * np.random.random((_K, _P, _N)) * 0.005
    else:
        random_term = 0

    deltaC = ne.evaluate("pi/2 * (t * gamma * deltaz * x + random_term) * aw",
                         local_dict={
                             'pi': local_pi,
                             'gamma': local_gamma,
                             'deltaz': deltaz,
                             'x': x,
                             'random_term': random_term,
                             'aw': aw,
                             't': t
                         })

    np.multiply(v, (1 - 1) * local_u, out=v)
    np.subtract(v, local_yita * deltaC, out=v)

    # w = w + v
    np.add(w, v, out=w)

    return w, v


def optimize_calculation_environment():

    np.set_printoptions(precision=8, suppress=True)
    import os
    os.environ['NUMEXPR_MAX_THREADS'] = str(min(8, os.cpu_count()))
    os.environ['OMP_NUM_THREADS'] = str(min(4, os.cpu_count()))

optimize_calculation_environment()


def xx_to_way6(xx):#映射添加限制条件
    # 占据概率其实等于xx**2
    unvisited_cities = set(range(1, _N))  # 未访问的客户城市（不包括仓库0）
    all_routes = []  # 存储所有车辆的路径
    for k in range(_K):
        route = []  # 当前车辆的路径
        CC = _C  # 当前车辆剩余容量
        current_node=0
        # 第一步p=0的初始化
        if unvisited_cities:
            # feasible_cities复制unvisited_cities
            feasible_cities = list(unvisited_cities)
            # rr为feasible_cities对应的货物需求量
            rr = [_r[i] for i in feasible_cities]
        else:
            feasible_cities = []
            rr = []
        # 增加仓库0到feasible_cities
        feasible_cities.append(0)
        rr.append(0)
        for p in range(1,_P):
            if len(feasible_cities)<=1:
                break
            # 获取当前步骤的概率向量
            prob_vec = xx[k, p, :]*_eta[:,current_node]**_beta+1e-5

            # 提取可行城市的概率
            feasible_probs = [prob_vec[i] for i in feasible_cities]
            total_prob = sum(feasible_probs)
            # 归一化概率
            norm_probs = [p / total_prob for p in feasible_probs]
            # 从可行城市中根据概率采样
            chosen_city = np.random.choice(feasible_cities, p=norm_probs)
            current_node=chosen_city
            # 将选中的城市添加到路径中
            route.append(chosen_city)
            if chosen_city == 0:
                # 选中仓库0，不改变任何状态
                pass
            else:
                unvisited_cities.remove(chosen_city)
                idx = feasible_cities.index(chosen_city)
                feasible_cities.remove(chosen_city)
                del rr[idx]
                CC-=_r[chosen_city]
                if CC >= max(rr):
                    pass
                else:
                    # CC小于max(rr)，需要更新feasible_cities和rr
                    new_feasible_cities = []
                    new_rr = []

                    # 保留满足CC ≥ r[a]的城市
                    for i, city in enumerate(feasible_cities):
                       if _r[city] <= CC:
                            new_feasible_cities.append(city)
                            new_rr.append(_r[city])
                    feasible_cities = new_feasible_cities
                    rr = new_rr
        all_routes.append(route)

    sol=[[]for k in range(_K)]
    for k in range(_K):
        sol[k]=[x for x in all_routes[k] if x != 0]
    indiv3 = Individual()
    indiv3.chromR = sol
    # print('sol=',sol)
    indiv3.evaluateCompleteCost()
    return indiv3

def find_position(matrix, target):
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if value == target:
                return i, j  # 返回找到的行列索引
    return None