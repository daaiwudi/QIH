from individual import*
_K = ap.K
_r_av = ap.r_av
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
class ClientSplit():
    def __init__(self):
        self.demand=0.
        self.d0_x=0.
        self.dx_0=0.
        self.dnext=0.
def splitLF(indiv):
    cliSplit = [ClientSplit() for i in range(_N)]
    sumLoad = [0. for i in range(_N)]
    sumDistance = [0. for i in range(_N)]

    for i in range(1, _N):
        cliSplit[i].demand = _r[indiv.chromT[i - 1]]
        cliSplit[i].d0_x = _d[0, indiv.chromT[i - 1]]
        cliSplit[i].dx_0 = _d[indiv.chromT[i - 1], 0]
        if (i < _N - 1):
            cliSplit[i].dnext = _d[indiv.chromT[i - 1], indiv.chromT[i]]
        else:
            cliSplit[i].dnext = -1.e30
        sumLoad[i] = sumLoad[i - 1] + cliSplit[i].demand
        sumDistance[i] = sumDistance[i - 1] + cliSplit[i - 1].dnext
    p = np.ones((_K + 1, _N)) * 1E30
    p[0, 0] = 0

    cliSplit = [ClientSplit() for i in range(_N)]
    sumLoad = [0. for i in range(_N)]
    sumDistance = [0. for i in range(_N)]
    for i in range(1, _N):
        cliSplit[i].demand = _r[indiv.chromT[i - 1]]
        cliSplit[i].d0_x = _d[0, indiv.chromT[i - 1]]
        cliSplit[i].dx_0 = _d[indiv.chromT[i - 1], 0]
        if (i < _N - 1):
            cliSplit[i].dnext = _d[indiv.chromT[i - 1], indiv.chromT[i]]
        else:
            cliSplit[i].dnext = -1.e30

    pred = -np.ones((_K + 1, _N))
    for k in range(_K):
        for i in range(k, _N):
            if p[k][i] < 1.e29:
                load = 0.
                distance = 0.
                T=0
                for j in range(i + 1, _N):
                    if load <= 1.5 * _C and T*_PH<=1.2*_B:
                        load = load + cliSplit[j].demand
                        if (j == i + 1):
                            distance = distance + cliSplit[j].d0_x
                        else:
                            distance = distance + cliSplit[j - 1].dnext
                        T =(distance + cliSplit[j].dx_0)*_gam*(_W+_r_av)
                        cost = T+max(T*_PH-_B,0)*ap.coeCharge+max(load-_C,0)*ap.coeCapacity
                        if (p[k][i] + cost < p[k + 1][j]):
                            p[k + 1][j] = p[k][i] + cost
                            pred[k + 1, j] = i
                    else:
                        break

    minCost = p[_K, _N - 1]
    nbRoutes = _K
    for k in range(1, _K):
        if p[k, _N - 1] < minCost:
            minCost = p[k, _N - 1]
            nbRoutes = k

    for k in range(_K - 1, nbRoutes - 1, -1):
        indiv.chromR[k].clear()

    end = _N - 1
    for k in range(nbRoutes - 1, -1, -1):
        indiv.chromR[k].clear()
        begin = int(pred[k + 1, end])
        for ii in range(begin, end):
            indiv.chromR[k].append(indiv.chromT[ii])
        end = begin