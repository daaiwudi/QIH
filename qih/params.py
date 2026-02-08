class Params():
    xx=None
    numsol=None
    K = None
    N = None
    W = None
    C = None
    PH = None
    phi = None
    gamma=None
    B = None
    pe = None
    lam = None
    coeCapacity = None
    coeCharge = None
    r = None
    d = None
    r_av=None
    mu=None
    la=None
    P=None
    distance_map=None
    step=None
    mu_rate=None
    eta=None
    def __init__(self):
        self.clients = list
        self.routes = list
        self.depots = list
        self.depotsEnd = list
        self.population=list
        self.bestIndive = None
class Node():
    def __init__(self):
        self.next = Node
        self.prev = Node
        self.isDepot = bool
        self.cour = int
        self.route = Route
        self.position=int #该结点在道路中的位置
        self.deltaRemoval=0.
        self.whenLastTestedRI=-1

class Route():
    def __init__(self):
        self.cour = int
        self.nbCustomers = int
        # self.excessB = 0.
        # self.excessC = 0.
        self.penalty=0.
        self.depot=Node
        self.position=[]
        self.L=None
        self.T=None
        self.wholeT = None
        self.reL = None
        self.reT = None
        self.whenLastModified=-1
        self.whenLastTestedSWAPStar=-1
        self.distance=None

Params.K=5
Params.N=40
Params.step=2
Params.C=2.5
Params.numsol=0
Params.mu=2
Params.la=2
Params.B=1.7
Params.W=7.5
Params.PH=0.6
Params.pe=0.1
Params.phi=0.5
Params.gamma=3
Params.gam=1/(370*(Params.PH-Params.pe)*Params.phi*Params.gamma)
Params.lam=1/Params.gam
Params.mu_rate=0.4
ap=Params()

