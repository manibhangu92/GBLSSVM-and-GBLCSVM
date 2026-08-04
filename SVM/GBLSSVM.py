import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import linear_kernel,polynomial_kernel,rbf_kernel,sigmoid_kernel
from matplotlib.colors import ListedColormap

class GBLSSVM:

    def __init__(self,gamma=10.0,beta=1.0,kernel="rbf",
                 kernel_gamma=1.0,degree=3,coef0=1.0, lambda_n=1.0):
        self.gamma=gamma
        self.beta=beta
        self.kernel=kernel
        self.kernel_gamma=kernel_gamma
        self.degree=degree
        self.coef0=coef0
        self.lambda_n = lambda_n

    def compute_kernel(self,X1,X2,R1=None,R2=None):
        if self.kernel=="linear":
            return linear_kernel(X1,X2)
        elif self.kernel=="rbf":
            return rbf_kernel(X1,X2,gamma=self.kernel_gamma)
        elif self.kernel=="gbrbf":
            if R1 is None or R2 is None:
                raise ValueError("GBRBF kernel requires radii.")
            diff=X1[:,None,:]-X2[None,:,:]
            dist2=np.sum(diff**2,axis=2)
            radius_sum=R1[:,None]+R2[None,:]
            return np.exp(-self.kernel_gamma*dist2/(radius_sum**2+1e-12))
        elif self.kernel=="poly":
            return polynomial_kernel(X1,X2,degree=self.degree,gamma=self.kernel_gamma,coef0=self.coef0)
        elif self.kernel=="sigmoid":
            return sigmoid_kernel(X1,X2,gamma=self.kernel_gamma,coef0=self.coef0)
        else:
            raise ValueError("Unsupported kernel")

    def fit_binary(self,X,y,R, N):
        X=np.asarray(X,dtype=float)
        y=np.asarray(y,dtype=float)
        R=np.asarray(R,dtype=float)
        self.X_train=X
        self.y_train=y
        n=len(y)
        
        N=np.asarray(N,dtype=float)
        nmax=np.max(N)
        Nn=N/nmax if nmax>0 else N.copy()
        omega=1.0+self.lambda_n*Nn
        W_inv=np.diag(1.0/omega)

        rmax=np.max(np.abs(R))
        Rn=R/rmax if rmax>0 else R.copy()

        self.R_scale=rmax
        self.R_train=Rn

        if self.kernel=="gbrbf":
            K=self.compute_kernel(X,X,Rn,Rn)
        else:
            K=self.compute_kernel(X,X)

        Omega=np.outer(y,y)*K

        A=np.zeros((n+1,n+1))
        A[0,1:]=y
        A[1:,0]=y
        A[1:,1:]=Omega+(1.0/self.gamma)*W_inv

        rhs=np.zeros(n+1)
        rhs[1:]=np.ones(n)+self.beta*Rn

        sol=np.linalg.solve(A,rhs)

        self.b=sol[0]
        self.alpha=sol[1:]

        return self

    def decision_function_binary(self,X,R=None):
        X=np.asarray(X)

        if self.kernel=="gbrbf":
            if R is None:
                raise ValueError("GBRBF prediction requires radii.")
            R=np.asarray(R,dtype=float)
            rmax=np.max(np.abs(R))
            Rn=R/rmax if rmax>0 else R.copy()
            K=self.compute_kernel(X,self.X_train,Rn,self.R_train)
        else:
            K=self.compute_kernel(X,self.X_train)

        f=K@(self.alpha*self.y_train)+self.b

        if R is not None:
            scale=self.R_scale if self.R_scale>0 else 1.0
            f-=self.beta*(R/scale)

        return f

    def fit(self,X,y,R, N):
        X=np.asarray(X,dtype=float)
        y=np.asarray(y)
        R=np.asarray(R,dtype=float)

        self.classes_=np.unique(y)
        self.models_={}

        for cls in self.classes_:
            y_binary=np.where(y==cls,1.0,-1.0)

            model=GBLSSVM(
                gamma=self.gamma,
                beta=self.beta,
                kernel=self.kernel,
                kernel_gamma=self.kernel_gamma,
                degree=self.degree,
                coef0=self.coef0
            )

            model.fit_binary(X,y_binary,R, N)

            self.models_[cls]=model

        return self

    def decision_function(self,X,R=None):
        scores=[]
        for cls in self.classes_:
            scores.append(self.models_[cls].decision_function_binary(X,R))
        return np.column_stack(scores)

    def predict(self,X,R=None):
        scores=self.decision_function(X,R)
        idx=np.argmax(scores,axis=1)
        return self.classes_[idx]

    def predict_proba(self,X,R=None):
        scores=self.decision_function(X,R)
        scores=np.clip(scores,-50,50)
        exp_scores=np.exp(scores)
        return exp_scores/np.sum(exp_scores,axis=1,keepdims=True)

    def score(self,X,y,R=None):
        pred=self.predict(X,R)
        return np.mean(pred==y)

    def plot_decision_boundary(self, X, y, C=np.array([]), R=np.array([]), L=np.array([]), dataset_name = "moons", title = "LSTSVM"):
        x_min = X[:, 0].min() - 1
        x_max = X[:, 0].max() + 1
        y_min = X[:, 1].min() - 1
        y_max = X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500), np.linspace(y_min, y_max, 500))
        grid = np.c_[xx.ravel(), yy.ravel()]
        Z = self.predict(grid)
        Z = Z.reshape(xx.shape)
        plt.figure(figsize=(8, 6))
        plt.contourf(xx, yy, Z, levels=np.arange(-0.5, 2), alpha=0.4)
        plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=1)
        if(len(C) != 0 and len(R) != 0 and len(L) != 0):
            for i, (c, r, l) in enumerate(zip(C, R, L)):
                if(l == 0):
                    color = "blue";
                else:
                    color = "red"; 
                circle = plt.Circle(c, r, fill=False, color=color, linewidth=1)
                plt.gca().add_patch(circle)
                plt.scatter(c[0], c[1], marker='o', s=5, color=color)
        else:
            plt.scatter(X[y == 0, 0], X[y == 0, 1], color='darkblue', s=1, label='Class -1')
            plt.scatter(X[y == 1, 0], X[y == 1, 1], color='darkred', s=1, label='Class +1')
        plt.legend()
        plt.axis("equal")
        plt.title(title);
        plt.savefig(".//Results//Plots//" + "GBLSSVM" + '.png', dpi=1000, bbox_inches='tight')
        plt.show()
