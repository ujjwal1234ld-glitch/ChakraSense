"""Small CPU histogram booster for wind change and class probability."""
import numpy as np


def train_trees(x,target,weights,classification,depth,iterations=110):
    cuts=np.unique(np.linspace(0,1,26)[1:-1])
    edges=[np.unique(np.quantile(v,cuts)) for v in x.T]
    bins=np.column_stack([np.searchsorted(e,v,side="left") for e,v in zip(edges,x.T)])
    width=len(cuts)+1
    index=(bins+np.arange(x.shape[1])*width).astype(np.int32)
    columns=x.shape[1]*width
    base=np.average(target,weights=weights)
    if classification: base=np.log(base/(1-base))
    predictions=np.full(len(x),base)
    trees=[]
    for _ in range(iterations):
        if classification:
            prob=1/(1+np.exp(-np.clip(predictions,-30,30)))
            grad=weights*(target-prob)
            hess=weights*prob*(1-prob)
        else:
            grad=weights*np.clip(target-predictions,-12,12)
            hess=weights
        def grow(rows,level):
            g,h=grad[rows],hess[rows]
            regularizer=3. if classification else 12.
            total_g,total_h=g.sum(),h.sum()
            leaf=.055*total_g/(total_h+regularizer)
            if level==depth or len(rows)<48: return [float(leaf)]
            flat=index[rows].ravel()
            def prefix(w):
                return np.cumsum(np.bincount(flat,weights=np.repeat(w,x.shape[1]),minlength=columns).reshape(-1,width),axis=1)
            gl,hl=prefix(g),prefix(h)
            gr,hr=total_g-gl,total_h-hl
            gain=gl**2/(hl+regularizer)+gr**2/(hr+regularizer)-total_g**2/(total_h+regularizer)
            count=prefix(np.ones(len(rows)))
            gain[(count<24)|(len(rows)-count<24)]=-np.inf
            j,b=np.unravel_index(np.argmax(gain),gain.shape)
            if gain[j,b]<=0 or b>=len(edges[j]):return [float(leaf)]
            left=bins[rows,j]<=b
            return [int(j),float(edges[j][b]),grow(rows[left],level+1),grow(rows[~left],level+1)]
        tree=grow(np.arange(len(x)),0)
        def apply(tree,rows):
            if len(tree)==1:
                predictions[rows]+=tree[0]
            else:
                j,v,left,right=tree
                mask=x[rows,j]<=v
                apply(left,rows[mask]);apply(right,rows[~mask])
        apply(tree,np.arange(len(x)))
        trees.append(tree)
    return dict(base=float(base),trees=trees)
