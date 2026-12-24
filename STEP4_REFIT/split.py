def split_one(tm,mask,y):
    from sklearn.model_selection import train_test_split
    import numpy as np
    ids=np.flatnonzero(mask)
    if len(ids)==0 or tm[mask].nunique()!=1:raise ValueError('Expected exactly one usable OOF timestamp')
    if np.bincount(y[ids],minlength=2).min()<2:raise ValueError('Insufficient examples in one class')
    train,stop=train_test_split(ids,test_size=.18,random_state=42,stratify=y[ids])
    fit=(tm<tm[mask].iloc[0]).to_numpy(dtype=bool,copy=True)
    fit[train]=True
    fit[stop]=False
    assert all(np.unique(y[ix]).size==2 for ix in (mask&fit,mask&~fit))
    assert np.all(~fit[stop]) and not np.intersect1d(train,stop).size
    return fit
