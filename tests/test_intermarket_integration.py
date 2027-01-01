import numpy as np
from intermarket_wf import features, synthetic, train

def test_existing_intermarket_features_are_prior_aligned_and_causal():
    primary,related=synthetic(.8,n=120,seed=5)
    F,y=features(primary,related)
    assert F.ndim==2 and len(F)==len(y)
    changed=[(d,a.copy()) for d,a in related]
    cut=70; changed[0][1][cut:]*=2
    F2,_=features(primary,changed)
    # Existing pipeline's F row j corresponds to primary day 22+j.
    np.testing.assert_array_equal(F[:cut-22+1],F2[:cut-22+1])

def test_existing_intermarket_baseline_remains_deterministic():
    r=np.random.default_rng(1); A=r.normal(size=(80,6)); y=(A[:,0]>0).astype(int); V=r.normal(size=(20,6)); vy=(V[:,0]>0).astype(int)
    loss1,p1=train(A,y,V,vy,hidden=4,wd=.01,seed=3,epochs=2)
    loss2,p2=train(A,y,V,vy,hidden=4,wd=.01,seed=3,epochs=2)
    assert loss1==loss2; np.testing.assert_array_equal(p1(V),p2(V))
