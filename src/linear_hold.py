import warnings; warnings.filterwarnings('ignore')
from linear import *
tri=np.load(os.path.join(D,'purge_hold.npy')); va=u[u.f.isin((2,5))]; p=run(u[tri],va); np.save(os.path.join(ROOT,'runs','val_linear.npy'),p)
y=va.y>.5; print('linear hold weighted',best_threshold(y,p,va.w),'unw',best_threshold(y,p))
