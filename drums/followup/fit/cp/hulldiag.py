from dataset import read
from hull import hull_bounds
import numpy as np,torch
_,img,T,f=read('train')
lo,hi,h=hull_bounds(torch.tensor(T,device='cuda',dtype=torch.float),torch.tensor(img[:,:,:,3],device='cuda').float()/255.,f)
np.savez('fit/hull.npz',lo=lo.cpu().numpy(),hi=hi.cpu().numpy(),h=h.cpu().numpy())
