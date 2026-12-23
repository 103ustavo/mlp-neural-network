from numpy import array
from src.utils import Utils

x=array([[0,0],[0,1],[1,0],[1,1]])
y=array([[0],[1],[1],[0]])

Utils.make_dataset(x,y,'default_dataset')