import torch
import torch.nn as nn

def test():
    # 初始化随机失活层 按照总数的 XX% 进行随机失活
    dropout= nn.Dropout(p=0.4)
    #初始化输入数据：表示抹一层的weight信息
    inputs= torch.randint(0,10,size=[1,4]).float()
    layer=nn.Linear(4,5)
    y=layer(inputs)
    print("为失活FC层的输出结果：\n",y)

    y=dropout(y)
    print("失活后的FC层的输出结果：\n",y)   #输出后结果会有一个显示0.0000 表示已经失活