import random
import os
import sys
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data

import numpy as np
from data_loader import GetLoader
from torchvision import datasets
from torchvision import transforms
from model_1 import CNNModel
from test_classifier import test
import torchvision




source_dataset_name1 = 'FF++/whole/test/Deepfakes'
source_dataset_name2 = 'FF++/whole/test/Face2Face'
target_dataset_name = 'FF++/whole/test/FaceSwap'
source_image_root1 = 'F:/wangqin/Dataset/FF++/whole/train/Deepfakes'
source_image_root2 = 'F:/wangqin/Dataset/FF++/whole/train/Face2Face'
target_image_root = 'F:/wangqin/Dataset/FF++/whole/train/FaceSwap'
model_root = 'models_1'
cuda = True
start_lr = 1e-4
batch_size = 64
image_size = 256
n_epoch = 100


manual_seed = random.randint(1, 10000)
random.seed(manual_seed)
torch.manual_seed(manual_seed)

# load data

img_transform_source = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.44090933, 0.30313978, 0.27302197), std=(0.21757561, 0.15543477, 0.14678976))
])

img_transform_target = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.44090933, 0.30313978, 0.27302197), std=(0.21757561, 0.15543477, 0.14678976))
])

dataset_source1 = torchvision.datasets.ImageFolder(
    root=source_image_root1,
    transform=img_transform_source
)
dataloader_source1 = torch.utils.data.DataLoader(
    dataset=dataset_source1,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
    drop_last=True,
    pin_memory=True
)
dataset_source2 = torchvision.datasets.ImageFolder(
    root=source_image_root2,
    transform=img_transform_source
)
dataloader_source2 = torch.utils.data.DataLoader(
    dataset=dataset_source2,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
    drop_last=True,
    pin_memory=True
)
dataset_target = torchvision.datasets.ImageFolder(
    root=target_image_root,
    transform=img_transform_target
)
dataloader_target = torch.utils.data.DataLoader(
    dataset=dataset_target,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
    drop_last=True,
    pin_memory=True
)
# load model
my_net = CNNModel()


optimizer = optim.Adam(my_net.parameters(), lr=start_lr)
loss_class = torch.nn.NLLLoss()
loss_domain = torch.nn.NLLLoss()

import torch
import torch.nn as nn

class MMDLoss(nn.Module):
    '''
    计算源域数据和目标域数据的MMD距离
    Params:
    source: 源域数据（n * len(x))
    target: 目标域数据（m * len(y))
    kernel_mul:
    kernel_num: 取不同高斯核的数量
    fix_sigma: 不同高斯核的sigma值
    Return:
    loss: MMD loss
    '''
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5, fix_sigma=None, **kwargs):
        super(MMDLoss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None
        self.kernel_type = kernel_type

    def guassian_kernel(self, source, target, kernel_mul, kernel_num, fix_sigma):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul**i)
                          for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp)
                      for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def linear_mmd2(self, f_of_X, f_of_Y):
        loss = 0.0
        delta = f_of_X.float().mean(0) - f_of_Y.float().mean(0)
        loss = delta.dot(delta.T)
        return loss

    def forward(self, source, target):
        if self.kernel_type == 'linear':
            return self.linear_mmd2(source, target)
        elif self.kernel_type == 'rbf':
            batch_size = int(source.size()[0])
            kernels = self.guassian_kernel(
                source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
            XX = torch.mean(kernels[:batch_size, :batch_size])
            YY = torch.mean(kernels[batch_size:, batch_size:])
            XY = torch.mean(kernels[:batch_size, batch_size:])
            YX = torch.mean(kernels[batch_size:, :batch_size])
            loss = torch.mean(XX + YY - XY - YX)
            return loss


def resize_matrix(A, B):
    """
    将两个矩阵A和B的0维（行数）调整为相同大小。
    如果一个矩阵的0维大于另一个，则减小它的0维大小以匹配较小的矩阵。

    参数:
    A (torch.Tensor): 第一个矩阵
    B (torch.Tensor): 第二个矩阵

    返回:
    torch.Tensor, torch.Tensor: 调整后的两个矩阵
    """
    # 比较A和B在0维上的大小，并将大矩阵减小到与小矩阵相同的0维大小
    if A.size(0) > B.size(0):
        # 如果A的行数大于B，则调整A的行数与B相同
        A = A.narrow(0, 0, B.size(0))
    elif A.size(0) < B.size(0):
        # 如果A的行数小于B，则调整B的行数与A相同
        B = B.narrow(0, 0, A.size(0))

    return A, B
Resume = False
# Resume = True
if Resume:
    my_net = torch.load(os.path.join(
        model_root, 'ADD_ACD_CelebDF_GDWCT_Deepfakes_best1_1_0_0.pth'
    ))
if cuda:
    my_net = my_net.cuda()
    loss_class = loss_class.cuda()
    loss_domain = loss_domain.cuda()

for p in my_net.parameters():
    p.requires_grad = True

# training
best_err = 10.0
if __name__ == "__main__":
    for epoch in range(n_epoch):

        len_dataloader = min(len(dataloader_source1), len(dataloader_source2), len(dataloader_target))
        data_source_iter1 = iter(dataloader_source1)
        data_source_iter2 = iter(dataloader_source2)
        data_target_iter = iter(dataloader_target)

        for i in range(len_dataloader):


            #处理源域1数据
            data_source = data_source_iter1.next()
            s_img, s_label = data_source
            batch_size = len(s_label)

            if cuda:
                s_img = s_img.cuda()
                s_label = s_label.cuda()
            s_class_output, s_feature_output1,  s_feature_output2 = my_net(input_data=s_img)

            zero_s1_ISCC = torch.where(s_label == 0)[0]
            zero_selected_s1_ISCC = s_feature_output1[zero_s1_ISCC, :]
            one_s1_ISCC = torch.where(s_label == 1)[0]
            one_selected_s1_ISCC = s_feature_output1[one_s1_ISCC, :]

            zero_s1_IDCI = torch.where(s_label == 0)[0]
            zero_selected_s1_IDCI = s_feature_output2[zero_s1_IDCI, :]
            one_s1_IDCI = torch.where(s_label == 1)[0]
            one_selected_s1_IDCI = s_feature_output2[one_s1_IDCI, :]

            err_s1_label = loss_class(s_class_output, s_label)


            # 处理源域2数据
            data_source = data_source_iter2.next()
            s_img, s_label = data_source
            batch_size = len(s_label)

            if cuda:
                s_img = s_img.cuda()
                s_label = s_label.cuda()

            s_class_output, s_feature_output1, s_feature_output2 = my_net(input_data=s_img)

            zero_s2_ISCC = torch.where(s_label == 0)[0]
            zero_selected_s2_ISCC = s_feature_output1[zero_s2_ISCC, :]
            one_s2_ISCC = torch.where(s_label == 1)[0]
            one_selected_s2_ISCC = s_feature_output1[one_s2_ISCC, :]

            zero_s2_IDCI = torch.where(s_label == 0)[0]
            zero_selected_s2_IDCI = s_feature_output2[zero_s2_IDCI, :]
            one_s2_IDCI = torch.where(s_label == 1)[0]
            one_selected_s2_IDCI = s_feature_output2[one_s2_IDCI, :]

            err_s2_label = loss_class(s_class_output, s_label)

            # 处理目标域数据
            # training model using target data
            data_target = data_target_iter.next()
            t_img, t_label = data_target

            batch_size = len(t_img)

            if cuda:
                t_img = t_img.cuda()
                t_label = t_label.cuda()

            my_net.zero_grad()
            t_class_output, t_feature_output1,  t_feature_output2 = my_net(input_data=t_img)

            zero_t_ISCC = torch.where(t_label == 0)[0]
            zero_selected_t_ISCC = t_feature_output1[zero_t_ISCC, :]
            one_t_ISCC = torch.where(t_label == 1)[0]
            one_selected_t_ISCC = t_feature_output1[one_t_ISCC, :]

            zero_t_IDCI= torch.where(t_label == 0)[0]
            zero_selected_t_IDCI = t_feature_output2[zero_t_IDCI, :]
            one_t_IDCI = torch.where(t_label == 1)[0]
            one_selected_t_IDCI = t_feature_output2[one_t_IDCI, :]

            err_t_label = loss_class(t_class_output, t_label)

            # 计算Average domain discrepancy损失
            MMD = MMDLoss()
            MMD = MMD.cuda()
            zero_selected_s1_ISCC, zero_selected_s2_ISCC = resize_matrix(zero_selected_s1_ISCC, zero_selected_s2_ISCC)
            err_1_ISCC_zero = MMD(source=zero_selected_s1_ISCC, target=zero_selected_s2_ISCC)
            zero_selected_s1_ISCC, zero_selected_t_ISCC = resize_matrix(zero_selected_s1_ISCC, zero_selected_t_ISCC)
            err_2_ISCC_zero = MMD(source=zero_selected_s1_ISCC, target=zero_selected_t_ISCC)
            zero_selected_t_ISCC, zero_selected_s2_ISCC = resize_matrix(zero_selected_t_ISCC, zero_selected_s2_ISCC)
            err_3_ISCC_zero = MMD(source=zero_selected_t_ISCC, target=zero_selected_s2_ISCC)
            one_selected_s1_ISCC, one_selected_s2_ISCC = resize_matrix(one_selected_s1_ISCC, one_selected_s2_ISCC)
            err_1_ISCC_one = MMD(source=one_selected_s1_ISCC, target=one_selected_s2_ISCC)
            one_selected_s1_ISCC,one_selected_t_ISCC = resize_matrix(one_selected_s1_ISCC, one_selected_t_ISCC)
            err_2_ISCC_one = MMD(source=one_selected_s1_ISCC, target=one_selected_t_ISCC)
            one_selected_t_ISCC, one_selected_s2_ISCC = resize_matrix(one_selected_t_ISCC, one_selected_s2_ISCC)
            err_3_ISCC_one = MMD(source=one_selected_t_ISCC, target=one_selected_s2_ISCC)
            err_ISCC = err_1_ISCC_one + err_2_ISCC_one + err_3_ISCC_one + err_1_ISCC_zero + err_2_ISCC_zero + err_3_ISCC_zero
            # 计算Average class discrepancy损失
            zero_selected_s1_IDCI, one_selected_s1_IDCI = resize_matrix(zero_selected_s1_IDCI, one_selected_s1_IDCI)
            err_1_IDCI = MMD(source=zero_selected_s1_IDCI, target=one_selected_s1_IDCI)
            zero_selected_s2_IDCI, one_selected_s2_IDCI = resize_matrix(zero_selected_s2_IDCI, one_selected_s2_IDCI)
            err_2_IDCI = MMD(source=zero_selected_s2_IDCI, target=one_selected_s2_IDCI)
            zero_selected_t_IDCI, one_selected_t_IDCI = resize_matrix(zero_selected_t_IDCI, one_selected_t_IDCI)
            err_3_IDCI = MMD(source=zero_selected_t_IDCI, target=one_selected_t_IDCI)
            err_IDCI = err_1_IDCI + err_2_IDCI +err_3_IDCI

            #计算总损失
            err =  0.2 * (err_s1_label + err_s2_label + err_t_label) + 0.8 * err_ISCC - 0.01 * err_IDCI
            # err = 1 * (err_s1_label + err_s2_label + err_t_label) + 0.01 * err_ISCC - 0.01 * err_IDCI
            # err = err_t_label
            err.backward()
            optimizer.step()

            sys.stdout.write('\r epoch: %d, [iter: %d / all %d], err: %f, err_s_label: %f, err_t_label: %f, err_ISCC: %f,  err_IDCI: %f' \
                  % (epoch, i + 1, len_dataloader, err.data.cpu().numpy(), err_s1_label.data.cpu().numpy(), err_t_label.data.cpu().numpy(), err_ISCC.data.cpu().numpy(),  err_IDCI.data.cpu().numpy()))
            sys.stdout.flush()
        torch.save(my_net, '{0}/ADD_ACD_Deepfakes_FaceSwap_Face2Face_current_0.2_0.8_-0.01.pth'.format(model_root))

        print('\n')
        accu_t, _, _, _ = test(target_dataset_name)
        print('Accuracy of the %s dataset: %f\n' % ('target', accu_t))
        # if accu_t > best_accu_t:
        #     best_accu_t = accu_t
        if err < best_err:
            best_err = err
            torch.save(my_net, '{0}/ADD_ACD_Deepfakes_FaceSwap_Face2Face_best_0.2_0.8_-0.01.pth'.format(model_root))
