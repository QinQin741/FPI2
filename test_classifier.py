import os
import torch.backends.cudnn as cudnn
import torch.utils.data
from torchvision import transforms
from data_loader import GetLoader
from torchvision import datasets
import torchvision
from model_1 import CNNModel
import torch.optim as optim
from sklearn.metrics import accuracy_score, recall_score, precision_score, roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt
import torch.nn.functional as F
import numpy as np
import torch
DDCDA_evaluation_indicator = 0

def test(dataset_name):

    model_root = 'models_1'
    image_root = os.path.join('F:\wangqin\Dataset', dataset_name)

    cuda = True
    cudnn.benchmark = True
    batch_size = 128
    image_size = 256
    alpha = 0
    # 使用训练好的模型进行预测
    predictions = []
    true_labels = []
    scores = []

    """load data"""

    img_transform_source = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.44078606, 0.30346632, 0.27303344), std=(0.21736373, 0.1552905, 0.14665934))
    ])

    dataset = torchvision.datasets.ImageFolder(
        root=image_root,
        transform=img_transform_source
    )

    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )



    """ test """
    my_net = torch.load(os.path.join(
      # model_root, 'ADD_ACD_Deepfakes_FaceSwap_Face2Face_current_0.2_0.8_-0.01.pth'
        model_root, 'ADD_ACD_CelebDF_GDWCT_Deepfakes_best_1_0_-0.01.pth'
    ))

    if cuda:
        my_net = my_net.cuda()

    for inputs, labels in dataloader:
        if cuda:
            inputs = inputs.cuda()
            labels = labels.cuda()
        class_output, _, _ = my_net(inputs)
        _, predicted = torch.max(class_output.data, 1)

        scores.extend(class_output[:, 1].tolist())
        predictions.extend(predicted.tolist())
        true_labels.extend(labels.tolist())
    accuracy = accuracy_score(true_labels, predictions)
    recall = recall_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions)
    fpr, tpr, _ = roc_curve(true_labels, scores)
    auroc = auc(fpr, tpr)
    return accuracy, recall, precision, auroc

if __name__ == "__main__":
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('Diffusion_model/FE/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('FE', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('Diffusion_model/FS/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('FS', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('Diffusion_model/I2I/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('I2I', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('Diffusion_model/T2I/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('T2I', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))


    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('faceswap_datasets/Image/test_datasets/shao')
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('CelebDF', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('GDWCT/test')
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('GDWCT', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))

    s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('FF++/whole/Deepfakes/test')
    print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('Deepfakes', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('TIMIT/HQ')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('TIMIT', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('UADFV')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('UADFV', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFD/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ( 'DFD', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFDC/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('DFDC', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))

    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFFD datasets/pggan_v1/val')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('PGGAN', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('stylegan/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('StyleGAN2', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('Academic_Dataset_by_Generated_Photos/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('StyleGAN1', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # t_test_accu, t_test_rec, t_test_pre, t_test_auroc = test('MegaFS/FTM/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('FTM', t_test_accu, t_test_rec, t_test_pre, t_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('MegaFS/LCR/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('LCR', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('MegaFS/IDInjection/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('IDInjection', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('FF++/whole/Face2Face/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('Face2Face', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('FF++/whole/FaceSwap/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('FaceSwap', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('FF++/fake/NeuralTextures')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('NeuralTextures', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFFD datasets/faceapp/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('faceapp', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('STARGAN/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('StarGAN2', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('DFFD datasets/stargan/val')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('StarGAN1', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))
    #
    # s_test_accu, s_test_rec, s_test_pre, s_test_auroc = test('AttGAN/test')
    # print('%s, Accuracy: %f, Recall: %f, Precision: %f, AUROC: %f' % ('AttGAN', s_test_accu, s_test_rec, s_test_pre, s_test_auroc))



