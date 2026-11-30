## HSNet: A Hybrid Semantic Network for Polyp Segmentation

We investigate a hybrid semantic network (HSNet) that adopts both the advantages of transformer and convolutional neural networks (CNN), aiming to improve polyp segmentation. The HSNet contains a cross-semantic attention module (CSA), a hybrid semantic complementary module (HSC), and a multi-scale prediction module (MSP). 

The details of this project are presented in the following paper:

[HSNet: A Hybrid Semantic Network for Polyp Segmentation [CIBM'22]](https://doi.org/10.1016/j.compbiomed.2022.106173) 
<br>**[Wenchao Zhang](https://www.researchgate.net/profile/Wenchao-Zhang-30), [Chong Fu](https://scholar.google.com/citations?user=xq76xEMAAAAJ&hl=zh-CN), [Yu Zheng](https://github.com/yuzhengcuhk), Fangyuan Zhang, Yanli Zhao, and [Chiu-Wing Sham](https://scholar.google.com/citations?user=b-hQ_U8AAAAJ&hl=en)**<br>


## Usage 
### Setup 
```
Python 3.8
Pytorch 1.7.1
torchvision 0.8.2
```
### Dataset 
Download the training and test datasets and move them into `./dataset/`, see [Google Drive](https://drive.google.com/file/d/1pFxb9NbM8mj_rlSawTlcXG1OdVGAbRQC/view?usp=sharing)/[Baidu Drive](https://pan.baidu.com/s/1OBVivLJAs9ZpnB5I2s3lNg) [code:dr1h].

### Pre-trained model 
Download the pre-trained model from [Google Drive](https://drive.google.com/drive/folders/1Eu8v9vMRvt-dyCH0XSV2i77lAd62nPXV?usp=sharing)/[Baidu Drive](https://pan.baidu.com/s/1Vez7iT2v_g7VYsDxRGE8HA) [code:w4vk], and then put it in the `./pretrained_pth`  folder for initialization. 

### Train the model 
Clone the repository
```
git clone https://github.com/baiboat/HSNet.git
cd HSNet 
bash train.sh
```

### Test the model
```
cd HSNet 
bash test.sh
```

### Evaluate the trained model 

```
cd HSNet 
python Eval.py
```


### Well-trained model 
[Baidu Drive](https://pan.baidu.com/s/11gbrzpmV82oYXFr09R7G-A) [code:hsnt] and put the model in directory `./model_pth`.

##  License
The source code is free for research and education use only. Any commercial use should get formal permission first.

Any advice is welcomed ^.^; please get in touch with **sylgzwc@163.com** or pull the question.

## Acknowledgement
Thanks [PraNet](https://github.com/DengPingFan/PraNet), [EAGRNet](https://github.com/tegusi/EAGRNet), [MSEG](https://github.com/james128333/HarDNet-MSEG) and [Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT) for serving as building blocks of HSNet.

## Citation

If you find our work/code interesting, welcome to cite our paper >^.^<

```bibtex
@article{zhang2022hsnet,
  title={HSNet: A hybrid semantic network for polyp segmentation},
  author={Zhang, Wenchao and Fu, Chong and Zheng, Yu and Zhang, Fangyuan and Zhao, Yanli and Sham, Chiu-Wing},
  journal={Computers in Biology and Medicine},
  volume={150},
  pages={106173},
  year={2022},
  publisher={Elsevier}
}
```
