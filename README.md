# HMSF-ReID: Hierarchical Modality-Specific Feature Fusion for Visible-Infrared Person Re-Identification

---

## Description

**HMSF-ReID** is the official implementation of the paper:

> **Hierarchical Modality-Specific Feature Fusion for Visible-Infrared Person Re-Identification**

Cross-modal person re-identification (ReID) holds significant potential for intelligent surveillance systems. Visible-Infrared ReID (VI-ReID) faces formidable challenges arising from inherent modality discrepancies between visible and infrared images. This work proposes a novel Hierarchical Modality-Specific Feature Fusion (HMSF) framework that simultaneously enhances feature alignment and identity discriminability.

The framework integrates two key components:

- **Channel Adaptive Modality Alignment (CAMA):** CAMA generates adaptive weights via global average pooling to balance inter-channel contributions, effectively reducing the modality gap without requiring additional image conversion steps.
- **Global Matching Consistency Alignment (GMCA) Loss:** This loss function reduces intra-class variations across different modalities of the same identity by introducing global consistency terms, making feature alignment more stable and reliable.

### Key Results

| Dataset    | Rank-1 | mAP    |
|------------|--------|--------|
| SYSU-MM01  | 74.88% | 71.81% |
| RegDB      | 91.85% | 86.54% |

---

## Dataset Information

This project is evaluated on two standard VI-ReID benchmarks:

### 1. SYSU-MM01
- A large-scale RGB-IR person re-identification dataset captured by 6 cameras (4 RGB + 2 IR) in both indoor and outdoor environments.
- **Download:** Apply for access at the [official SYSU-MM01 page](http://isee.sysu.edu.cn/project/RGBIRReID.htm, https://github.com/wuancong/SYSU-MM01).

### 2. RegDB
- Collected using a dual camera system (visible + far-infrared), containing 412 identities with 10 images per identity per modality.
- **Download:** Apply for access at the [official RegDB page](http://dm.dongguk.edu/link.html, https://opendatalab.com/OpenDataLab/RegDB).

After downloading, organize the datasets as follows:

```
data/
├── SYSU-MM01/
│   ├── cam1/
│   ├── cam2/
│   ├── cam3/
│   ├── cam4/
│   ├── cam5/
│   └── cam6/
└── RegDB/
    ├── Thermal/
    └── Visible/
```

---

## Code Information

```
HMSF-ReID/
├── configs
│   ├── default
│   │   ├── dataset.py
│   │   ├── __init__.py
│   │   └── strategy.py
│   ├── __init__.py
│   ├── RegDB_Train_cama4_cmr_tri.yml
│   ├── RegDB_Train_cama4_cmr.yml
│   ├── RegDB_Train_cama4_tri.yml
│   ├── RegDB_Train_cama4.yml
│   ├── RegDB_Train_cmr.yml
│   ├── RegDB_Train.yml
│   ├── SYSU_Train_cama4_cmr_tri.yml
│   ├── SYSU_Train_cama4_cmr.yml
│   ├── SYSU_Train_cama4_tri.yml
│   ├── SYSU_Train_cama4.yml
│   ├── SYSU_Train_cmr.yml
│   └── SYSU_Train.yml
├── data
│   ├── dataset.py
│   ├── __init__.py
│   ├── sampler.py
│   └── transform.py
├── engine
│   ├── engine.py
│   ├── __init__.py
│   ├── metric.py
├── losses
│   ├── cm_retrieval_loss.py
│   ├── gmc_retrieval_loss.py
│   ├── __init__.py
│   └── Triplet_loss.py
├── main.py
├── models
│   ├── backbones
│   │   ├── __init__.py
│   │   └── resnet.py
│   ├── __init__.py
│   ├── mcja.py
│   ├── modules
│   │   ├── cama.py
│   │   ├── __init__.py
│   │   ├── mda.py
└── utils
    ├── calc_acc.py
    ├── eval_data.py
    ├── __init__.py
    ├── mser_rerank.py
    └── tools.py
```

---

## Requirements

Ensure the following dependencies are installed before running the code:

-- apex>=0.1
-- ignite>=1.1.0
-- numpy>=1.24.3
-- Pillow>=12.1.1
-- scipy==1.17.1
-- torch>=2.10.0
-- torch>=2.1.0.post303
-- torchsort>=0.1.10
-- torchvision>=0.16.0
-- torchvision>=0.16.0+cu121
-- yacs>=0.1.8

Install all dependencies via:

```bash
pip install -r requirements.txt
```

Or using conda:

```bash
conda env create -f environment.yml
conda activate hmsf-reid
```

---

## Usage Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/shengyupei/HMSF-ReID.git
cd HMSF-ReID
```

### 2. Prepare Datasets

Download and organize SYSU-MM01 and RegDB as described in the [Dataset Information](#dataset-information) section above. Update the dataset paths in the corresponding config files under `configs/`.

### 3. Training

**Train on SYSU-MM01:**

```bash
python train.py --config configs/SYSU_Train.yaml
```

**Train on RegDB:**

```bash
python train.py --config configs/RegDB_Train.yaml
```

---

## Methodology

The HMSF framework operates through the following pipeline:

1. **CAMA module**, which highlights key modality-relevant features through adaptive channel-wise weighting. CAMA reduces the modality discrepancy between visible and infrared images and enhances cross-modal alignment capability without requiring complex modality conversion.

2. **GMCA loss**, which simulates the retrieval process via a differentiable sorting mechanism to unify training and testing objectives. Global consistency terms are incorporated to improve the stability and accuracy of cross-modal matching.

3. **integrate multiple CAMA modules into the ResNet50 backbone for layer-by-layer modality feature alignment**, and combine GeM pooling to generate highly discriminative feature representations, substantially improving VI-ReID performance.

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@article{HMSF-ReID,
  title     = {Hierarchical Modality-Specific Feature Fusion for Visible-Infrared Person Re-Identification},
  author    = {Shengyu Pei, Yule An}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

```
---


## Acknowledgements

We thank the authors of SYSU-MM01 and RegDB for providing publicly accessible benchmarks for VI-ReID research. We also acknowledge prior works in cross-modal ReID that inspired components of this framework.
