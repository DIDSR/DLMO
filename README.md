# Evaluating the resolution of AI-based accelerated MR reconstruction using a DLMO
This use-case demo illustrates **DLMO (Deep Learning Model Observer)**-based assessment on a discrimination task as a surrogate for MRI resolution, as detailed in [our DLMO paper](https://arxiv.org/abs/2602.22535). The implementation simulates multi-coil, sensitivity-encoded parallel MR imaging at varying acceleration factors, using fully sampled root of sum of squares (rSOS) reconstruction as the reference and U-Net post-processing of undersampled reconstructions as the test method.

The signal content can be adapted to a signal-present versus signal-absent configuration for detection tasks, as described in the [CNN-IO paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11774454/). The same DLMO framework can also be applied to other acquisition settings and reconstruction methods.

![Evaluation using the DLMO framework](docs/pics/dlmo_illustration.png "Evaluation using the DLMO framework")

## Requirements

To run the DLMO code, begin by cloning the following GitHub repository (with Git-LFS extension installed): 
```
git clone https://github.com/DIDSR/DLMO.git
```
The pretrained model weights uploaded to this repository total approximately 1.45 GB. In case of bandwidth issues or other reasons that prevent the pretrained weights from downloading completely, explicitly download the weights as follows:
```
cd DLMO
git lfs install
git lfs pull 
```
If you only need to use the code and not the pretrained models, you can enable GitHub’s smudging option to download the models as pointers instead.
```
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/DIDSR/DLMO.git #to avoid LFS quota issue and download this repo without the pretrained weights
```
[Create the required environments:](https://github.com/DIDSR/DLMO/tree/main/requirements)
```
conda env create --name ddpm --file requirements/ddpm.yml #to generate MR images using trained DDPM. DDPM training implemented using https://github.com/openai/improved-diffusion
conda env create --name dlmo --file requirements/dlmo.yml #to run the dlmo codes
```

The R scripts in [demo6](https://github.com/DIDSR/DLMO/tree/main/src/demo6) have been tested with versions `4.3.1` and `4.4.1`.

## Usage
Example codes below demonstrate how to run the DLMO assessment methodology for a discrimination task, serving as a surrogate for image resolution across reconstruction algorithms as a function of MR acceleration.

1. [**Object generation using DDPM**](https://github.com/DIDSR/DLMO/tree/main/src/demo1)

    Generate a large batch of MR image samples using a trained DDPM[^refDDPM] model. The generated `.npz` file is the object input for demos 2 and 3.

2. [**Synthetic defect insertion**](https://github.com/DIDSR/DLMO/tree/main/src/demo2)

    Insert singlet and doublet signals into DDPM-generated objects and save the resulting objects in HDF5 format.

3. [**MR acquisition and reconstruction**](https://github.com/DIDSR/DLMO/tree/main/src/demo3)

    Perform forward projection and rSOS reconstruction on DDPM-generated objects to create test datasets in HDF5 format.

4. [**DLMO training**](https://github.com/DIDSR/DLMO/tree/main/src/demo4)

    Train the deep learning-based model observer. This training demo is separated from the small end-to-end example and saves models for later testing.

5. [**A simple example of the DLMO framework**](https://github.com/DIDSR/DLMO/tree/main/src/demo5)

    Run a compact workflow with bundled example for: 1) object generation,  2) image acquisition and reconstruction, 2) AI reconstruction, and 3) DLMO testing.

6. [**Statistical analysis**](https://github.com/DIDSR/DLMO/tree/main/src/demo6)

    Run the MRMC[^refMRMC]-based statistical analysis to ensure DLMO operates at the same level as human experts. This part includes sample size estimation using a pilot study and pivotal-study similarity testing to demonstrate that DLMO and human performance are within a predefined margin of 0.1. It uses source code from the iMRMC package[^refiMRMC]. We have included relevant R files from the package; therefore, pre-installation of the iMRMC library is not recommended. 

## Correction to Reported Acceleration Factors

The acceleration factors previously labeled as **4×** and **8×** should be **4.9×** and **16.4×**, respectively.

This discrepancy arose because we used the **Berkeley Advanced Reconstruction Toolbox (BART)**[^refBART] to generate the undersampling masks. In BART, the acceleration parameters specified for the two phase-encoding directions are applied **multiplicatively**, rather than additively as we had originally assumed. Specifically, we used Poisson-disc sampling with acceleration parameters of **(2, 2)** and **(4, 4)** in the two phase-encoding directions (\(k_y, k_z\)), resulting in effective acceleration factors of approximately **4.9×** (20.6% of the original k-space data retained) and **16.4×** (6.1% of the original k-space data retained), respectively.

This relabeling does **not** affect the methodology, analyses, results, or conclusions of this work. It only corrects the reported effective acceleration factors.

## License and Copyright
DLMO is distributed under CC0 1.0 Liscense. See [LICENSE](https://github.com/DIDSR/DLMO/tree/main/LICENSE) for more information.

## Citation
If you use the DLMO data or code in your project, please cite its [arXiv paper](https://arxiv.org/abs/2602.22535):
```
@article{yu2026evaluating,
    title={Evaluating the resolution of AI-based accelerated MR reconstruction using a deep learning-based model observer},
    author={Yu, Zitong and Zeng, Rongping and Samuelson, Frank and Kc, Prabhat},
    journal={arXiv preprint arXiv:2602.22535},
    year={2026}
}
```

## Disclaimer

## References
[^refDDPM]: J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” Advances in neural information processing systems, vol. 33, pp. 6840–6851, 2020.
[^refMRMC]: N. A. Obuchowski, “Multireader receiver operating characteristic studies: a comparison of study designs,” Acad. Radiol., vol. 2, no. 8, pp.709–716, 1995.
[^refiMRMC]:FDA/CDRH, “iMRMC: Software for the Statistical Analysis of multi-reader multi-case studies,” RST Catalog, 2022, https://doi.org/10.5281/ZENODO.6628838.
[^refBART]: J. I. Tamir, F. Ong, J. Y. Cheng, M. Uecker, and M. Lustig, “Generalized magnetic resonance image reconstruction using the Berkeley advanced reconstruction toolbox,” in ISMRM Workshop on Data Sampling & Image Reconstruction, Sedona, AZ, vol. 7, 2016, p. 8.
<!--
1. "HCP-Young Adult 2025,” https://www.humanconnectome.org/study/hcp-young-adult/document/hcp-young-adult-2025-release, 2025.
2. K. Li, H. Li, K. J. Myers, and M. A. Anastasio, “Estimating task-based performance bounds for accelerated MRI image reconstruction methods by use of learned-ideal observers,” in Medical Imaging 2025: Image Perception, Observer Performance, and Technology Assessment, vol. 13409. SPIE, 2025, pp. 125–129.
3. 

5. FDA/CDRH, “iMRMC: Software for the Statistical Analysis of multi-reader multi-case studies,” RST Catalog, 2022, https://doi.org/10.5281/ZENODO.6628838.
-->
