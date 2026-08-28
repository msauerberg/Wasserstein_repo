# Background

I started working on the Wasserstein distance in 2023. Some of this work was submitted to Demographic Research as a Formal Relationship but rejected because its added value was deemed limited. Yet, there was consensus about the technical correctness. I have included the reviews in this repo as well. The paper can be found here: https://arxiv.org/abs/2508.17235
 

In 2026, I elaborated on this work. The paper "The Wasserstein Distance for Mortality Comparisons: Absolute versus Net Differences in Survival" is related to the previous paper but contains new equations and analyses. It can be found here: https://arxiv.org/abs/2608.27120 


# Code

There are two jupyter notebooks "Wasserstein_1D.ipynb" and "Wasserstein_2D.ipynb" that I used for the first paper.
The code for the second can be found in the "net_survival" folder. 

# Data

Data comes from the Human Mortality Database (HMD). You would need to create an account and put the credentials in a `.env` file to run
`net_survival/download_data.py`. The `.env` file is not tracked by git. I also used cause-specific mortality data from the HMD. The python script will NOT download those files. The data has to be copied manually to the data folder.

# R Version

I used Claude Code by Anthropic to translate python code to R. It can be found in net_survival/R_version.
The results are the same (deviations occur in the decimals only).

# AI usage

Parts of the code in this repository were written with the assistance of Claude
Code (Anthropic). The assistant was used for:

- drafting, refactoring and documenting the Python analysis scripts in
  `net_survival/`,
- translating the Python implementation into the R implementation in
  `net_survival/R_version/`,
- writing helper and plotting code, and the README files.

All AI-assisted output was reviewed, tested and verified by me before use. 


# License and disclaimer

The code in this repository is released under the MIT License (see `LICENSE`).
It is provided as is, without warranty of any kind.

