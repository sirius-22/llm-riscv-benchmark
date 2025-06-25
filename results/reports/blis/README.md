# GPT-2 Inference Performance with PyTorch and BLIS

This repository contains performance benchmark results for GPT-2 inference using PyTorch with the BLIS library.

## Contents

The folder includes two CSV files:

- **`results.csv`**  
  Contains inference times for generating multiples of 25 tokens using the prompt `The quick brown fox ran`. Tests were conducted using 1, 4, 8, 16, 24, 32, and 64 cores.

- **`longToken.csv`**  
  Contains inference times for generating 25 tokens, but using a longer input prompt. Tests were conducted with the same core configurations (1, 4, 8, 16, 24, 32, and 64) to evaluate how input length affects performance.

## Summary of Findings

- A significant **discrepancy in inference time** was observed compared to the reference paper.
- While the **scaling trend with parallelism** (increasing number of cores) is consistent with the paper for the 25-token case, the **absolute inference times** were approximately **6.5× slower**.
- To investigate this, tests were repeated **without using BLIS**, running PyTorch in its default configuration. This setup yielded inference times that closely **matched the reference paper's results**.

These observations strongly suggest that **BLIS is indeed being used** during inference when configured, but the **reason for the substantial performance drop** with BLIS remains unclear.

## Notes

- Further analysis is needed to understand the root cause of the performance gap introduced by BLIS.
