# Studying LLMs' inference performance on a 64-core RISC-V CPU

This repository contains the whole testing activity done by [Siria Savignano](mailto:siria.savignano@studio.unibo.it) and [Andrea Lo Buglio](mailto:andrea.lobuglio@studio.unibo.it) during the project work in Computers Architecture M at the [Alma Mater Studiorum, University of Bologna](https://www.unibo.it/).

## Abstract

The aim of this study is to evaluate the GPT-2 and Deepseek language model inference performance on 64-core RISC-V architecture. <br>
We benchmarked the models using both BLIS and OpenBLAS as BLAS backends for PyTorch to enable vectorization.

## Documentation

You can find the whole documentation in the `/docs` folder.<br>

### Project setup

To faithfully replicate what we did, we highly recommend you to read all the following guides:<br>

1\. [How to organize your project folder](/docs/homefolder.md)<br>
2a. [Install BLIS](/docs/blis.md)<br>
2b. [Install OpenBLAS](/docs/openblas.md)<br>
3\. [Create Python virtual environment](/docs/virtualenv.md)<br>
4\. [Install PyTorch](/docs/pytorch.md)<br>

### Testing

Now that you have rightly configured the project run the scripts we published in `/scripts` folder. <br>

> ⚠️ **WARNING**: remember to start the right virtual environment and to load all the kernel modules you need!

## Our results

All the results we obtained can be found in the `/results` folder as `.csv` or `.xlsx` files. The format we
used in csv is the following:

```csv
    <n_core>,<n_attempt>,<tokens_generated>,<inference_time>,<input>,<output>
```
Some charts to better understand the data we collected can be found in `/results/graphs`
