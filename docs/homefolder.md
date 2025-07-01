# 1. How to organize your project folder

This guide explains the structure we use to organize the project directory. 
It is designed to keep source files, compiled outputs and execution scriptsi clearly separated and easy to navigate.

## Folder Structure
```text
/project-folder
│
├── src/
│   └── git/		    # Source files from Git repositories
│
├── build/		    # Compiled files
│   └── git/		    # Mirrors the structure of /src
│
├── scripts/		    # Project-related scripts
│   └── LLMs/
│       └── pytorch/
│	    ├── blis/	    # Scripts for testing LLMs with PyTorch and BLIS	   
│	    └── openblas/   # Scripts for testing LLMs with PyTorch and OpenBLAS
│
├── report/	    # LLMs testing's results
│      └── testing/
│             └── LLMs/
│                  └── gpt-2/
│                  │	  ├── blis/	      
│                  │    └── openblas/
│                  └── deepseek/
│                 	    ├── blis/	      
│                 	    └── openblas/
│
└── virt-env/		    # Python virtual environments
    └── <env-name>	    # One subfolder per environment
```

## Explanation
As you can easily get from the names given to the folder:
- **src**: contains all source repositories. Files cloned from Git are placed inside the `/git` subfolder.
- **build**: stores compiled outputs produced from the `/src` files. It replicates the same folder structure as `/src`, making it easy to switch between source and build paths by replacing `/src` with `/build`. 
- **scripts**: contains all execution or helper scripts used throughout the project. Scripts are grouped in descriptive subfolders based on their function or technology (e.g.
  /scripts/LLMs/pytorch/blis for testing LLMs with PyTorch and BLIS). This folder is separated from `/src` because it serves a different purpose, and it allows scripts to be managed and version-controlled independently (e.g., in a dedicated Git repository).
- **virt-env**: stores Python virtual environments. Each subfolder corresponds to a separate environment. Keeping virtual environments here avoids cluttering the project root and centralizes environment management.

## Next step
Now that you have replicated our project folder, let's continue with [2a. Install BLIS](./blis.md)
and/or with [2b. Install OpenBLAS](./openblas.md).
