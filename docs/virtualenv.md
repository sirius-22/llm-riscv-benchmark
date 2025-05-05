# 4. Create Python virtual environment

This guide explains how to create and activate a Python virtual environment.

## Requirements

Make sure you have **Python 3.6+** installed. You can check with:

```bash
python3 --version
```

## Create a virtual environment
Move to the directory where you want to create the virtual environment (e.g. `virt-env/` and then run:
```bash
python3 -m venv $ENV_NAME
```

`ENV_NAME`: is the name of the virual environment.

## Activate the environment
To activate the virtual environment on Linux-based systems run:
```bash
source $VIRT_ENV_HOME/bin/activate
```

`VIRT_ENV_HOME`: is the path of the virtual environment (e.g. `virt-env/pytorch`)

## Install dependencies
You can now install Python packages locally by running `pip install` followed by dependencies's name.

## Deactivate the environment
To exit the virtual environment:
```bash
deactivate
```
