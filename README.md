# ML-7641 Quadrotor Group

This repository is created for ML 7641 course project in Spring 2025. [Project Page Link](https://github.gatech.edu/pages/xyang626/ML-7641-Quadrotor-Group/docs/index.html)

## Table of Contents
- [Project Overview](#project-overview)
- [Team Members](#team-members)
- [Project Goals](#project-goals)
- [Requirements](#requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Methods](#methods)

## Project Overview
This repository contains the implementation and analysis for a machine learning project focused on quadrotor trajectory clustering and prediction. Developed as part of the ML 7641 Machine Learning course at Georgia Tech (Spring 2025).

## Team Members
- Dyllon Preston
- Evan Dodani
- Dennis Anthony
- Ajay Tak
- Xinyi Yang

## Project Goals

## Requirements

## Installation
```bash
# Clone the repository
git clone https://github.gatech.edu/xyang626/ML-7641-Quadrotor-Group
cd ML-7641-Quadrotor-Group
```

## Project Structure

```
ML-7641-Quadrotor-Group/
├── data/                   # Trajectory data used for training models
│   └── trajectory.csv      # 200 episodes of trajectory state data using baseline PPO-trained policy
│
├── models/                 # Trained models and model architectures
│   ├── saved_models/       # Serialized trained models
│   └── config/             # Model configuration files
│
├── notebooks/              # Jupyter notebooks for experimentation
│   ├── exploratory/        # Initial data exploration
│   ├── training/           # Model training notebooks
│   └── evaluation/         # Performance analysis notebooks
│
├── environments/           # Implementation of dynamics and reward function in environment classes.
│   └── quadrotor_env.py    # Quadrotor dynamics and reward function
│
├── docs/                   # html and figures
│   ├── index.html          # home page
│   ├── overview.html       # project overview page
│   ├── dynamics.html       # dynamics derivation
│   ├── environment.html    # environment description
│   ├── clustering.html     # clustering method and results
│   └── final.html          # final report
│
├── tests/                  # Unit and integration tests
│
├── requirements.txt        # Project dependencies
├── setup.py                # Package configuration
├── .gitignore              # Files to be ignored by git
└── README.md               # Project description and instructions
```

## Methods
