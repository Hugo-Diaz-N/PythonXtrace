# TorchXtrace

**XTrace**: PyTorch Translation of the Original MATLAB Implementation  
This repository contains a faithful and minimal PyTorch translation of the original MATLAB code for [XTrace](https://github.com/eepperly/XTrace), a randomized trace estimator developed by Ethan N. Epperly, Joel A. Tropp, and Robert J. Webber.

> XTrace is a randomized algorithm for efficiently estimating the trace of large symmetric matrices. Compared to classical methods such as Hutchinson’s estimator, XTrace reduces variance and improves accuracy while maintaining computational efficiency.


## 🔍 Background

Estimating the trace of an implicit matrix \( A \) (i.e., available only via matrix-vector products) is a common task in scientific computing and machine learning, particularly in Bayesian inverse problems, optimization, and kernel methods. The XTrace algorithm builds on recent advances in randomized numerical linear algebra to provide an estimator with significantly lower variance.

The original MATLAB implementation can be found at:  
👉 [eepperly/XTrace (GitHub)](https://github.com/eepperly/XTrace)


## 📦 Features

- Minimal PyTorch implementation, suitable for educational or prototyping purposes.
- Easy-to-use interface for estimating \(\mathrm{tr}(A)\) where \(A\) is a matrix or it can be accessed via matrix-vector products.
- Includes optional comparison with Hutch++ and Hutchinson trace estimators for benchmarking.


## 🚀 Installation

Ensure you have PyTorch installed:

👉 [Latest PyTorch](https://pytorch.org/get-started/locally/)
