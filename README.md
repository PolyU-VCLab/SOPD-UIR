<h1 align="center">SOPD-UIR: Generative Unified Image Restoration via Sub-trajectory On-Policy Distillation</h1>

<p align="center">
  <a href="https://scholar.google.com/citations?user=y5bqy0AAAAAJ&hl=en"><b>Qiaosi Yi</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=UX26wSMAAAAJ&hl=en"><b>Zhengqiang Zhang</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=wzdCc-QAAAAJ&hl=en"><b>Shuaizheng Liu</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://github.com/xiechenxi99"><b>Chenxi Xie</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=ZCDjTn8AAAAJ&hl=en"><b>Lingchen Sun</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=Qt4WlSkAAAAJ&hl=en"><b>Yuhui Wu</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=0Z89rfUAAAAJ&hl=en"><b>Jixin Zhao</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=tAK5l1IAAAAJ&hl=en"><b>Lei Zhang</b></a><sup>1,2,+</sup>
</p>

<p align="center"><sup>1</sup> The Hong Kong Polytechnic University &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup> OPPO Research Institute &nbsp;&nbsp;·&nbsp;&nbsp; <sup>+</sup> Corresponding author</p>

<p align="center">
  <img src="https://img.shields.io/badge/Preprint-2026-blue.svg" alt="Preprint" height="20">
  <img src="https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b.svg" alt="arXiv" height="20">
  <a href="https://github.com/Joyies/SOPD-UIR"><img src="https://img.shields.io/badge/GitHub-SOPD--UIR-181717.svg" alt="GitHub" height="20"></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License" height="20"></a>
</p>

<p align="center"><img src="assets/fig1.png" width="90%" alt="PSNR and LPIPS comparison across seven image restoration tasks"></p>

<p align="center"><sub><b>Figure 1.</b> Performance comparison between <b>SOPD-UIR</b> and its task-prompt-free baseline <b>TF-UIR</b> (the starting point for SOPD post-training) in terms of PSNR and LPIPS across seven image restoration tasks. <b>SOPD-UIR-s1</b> and <b>TF-UIR-s1</b> denote their single-step variants. SOPD-UIR consistently outperforms TF-UIR across all tasks, and the gains transfer directly to single-step restoration.</sub></p>

---

> **TL;DR** — Improve a task-prompt-free generative unified image restoration (UIR) model **without changing its architecture** by guiding it along its own denoising trajectories with task-specific teachers. **Sub-trajectory On-Policy Distillation (SOPD)** accelerates optimization by **7.9×** (**3.5×** per iteration), boosts average PSNR by **+1.04 dB** across 7 restoration tasks, and preserves its gains in a **single-step** model (**SOPD-UIR-s1**).

---
